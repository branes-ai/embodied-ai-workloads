// eaw-encoder: the transformer stage's encoder, on synapse: L ViT encoder blocks over a
// sequence of N tokens, read from a GGUF file (models/synthetic.py writes them).
//
//   eaw-encoder --machine intel_core_i7_12700k --model models/cache/encoder-d256.gguf
//               --seq 197 [--threads T (default: the physical cores)] [--warmup 100] [--updates 1000 | --duration S]
//               [--rate HZ] [--seed 1] [--out result.json]
//
// One update is one run of the blocks, as clip.cpp's SigLIP encoder computes each
// (synapse's models/clip.hpp builds the same graph):
//
//   x = x + Wo self_attention(Wq h + bq, Wk h + bk, Wv h + bv) + bo,  h = LN1(x)
//   x = x + Wdown gelu(Wup h + bup) + bdown,                          h = LN2(x)
//
// over N rows of d_model floats, with bidirectional attention over all N rows. The
// activations are f32, as synapse computes; the weights are in the file's schemes, which
// name the result's variant: "f32", "q4_k", "q4_k (q5_0 fallback)" when some weights fell
// back, or "attn q4_k, ffn f32" by class (eaw::synapse::variant_by_class).
//
// The precision is the error of the output against the same blocks in double, with the
// same weights (dequantized) and GELU's tanh form, which ggml and synapse compute, in
// double (synapse's goes through binary16, as ggml's table does): normwise over the
// N x d_model output, its largest elementwise error, and the cosine similarity of the two.
// With quantized weights it is the arithmetic's error, not the weights': synapse
// quantizes the activations to Q8_0 or Q8_K for its integer dot products, the reference
// computes on the same dequantized weights with exact activations. The weights' own error
// against F32 is measured on released models.
//
// The memory is synapse's: the weights in their scheme (model_mb) and the session's
// arena plus its states (allocated_mb), in MB of 10^6 bytes.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <branes/synapse/graph/graph.hpp>
#include <branes/synapse/graph/session.hpp>

#include <mtl/parallel/thread_pool.hpp>

#include <eaw/runner.hpp>
#include <eaw/synapse.hpp>

namespace {

namespace syn = branes::synapse;
using eaw::synapse::count;
using eaw::synapse::decode;
using eaw::synapse::tensor;
using syn::graph::matrix_ref;
using syn::graph::tensor_id;

constexpr const char* usage =
    "eaw-encoder --machine ID --model FILE.gguf --seq N [--threads T]\n"
    "            [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

constexpr const char* arch = "eaw.encoder";

/// The encoder's shape, from its file's eaw.encoder.* keys.
struct shape {
    std::size_t d = 0, heads = 0, ffn = 0, layers = 0;
    float eps = 0.0f;
};

shape read_shape(const syn::gguf::gguf_file& f) {
    if (f.get<std::string_view>("general.architecture") != std::string_view{arch})
        throw std::runtime_error(std::string("the model is not an ") + arch + " file (models/synthetic.py)");
    shape s;
    s.d = count(f, std::string(arch) + ".embedding_length");
    s.heads = count(f, std::string(arch) + ".attention.head_count");
    s.ffn = count(f, std::string(arch) + ".feed_forward_length");
    s.layers = count(f, std::string(arch) + ".block_count");
    const auto eps = f.get<float>(std::string(arch) + ".attention.layer_norm_epsilon");
    if (!eps || !std::isfinite(*eps) || *eps <= 0.0f)
        throw std::runtime_error(std::string("the model has no positive ") + arch + ".attention.layer_norm_epsilon");
    s.eps = *eps;
    if (s.d % s.heads != 0) throw std::runtime_error("d_model is not a multiple of the head count");
    return s;
}

std::string layer_tensor(std::size_t layer, const char* suffix) {
    return "v.blk." + std::to_string(layer) + "." + suffix;
}

/// Tensor `name` as a rows x cols matrix in its scheme.
matrix_ref bind_weight(const syn::gguf::gguf_file& f, const std::string& name, std::size_t rows, std::size_t cols) {
    std::optional<matrix_ref> m;
    if (!syn::gguf::visit_matrix(f, tensor(f, name, rows, cols), [&](const auto& view) { m = view; }))
        throw std::runtime_error(name + " is in a format synapse cannot compute with");
    return *m;
}

/// Layer l's product weights with their classes, each checked for its shape first.
void add_products(const syn::gguf::gguf_file& f, const shape& s, std::size_t l,
                  std::vector<eaw::synapse::product>& out) {
    const struct {
        const char* name;
        std::size_t rows, cols;
        const char* cls;
    } weights[] = {{"attn_q.weight", s.d, s.d, "attn"},     {"attn_k.weight", s.d, s.d, "attn"},
                   {"attn_v.weight", s.d, s.d, "attn"},     {"attn_out.weight", s.d, s.d, "attn"},
                   {"ffn_up.weight", s.ffn, s.d, "ffn"},    {"ffn_down.weight", s.d, s.ffn, "ffn"}};
    for (const auto& w : weights) out.push_back({&tensor(f, layer_tensor(l, w.name), w.rows, w.cols), w.cls});
}

// ---- the reference: the same blocks in double ----------------------------------------

struct dense {  // rows x cols, row-major
    std::size_t rows = 0, cols = 0;
    std::vector<double> v;
    double* row(std::size_t i) { return v.data() + i * cols; }
    const double* row(std::size_t i) const { return v.data() + i * cols; }
};

dense make(std::size_t rows, std::size_t cols) {
    return {rows, cols, std::vector<double>(rows * cols, 0.0)};
}

/// y = x W^T + b: W is out x in, as the file stores it.
dense linear(const dense& x, const std::vector<double>& w, const std::vector<double>& b, std::size_t out) {
    dense y = make(x.rows, out);
    for (std::size_t i = 0; i < x.rows; ++i)
        for (std::size_t o = 0; o < out; ++o) {
            const double* wr = w.data() + o * x.cols;
            double s = b[o];
            for (std::size_t k = 0; k < x.cols; ++k) s += wr[k] * x.row(i)[k];
            y.row(i)[o] = s;
        }
    return y;
}

dense layer_norm(const dense& x, const std::vector<double>& g, const std::vector<double>& b, double eps) {
    dense y = make(x.rows, x.cols);
    const auto n = static_cast<double>(x.cols);
    for (std::size_t i = 0; i < x.rows; ++i) {
        double mean = 0, var = 0;
        for (std::size_t k = 0; k < x.cols; ++k) mean += x.row(i)[k];
        mean /= n;
        for (std::size_t k = 0; k < x.cols; ++k) var += (x.row(i)[k] - mean) * (x.row(i)[k] - mean);
        const double scale = 1.0 / std::sqrt(var / n + eps);
        for (std::size_t k = 0; k < x.cols; ++k) y.row(i)[k] = (x.row(i)[k] - mean) * scale * g[k] + b[k];
    }
    return y;
}

dense attention(const dense& q, const dense& k, const dense& v, std::size_t heads) {
    const std::size_t n = q.rows, hd = q.cols / heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    dense out = make(n, q.cols);
    std::vector<double> p(n);
    for (std::size_t h = 0; h < heads; ++h)
        for (std::size_t i = 0; i < n; ++i) {
            double top = -INFINITY;
            for (std::size_t j = 0; j < n; ++j) {
                double s = 0;
                for (std::size_t c = h * hd; c < (h + 1) * hd; ++c) s += q.row(i)[c] * k.row(j)[c];
                p[j] = scale * s;
                top = std::max(top, p[j]);
            }
            double sum = 0;
            for (std::size_t j = 0; j < n; ++j) sum += (p[j] = std::exp(p[j] - top));
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t c = h * hd; c < (h + 1) * hd; ++c) out.row(i)[c] += p[j] / sum * v.row(j)[c];
        }
    return out;
}

double gelu(double x) {  // GELU's tanh form, which ggml's table holds, in double
    const double k = std::sqrt(2.0 / 3.14159265358979323846);
    return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}

void add_into(dense& x, const dense& y) {
    for (std::size_t i = 0; i < x.v.size(); ++i) x.v[i] += y.v[i];
}

dense reference(const syn::gguf::gguf_file& f, const shape& s, const std::vector<float>& input, std::size_t n) {
    dense x = make(n, s.d);
    std::copy(input.begin(), input.end(), x.v.begin());
    for (std::size_t l = 0; l < s.layers; ++l) {
        const auto w = [&](const char* suffix, std::size_t rows, std::size_t cols) {
            return decode(f, layer_tensor(l, suffix), rows, cols);
        };
        const dense h = layer_norm(x, w("ln1.weight", 1, s.d), w("ln1.bias", 1, s.d), s.eps);
        const dense q = linear(h, w("attn_q.weight", s.d, s.d), w("attn_q.bias", 1, s.d), s.d);
        const dense k = linear(h, w("attn_k.weight", s.d, s.d), w("attn_k.bias", 1, s.d), s.d);
        const dense v = linear(h, w("attn_v.weight", s.d, s.d), w("attn_v.bias", 1, s.d), s.d);
        add_into(x, linear(attention(q, k, v, s.heads), w("attn_out.weight", s.d, s.d), w("attn_out.bias", 1, s.d), s.d));
        dense up = linear(layer_norm(x, w("ln2.weight", 1, s.d), w("ln2.bias", 1, s.d), s.eps),
                          w("ffn_up.weight", s.ffn, s.d), w("ffn_up.bias", 1, s.ffn), s.ffn);
        for (double& e : up.v) e = gelu(e);
        add_into(x, linear(up, w("ffn_down.weight", s.d, s.ffn), w("ffn_down.bias", 1, s.d), s.d));
    }
    return x;
}

}  // namespace

int main(int argc, char** argv) try {
    eaw::options o(argc, argv);
    if (o.help()) {
        std::cout << usage;
        return 0;
    }
    eaw::description d;
    d.workload = "encoder";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    const std::string model = o.str("model", "");
    if (model.empty()) throw std::invalid_argument("--model is required (a GGUF file: models/synthetic.py)");
    const long long seq = o.integer("seq", 197);
    if (seq < 1 || seq > 1 << 16) throw std::invalid_argument("--seq: 1 to 65536 tokens");
    const long long threads = o.integer("threads", std::max(eaw::physical_cores(), 1));
    if (threads < 1 || threads > 4096) throw std::invalid_argument("--threads: 1 to 4096");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const eaw::synapse::model_file file(model);
    const syn::gguf::gguf_file& f = file.gguf();
    const shape s = read_shape(f);
    const auto n = static_cast<std::size_t>(seq);

    // The graph: clip.cpp's SigLIP block, as synapse's load_clip builds it.
    syn::graph::graph_builder b(n);
    const auto linear_op = [&](const matrix_ref& w, const matrix_ref& bias, tensor_id h) {
        return b.add_bias(b.matmul(w, h), bias);
    };
    const tensor_id input = b.input(s.d);
    tensor_id x = input;
    std::vector<eaw::synapse::product> products;
    const float scale = 1.0f / std::sqrt(static_cast<float>(s.d / s.heads));
    for (std::size_t l = 0; l < s.layers; ++l) {
        const auto w = [&](const char* suffix, std::size_t rows, std::size_t cols) {
            return bind_weight(f, layer_tensor(l, suffix), rows, cols);
        };
        add_products(f, s, l, products);
        const tensor_id h = b.layer_norm(x, w("ln1.weight", 1, s.d), w("ln1.bias", 1, s.d), s.eps);
        const tensor_id attn = b.self_attention(linear_op(w("attn_q.weight", s.d, s.d), w("attn_q.bias", 1, s.d), h),
                                                linear_op(w("attn_k.weight", s.d, s.d), w("attn_k.bias", 1, s.d), h),
                                                linear_op(w("attn_v.weight", s.d, s.d), w("attn_v.bias", 1, s.d), h),
                                                s.heads, scale);
        x = b.add(linear_op(w("attn_out.weight", s.d, s.d), w("attn_out.bias", 1, s.d), attn), x);
        const tensor_id h2 = b.layer_norm(x, w("ln2.weight", 1, s.d), w("ln2.bias", 1, s.d), s.eps);
        const tensor_id up = b.gelu(linear_op(w("ffn_up.weight", s.ffn, s.d), w("ffn_up.bias", 1, s.ffn), h2));
        x = b.add(x, linear_op(w("ffn_down.weight", s.d, s.ffn), w("ffn_down.bias", 1, s.d), up));
    }
    b.output(x);
    auto g = std::move(b).finalize();
    if (!g) throw std::runtime_error("synapse rejected the graph: " + std::string(to_string(g.error().code)));
    // synapse's session runs on a team of MTL5's process-wide pool, which is one thread
    // unless sized before its first use: size it to --threads (clamped to the hardware).
    mtl::parallel::configure(static_cast<unsigned>(threads));
    syn::graph::session sess(*g, static_cast<unsigned>(threads));

    std::mt19937_64 gen(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> tokens(n * s.d);
    for (float& t : tokens) t = normal(gen);

    // One update: the tokens in, the blocks run, the output complete.
    auto update = [&] {
        const std::span<float> in = sess.tensor(input);
        std::copy(tokens.begin(), tokens.end(), in.begin());
        if (!sess.run_rows(n)) throw std::logic_error("synapse refused the run");
    };

    d.format = eaw::synapse::variant_by_class(f, products, {"attn", "ffn"});
    d.parameters = {{"d_model", s.d}, {"heads", s.heads}, {"ffn", s.ffn}, {"layers", s.layers}, {"seq", n}};
    d.input_shape = {n, s.d};
    // The products' FMAs: the four d x d projections and the two FFN products per token,
    // and the attention's Q K^T and its weighted sum of V (n^2 d each).
    const auto dn = static_cast<double>(n), dd = static_cast<double>(s.d), df = static_cast<double>(s.ffn);
    d.work_per_update = static_cast<double>(s.layers) * (2.0 * dn * (4.0 * dd * dd + 2.0 * dd * df) + 4.0 * dn * dn * dd);
    d.threads = static_cast<int>(sess.threads());
    eaw::synapse::describe(d, file, sess.memory().arena_bytes, sess.state_bytes());

    const auto t = eaw::run(sched, update);

    const std::span<const float> y = sess.tensor(x);
    const dense ref = reference(f, s, tokens, n);
    const auto p = eaw::synapse::compare(y.first(n * s.d), ref.v, d.format,
                                         "normwise (Frobenius) over the seq x d_model output, against the "
                                         "same blocks in double with GELU's tanh form, on the file's weights "
                                         "dequantized and unquantized activations; max_abs_error elementwise");
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "eaw-encoder: " << e.what() << '\n' << usage;
    return 2;
}
