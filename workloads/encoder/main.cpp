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
// activations are f32, as synapse computes; the weights are in the file's scheme, which
// names the result's variant (f32 for F32 weights).
//
// The precision is the error of the output against the same blocks in double, with the
// same weights (dequantized) and GELU's tanh form, which ggml and synapse compute, in
// double (synapse's goes through binary16, as ggml's table does): normwise over the
// N x d_model output, its largest elementwise error, and the cosine similarity of the two.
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
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <branes/synapse/gguf/mapped_file.hpp>
#include <branes/synapse/gguf/reader.hpp>
#include <branes/synapse/gguf/tensor_type.hpp>
#include <branes/synapse/gguf/tensor_view.hpp>
#include <branes/synapse/graph/graph.hpp>
#include <branes/synapse/graph/session.hpp>

#include <mtl/parallel/thread_pool.hpp>

#include <eaw/runner.hpp>

#ifndef EAW_SYNAPSE_COMMIT
#define EAW_SYNAPSE_COMMIT "unknown"
#endif

namespace {

namespace syn = branes::synapse;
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

std::size_t count(const syn::gguf::gguf_file& f, const std::string& key) {
    const auto v = f.get<std::uint32_t>(key);
    if (!v || *v == 0) throw std::runtime_error("the model has no positive uint32 " + key);
    return *v;
}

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

const syn::gguf::tensor_info& tensor(const syn::gguf::gguf_file& f, const std::string& name, std::size_t rows,
                                     std::size_t cols) {
    const syn::gguf::tensor_info* t = f.find_tensor(name);
    if (t == nullptr) throw std::runtime_error("the model has no tensor " + name);
    if (t->ne[0] != cols || t->ne[1] * t->ne[2] * t->ne[3] != rows)
        throw std::runtime_error(name + " is not " + std::to_string(rows) + " x " + std::to_string(cols));
    return *t;
}

/// Tensor `name` as a rows x cols matrix in its scheme.
matrix_ref bind_weight(const syn::gguf::gguf_file& f, const std::string& name, std::size_t rows, std::size_t cols) {
    std::optional<matrix_ref> m;
    if (!syn::gguf::visit_matrix(f, tensor(f, name, rows, cols), [&](const auto& view) { m = view; }))
        throw std::runtime_error(name + " is in a format synapse cannot compute with");
    return *m;
}

/// Tensor `name`, rows x cols, decoded to double, row by row.
std::vector<double> decode(const syn::gguf::gguf_file& f, const std::string& name, std::size_t rows,
                           std::size_t cols) {
    std::vector<double> out(rows * cols);
    std::vector<float> row(cols);
    syn::gguf::visit_matrix(f, tensor(f, name, rows, cols), [&](const auto& view) {
        for (std::size_t r = 0; r < rows; ++r) {
            view.decode_row(r, row.data());
            std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(r * cols));
        }
    });
    return out;
}

std::string scheme_name(const syn::gguf::tensor_info& t) {
    const auto info = syn::gguf::tensor_type_traits(t.type);
    std::string s = info ? std::string(info->name) : "type" + std::to_string(static_cast<int>(t.type));
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

/// The schemes of layer l's product weights, each checked for its shape first.
void add_schemes(const syn::gguf::gguf_file& f, const shape& s, std::size_t l, std::set<std::string>& out) {
    const std::pair<const char*, std::pair<std::size_t, std::size_t>> weights[] = {
        {"attn_q.weight", {s.d, s.d}}, {"attn_k.weight", {s.d, s.d}},   {"attn_v.weight", {s.d, s.d}},
        {"attn_out.weight", {s.d, s.d}}, {"ffn_up.weight", {s.ffn, s.d}}, {"ffn_down.weight", {s.d, s.ffn}}};
    for (const auto& [name, rc] : weights) out.insert(scheme_name(tensor(f, layer_tensor(l, name), rc.first, rc.second)));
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

eaw::precision error_of(std::span<const float> y, const dense& ref, const std::string& format) {
    eaw::precision p{format, "f64", 0.0, 0.0,
                     "normwise (Frobenius) over the seq x d_model output, against the same blocks in "
                     "double with GELU's tanh form; max_abs_error elementwise"};
    double err2 = 0, ref2 = 0, dot = 0, y2 = 0;
    for (std::size_t i = 0; i < ref.v.size(); ++i) {
        const double e = static_cast<double>(y[i]) - ref.v[i];
        p.max_abs_error = std::max(p.max_abs_error, std::fabs(e));
        err2 += e * e;
        ref2 += ref.v[i] * ref.v[i];
        dot += static_cast<double>(y[i]) * ref.v[i];
        y2 += static_cast<double>(y[i]) * static_cast<double>(y[i]);
    }
    p.max_rel_error = ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0;
    p.cosine_similarity = y2 > 0 && ref2 > 0 ? dot / std::sqrt(y2 * ref2) : 0.0;
    return p;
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

    auto map = syn::gguf::mapped_file::open(model);
    if (!map) throw std::runtime_error("cannot read " + model + ": " + std::string(to_string(map.error().code)));
    auto parsed = syn::gguf::parse(map->bytes());
    if (!parsed)
        throw std::runtime_error(model + " is not a GGUF file synapse reads: " +
                                 std::string(to_string(parsed.error().code)));
    const syn::gguf::gguf_file& f = *parsed;
    const shape s = read_shape(f);
    const auto n = static_cast<std::size_t>(seq);

    // The graph: clip.cpp's SigLIP block, as synapse's load_clip builds it.
    syn::graph::graph_builder b(n);
    const auto linear_op = [&](const matrix_ref& w, const matrix_ref& bias, tensor_id h) {
        return b.add_bias(b.matmul(w, h), bias);
    };
    const tensor_id input = b.input(s.d);
    tensor_id x = input;
    std::set<std::string> schemes;
    const float scale = 1.0f / std::sqrt(static_cast<float>(s.d / s.heads));
    for (std::size_t l = 0; l < s.layers; ++l) {
        const auto w = [&](const char* suffix, std::size_t rows, std::size_t cols) {
            return bind_weight(f, layer_tensor(l, suffix), rows, cols);
        };
        add_schemes(f, s, l, schemes);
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

    d.format = schemes.size() == 1 ? *schemes.begin() : "mixed";
    d.parameters = {{"d_model", s.d}, {"heads", s.heads}, {"ffn", s.ffn}, {"layers", s.layers}, {"seq", n}};
    d.input_shape = {n, s.d};
    // The products' FMAs: the four d x d projections and the two FFN products per token,
    // and the attention's Q K^T and its weighted sum of V (n^2 d each).
    const auto dn = static_cast<double>(n), dd = static_cast<double>(s.d), df = static_cast<double>(s.ffn);
    d.work_per_update = static_cast<double>(s.layers) * (2.0 * dn * (4.0 * dd * dd + 2.0 * dd * df) + 4.0 * dn * dn * dd);
    d.threads = static_cast<int>(sess.threads());
    d.dependencies = {{"synapse", EAW_SYNAPSE_COMMIT}};
    std::uint64_t weight_bytes = 0;
    for (const auto& t : f.tensors()) weight_bytes += t.nbytes;
    d.memory = eaw::json::object{
        {"model_mb", static_cast<double>(weight_bytes) / 1e6},
        {"allocated_mb", static_cast<double>(sess.memory().arena_bytes + sess.state_bytes()) / 1e6},
    };
    d.notes = "model " + std::filesystem::path(model).filename().string();
    if (const auto seed_of = f.get<std::uint32_t>("eaw.synthetic.seed")) {
        d.notes += ": synthetic, seed " + std::to_string(*seed_of);
        if (const auto writer = f.get<std::string_view>("eaw.synthetic.writer"))
            d.notes += ", written by " + std::string(*writer);
    }

    const auto t = eaw::run(sched, update);

    const std::span<const float> y = sess.tensor(x);
    const auto p = error_of(y.first(n * s.d), reference(f, s, tokens, n), d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "eaw-encoder: " << e.what() << '\n' << usage;
    return 2;
}
