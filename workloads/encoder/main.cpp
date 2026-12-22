// eaw-encoder: the transformer stage's encoder, on synapse: L ViT encoder blocks over a
// sequence of N tokens, read from a GGUF file (models/synthetic.py writes them).
//
//   eaw-encoder --machine intel_core_i7_12700k --model models/cache/encoder-d256.gguf
//               --seq 197 [--threads T (default: the physical cores)] [--space host|shared]
//               [--part blocks|gemms] [--warmup 100] [--updates 1000 | --duration S]
//               [--rate HZ] [--seed 1] [--out result.json]
//
// --space shared runs synapse's session in the device backend's shared memory, which runs
// each node MTL5 has a GPU operation for on the GPU (the products, the layer norms, the
// biases, GELU and the residual adds) and the self-attention on the host (#7; synapse
// #100). device and copy are not offered: a device-memory session needs a GPU operation
// for every node (graph/gpu.hpp). On Vulkan the result's utilization is the GPU's own
// time in the timed updates, by shader, from MTL5's timestamps.
//
// --part gemms is the vendor library's ceiling for the same blocks: their six products
// per layer and nothing else, as f32 gemms in device memory (cuBLAS, rocBLAS, MPS, or
// MTL5's Vulkan shader), with --space device. A lower bound on the blocks' time.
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
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <branes/synapse/graph/graph.hpp>
#include <branes/synapse/graph/session.hpp>
#include <branes/synapse/models/clip.hpp>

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
    "eaw-encoder --machine ID --model FILE.gguf --seq N [--threads T] [--reference FILE.gguf]\n"
    "            [--space host|shared] [--part blocks | --part gemms --space device]\n"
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

dense reference_blocks(const syn::gguf::gguf_file& f, const shape& s, const std::vector<float>& input, std::size_t n) {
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

/// The blocks' graph, as synapse's load_clip builds each: its input, its output and the
/// product weights by class.
struct blocks {
    syn::graph::compute_graph graph;
    tensor_id input = syn::graph::invalid_tensor, output = syn::graph::invalid_tensor;
    std::vector<eaw::synapse::product> products;
};

blocks build_blocks(const syn::gguf::gguf_file& f, const shape& s, std::size_t n) {
    syn::graph::graph_builder b(n);
    const auto linear_op = [&](const matrix_ref& w, const matrix_ref& bias, tensor_id h) {
        return b.add_bias(b.matmul(w, h), bias);
    };
    std::vector<eaw::synapse::product> products;
    const tensor_id input = b.input(s.d);
    tensor_id x = input;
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
    return {std::move(*g), input, x, std::move(products)};
}

/// An mmproj file's encoder, synapse's load_clip: the product weights by class (attn, ffn
/// and the projector, proj), each checked for its shape. Some files swap the FFN's names
/// (SmolVLM's ffn_down is the d_model -> FFN product), which clip.cpp and load_clip
/// detect by ffn_down's input width; so does this.
std::vector<eaw::synapse::product> clip_products(const syn::gguf::gguf_file& f, const syn::models::clip_config& c) {
    std::vector<eaw::synapse::product> out;
    for (std::size_t l = 0; l < c.n_layer; ++l) {
        const syn::gguf::tensor_info* down = f.find_tensor(layer_tensor(l, "ffn_down.weight"));
        const bool swapped = down != nullptr && down->ne[0] == c.n_embd;
        const std::size_t up_rows = swapped ? c.n_embd : c.n_ff, up_cols = swapped ? c.n_ff : c.n_embd;
        const struct {
            const char* name;
            std::size_t rows, cols;
            const char* cls;
        } weights[] = {{"attn_q.weight", c.n_embd, c.n_embd, "attn"},  {"attn_k.weight", c.n_embd, c.n_embd, "attn"},
                       {"attn_v.weight", c.n_embd, c.n_embd, "attn"},  {"attn_out.weight", c.n_embd, c.n_embd, "attn"},
                       {"ffn_up.weight", up_rows, up_cols, "ffn"},     {"ffn_down.weight", up_cols, up_rows, "ffn"}};
        for (const auto& w : weights) out.push_back({&tensor(f, layer_tensor(l, w.name), w.rows, w.cols), w.cls});
    }
    out.push_back({&tensor(f, "mm.model.fc.weight", c.n_embd_text, c.n_embd * c.scale_factor * c.scale_factor),
                   "proj"});
    return out;
}

syn::models::clip_model load_clip_or_throw(const eaw::synapse::model_file& m) {
    auto r = syn::models::load_clip(m.gguf());
    if (!r)
        throw std::runtime_error("synapse cannot build " + m.path() + ": " + std::string(to_string(r.error().code)) +
                                 (r.error().name.empty() ? "" : " (" + r.error().name + ")"));
    return std::move(*r);
}

/// An mmproj file (a released model's image encoder, models/released.py): one update
/// encodes one image tile, the patch embedding, the ViT and the projector, as clip.cpp
/// does. It has no double reference: its precision is against --reference, the same
/// encoder in another scheme (F32), in synapse, on the same image.
/// seq: the --seq given, or 0; an image encoder's sequence is its image's patches.
template <typename Space>
int run_clip(eaw::description& d, const eaw::synapse::model_file& file, const std::string& reference,
             std::size_t seq, unsigned threads, std::uint64_t seed, const eaw::schedule& sched,
             const std::string& out) {
    if (reference.empty())
        throw std::invalid_argument("an mmproj file has no double reference: give --reference, the same "
                                    "encoder in F32 (models/released.py)");
    const syn::gguf::gguf_file& f = file.gguf();
    const syn::models::clip_model m = load_clip_or_throw(file);
    const syn::models::clip_config& c = m.config;
    syn::graph::session<Space> sess(m.graph, threads);

    // An image already normalized (clip.cpp's clip_image_f32): N(0, 1) per channel value.
    std::mt19937_64 gen(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> image(3 * c.image_size * c.image_size);
    for (float& v : image) v = normal(gen);
    const std::size_t grid = c.grid(), patches = grid * grid, s2 = c.scale_factor * c.scale_factor,
                      tokens = patches / s2;
    if (seq != 0 && seq != patches)
        throw std::invalid_argument("--seq " + std::to_string(seq) + ": this image encoder's sequence is its " +
                                    std::to_string(patches) + " patches");
    std::vector<float> emb(tokens * c.n_embd_text);
    auto update = [&] {
        if (!syn::models::encode(sess, m, image, emb)) throw std::logic_error("synapse refused the image");
    };

    const auto products = clip_products(f, c);
    d.format = eaw::synapse::variant_by_class(f, products, {"attn", "ffn", "proj"});
    d.parameters = {{"d_model", c.n_embd}, {"heads", c.n_head}, {"ffn", c.n_ff},        {"layers", c.n_layer},
                    {"seq", patches},      {"image_size", c.image_size}, {"patch_size", c.patch_size},
                    {"tokens", tokens},    {"d_text", c.n_embd_text}};
    if (!file.slug().empty()) d.parameters.emplace_back("model", file.slug());
    d.input_shape = {3, c.image_size, c.image_size};
    // The products' FMAs: the patch embedding (3 p^2 inputs per patch), the blocks as the
    // synthetic encoder's over seq = the patches, and the projector (d_model s^2 inputs
    // per output token).
    const auto dn = static_cast<double>(patches), dd = static_cast<double>(c.n_embd), df = static_cast<double>(c.n_ff);
    d.work_per_update =
        2.0 * dn * 3.0 * static_cast<double>(c.patch_size * c.patch_size) * dd +
        static_cast<double>(c.n_layer) * (2.0 * dn * (4.0 * dd * dd + 2.0 * dd * df) + 4.0 * dn * dn * dd) +
        2.0 * static_cast<double>(tokens) * dd * static_cast<double>(s2) * static_cast<double>(c.n_embd_text);
    d.threads = static_cast<int>(sess.threads());
    eaw::synapse::describe(d, file, sess.memory().arena_bytes, sess.state_bytes());

    // The reference, opened and checked before the run, so a bad file fails at once.
    const eaw::synapse::model_file rfile(reference);
    file.check_same_origin(rfile);
    const syn::models::clip_model rm = load_clip_or_throw(rfile);
    const syn::models::clip_config& rc = rm.config;
    if (rc.image_size != c.image_size || rc.patch_size != c.patch_size || rc.n_embd != c.n_embd ||
        rc.n_ff != c.n_ff || rc.n_layer != c.n_layer || rc.n_head != c.n_head || rc.eps != c.eps ||
        rc.scale_factor != c.scale_factor || rc.n_embd_text != c.n_embd_text)
        throw std::runtime_error("--reference " + reference + " is not the same shape of encoder");
    const std::string rformat =
        eaw::synapse::variant_by_class(rfile.gguf(), clip_products(rfile.gguf(), rc), {"attn", "ffn", "proj"});
    eaw::synapse::check_same_rest(file, rfile, products);

    const eaw::synapse::gpu_profile profile(d.where, eaw::synapse::gpu_matmul_work(sess, m.graph, patches));
    const auto t = eaw::run(sched, update, profile.starter());
    profile.finish(d, t);
    if constexpr (syn::graph::session<Space>::gpu) d.notes += "; " + eaw::synapse::gpu_nodes_note(sess, m.graph);

    syn::graph::session rsess(rm.graph, threads);
    std::vector<float> remb(emb.size());
    if (!syn::models::encode(rsess, rm, image, remb)) throw std::logic_error("synapse refused the reference image");
    const std::vector<double> ref(remb.begin(), remb.end());
    const auto p = eaw::synapse::compare(emb, ref, d.format,
                                         "normwise (Frobenius) over the tokens x d_text image embeddings, against "
                                         "the --reference encoder in synapse on the same image; max_abs_error "
                                         "elementwise; cosine_similarity of the two",
                                         rformat);
    d.notes += "; reference " + std::filesystem::path(reference).filename().string();
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

/// --part gemms: the blocks' products alone, as f32 gemms in device memory through the
/// backend's library (eaw::synapse::gemm_ceiling), the vendor's ceiling for the blocks.
int run_gemms(eaw::description& d, const std::vector<eaw::synapse::product>& products, std::size_t n,
              std::uint64_t seed, const eaw::schedule& sched, const std::string& out) {
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if (d.where != eaw::space::device)
        throw std::invalid_argument("--part gemms runs in device memory: give --space device");
    std::vector<std::pair<std::size_t, std::size_t>> shapes;
    for (const auto& pr : products) shapes.emplace_back(pr.tensor->ne[1], pr.tensor->ne[0]);
    eaw::synapse::gemm_ceiling ceiling(shapes, n, seed);
    d.format = "f32";   // the id's part=gemms tells it from the blocks' f32 run
    d.parameters.emplace_back("part", "gemms");
    d.work_per_update = ceiling.work();
    d.notes = "the blocks' " + std::to_string(shapes.size()) +
              " products only, as f32 gemms in device memory through " + eaw::synapse::gemm_library() + " on " +
              eaw::runtime_of(d.where) +
              ": the vendor library's ceiling for the blocks, not a competitor";
    const eaw::synapse::gpu_profile profile(d.where, ceiling.work());
    const auto t = eaw::run(sched, [&] { ceiling.update(); }, profile.starter());
    profile.finish(d, t);
    eaw::emit(eaw::result(d, sched, t, ceiling.check()), out);
    return 0;
#else
    (void)d, (void)products, (void)n, (void)seed, (void)sched, (void)out;
    throw std::invalid_argument("--part gemms: this build has no device backend");
#endif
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
    const bool seq_given = o.has("seq");
    const long long seq = o.integer("seq", 197);
    if (seq < 1 || seq > 1 << 16) throw std::invalid_argument("--seq: 1 to 65536 tokens");
    const long long threads = o.integer("threads", std::max(eaw::physical_cores(), 1));
    if (threads < 1 || threads > 4096) throw std::invalid_argument("--threads: 1 to 4096");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const std::string reference = o.str("reference", "");
    d.where = eaw::parse_space(o.str("space", "host"));
    const std::string part = o.str("part", "blocks");
    if (part != "blocks" && part != "gemms") throw std::invalid_argument("--part: blocks or gemms, not '" + part + "'");
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();
    if (part == "gemms") {
        if (!reference.empty()) throw std::invalid_argument("--part gemms takes no --reference");
        if (d.where != eaw::space::device)
            throw std::invalid_argument("--part gemms runs in device memory: give --space device");
        if (!eaw::has_device) throw std::invalid_argument("--part gemms: this build has no device backend");
    }

    const eaw::synapse::model_file file(model);
    // synapse's session runs on a team of MTL5's process-wide pool, which is one thread
    // unless sized before its first use: size it to --threads (clamped to the hardware).
    mtl::parallel::configure(static_cast<unsigned>(threads));
    if (file.gguf().get<std::string_view>("general.architecture") == std::string_view{"clip"}) {
        if (part == "gemms") throw std::invalid_argument("--part gemms: the synthetic encoder's blocks only");
        return eaw::synapse::with_session_space(d.where, [&]<typename Space>() {
            return run_clip<Space>(d, file, reference, seq_given ? static_cast<std::size_t>(seq) : 0,
                                   static_cast<unsigned>(threads), seed, sched, out);
        });
    }

    const syn::gguf::gguf_file& f = file.gguf();
    const shape s = read_shape(f);
    const auto n = static_cast<std::size_t>(seq);
    const blocks bl = build_blocks(f, s, n);
    d.parameters = {{"d_model", s.d}, {"heads", s.heads}, {"ffn", s.ffn}, {"layers", s.layers}, {"seq", n}};
    d.input_shape = {n, s.d};
    if (part == "gemms") return run_gemms(d, bl.products, n, seed, sched, out);
    return eaw::synapse::with_session_space(d.where, [&]<typename Space>() {
    syn::graph::session<Space> sess(bl.graph, static_cast<unsigned>(threads));

    std::mt19937_64 gen(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> tokens(n * s.d);
    for (float& t : tokens) t = normal(gen);

    // One update: the tokens in, the blocks run, the output complete.
    auto update = [&] {
        const std::span<float> in = sess.tensor(bl.input);
        std::copy(tokens.begin(), tokens.end(), in.begin());
        if (!sess.run_rows(n)) throw std::logic_error("synapse refused the run");
    };

    d.format = eaw::synapse::variant_by_class(f, bl.products, {"attn", "ffn"});
    // The products' FMAs: the four d x d projections and the two FFN products per token,
    // and the attention's Q K^T and its weighted sum of V (n^2 d each).
    const auto dn = static_cast<double>(n), dd = static_cast<double>(s.d), df = static_cast<double>(s.ffn);
    d.work_per_update = static_cast<double>(s.layers) * (2.0 * dn * (4.0 * dd * dd + 2.0 * dd * df) + 4.0 * dn * dn * dd);
    d.threads = static_cast<int>(sess.threads());
    eaw::synapse::describe(d, file, sess.memory().arena_bytes, sess.state_bytes());

    // The --reference file, opened and checked before the run, so a bad one fails at once.
    std::optional<eaw::synapse::model_file> rfile;
    std::optional<blocks> rb;
    std::string rformat;
    if (!reference.empty()) {
        rfile.emplace(reference);
        file.check_same_origin(*rfile);
        const shape rs = read_shape(rfile->gguf());
        if (rs.d != s.d || rs.heads != s.heads || rs.ffn != s.ffn || rs.layers != s.layers || rs.eps != s.eps)
            throw std::runtime_error("--reference " + reference + " is not the same shape of model");
        rb.emplace(build_blocks(rfile->gguf(), rs, n));
        rformat = eaw::synapse::variant_by_class(rfile->gguf(), rb->products, {"attn", "ffn"});
        eaw::synapse::check_same_rest(file, *rfile, bl.products);
    }

    const eaw::synapse::gpu_profile profile(d.where, eaw::synapse::gpu_matmul_work(sess, bl.graph, n));
    const auto t = eaw::run(sched, update, profile.starter());
    profile.finish(d, t);
    if constexpr (syn::graph::session<Space>::gpu) d.notes += "; " + eaw::synapse::gpu_nodes_note(sess, bl.graph);

    const std::span<const float> y = sess.tensor(bl.output).first(n * s.d);
    eaw::precision p;
    if (reference.empty()) {
        const dense ref = reference_blocks(f, s, tokens, n);
        p = eaw::synapse::compare(y, ref.v, d.format,
                                  "normwise (Frobenius) over the seq x d_model output, against the "
                                  "same blocks in double with GELU's tanh form, on the file's weights "
                                  "dequantized and unquantized activations; max_abs_error elementwise");
    } else {
        // The same blocks of the --reference file (its F32 weights, say), in synapse, on the
        // same tokens: the error of the weights' scheme as well as of the arithmetic.
        syn::graph::session rsess(rb->graph, static_cast<unsigned>(threads));
        std::copy(tokens.begin(), tokens.end(), rsess.tensor(rb->input).begin());
        if (!rsess.run_rows(n)) throw std::logic_error("synapse refused the reference run");
        const std::span<const float> ry = rsess.tensor(rb->output).first(n * s.d);
        const std::vector<double> ref(ry.begin(), ry.end());
        p = eaw::synapse::compare(y, ref, d.format,
                                  "normwise (Frobenius) over the seq x d_model output, against the same "
                                  "blocks of the --reference model in synapse on the same tokens; "
                                  "max_abs_error elementwise",
                                  rformat);
        d.notes += "; reference " + std::filesystem::path(reference).filename().string();
    }
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
    });
} catch (const std::exception& e) {
    std::cerr << "eaw-encoder: " << e.what() << '\n' << usage;
    return 2;
}
