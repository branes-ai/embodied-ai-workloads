// eaw-decoder: the transformer stage's decoder step, on synapse: one token through a Llama
// model with P tokens already in its KV cache, read from a GGUF file (models/synthetic.py
// writes them; synapse's load_llama builds the graph, as llama.cpp's llm_build_llama).
//
//   eaw-decoder --machine intel_core_i7_12700k --model models/cache/decoder-d256.gguf
//               --context 256 [--threads T (default: the physical cores)] [--space host|shared]
//               [--part blocks|gemms] [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//               [--seed 1] [--out result.json]
//
// --space shared runs synapse's session in the device backend's shared memory: the
// products, the RMS norms and the residual adds on the GPU, and the embedding, RoPE, the
// attention over the cache and the FFN's element-wise product on the host (#7; synapse
// #100). device and copy are not offered until MTL5 has GPU operations for those
// (stillwater-sc/mtl5#1137). On Vulkan the result's utilization is the GPU's own time in
// the timed updates, by shader, from MTL5's timestamps.
//
// --part gemms is the vendor library's ceiling for the step's products: per layer the
// seven, and the logits' projection, as f32 products of one column in device memory
// (cuBLAS, rocBLAS, MPS, or MTL5's Vulkan shader), with --space device. The attention
// over the cache is not in it. A lower bound on the step's time.
//
// Before the timed updates, P random tokens are decoded one by one, which fills the KV
// cache with P positions. One update decodes token P + 1 at position P: per block,
//
//   h = rms_norm(x); q = rope(Wq h), k = rope(Wk h), v = Wv h
//   x = x + Wo attention(q, k, v over the cache's P + 1 positions)
//   x = x + Wdown (silu(Wgate h2) * (Wup h2)),  h2 = rms_norm(x)
//
// and then the logits, Wout rms_norm(x) with Wout tied to the token embeddings. Every
// update decodes at the same position, overwriting its own K and V, so each sees P + 1
// positions. The activations are f32, as synapse computes; the KV cache is F16, its only
// format, which the result records as kv_cache; the weights are in the file's schemes,
// which name the result's variant as the encoder's do (classes attn, ffn and embd, the
// embeddings and the logits' projection).
//
// The precision compares the step's logits with the same model in double over the whole
// sequence (the same weights dequantized, K and V unrounded): normwise, the largest
// elementwise error, the cosine similarity, and the KL divergence of the reference's
// next-token distribution from the step's. With quantized weights it is the arithmetic's
// error, not the weights': synapse quantizes the activations to Q8_0 or Q8_K for its
// integer dot products. The weights' own error against F32 is measured on released models.
//
// The memory is synapse's: the weights in their scheme (model_mb), and the session's arena
// and states, the KV cache of P + 1 positions included (allocated_mb), in MB of 10^6 bytes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <branes/synapse/graph/graph.hpp>
#include <branes/synapse/graph/session.hpp>
#include <branes/synapse/models/llama.hpp>

#include <mtl/parallel/thread_pool.hpp>

#include <eaw/runner.hpp>
#include <eaw/synapse.hpp>

namespace {

namespace syn = branes::synapse;
using eaw::synapse::decode;
using eaw::synapse::tensor;

constexpr const char* usage =
    "eaw-decoder --machine ID --model FILE.gguf --context P [--threads T] [--reference FILE.gguf]\n"
    "            [--space host|shared] [--part blocks | --part gemms --space device]\n"
    "            [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

std::string layer_tensor(std::size_t layer, const char* suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

/// Refuses a model the double reference does not compute: load_llama also builds Qwen2
/// and Mistral 3 (biases, NeoX RoPE, attention temperature), RoPE frequency factors and
/// YaRN scaling, and the reference is plain Llama, so the error would measure a
/// different function, not the step's precision.
void check_plain_llama(const syn::gguf::gguf_file& f, const syn::models::llama_config& c) {
    const auto refuse = [](const std::string& what) {
        throw std::runtime_error("the double reference computes plain Llama only, and this model has " + what);
    };
    if (c.arch != syn::models::architecture::llama || c.rope != syn::kernels::rope_mode::normal)
        refuse("another architecture than llama");
    const syn::kernels::rope_scaling none{};
    if (c.rope_scaling.freq_scale != none.freq_scale || c.rope_scaling.ext_factor != none.ext_factor ||
        c.rope_scaling.attn_factor != none.attn_factor)
        refuse("RoPE scaling");
    if (c.attn_temp_scale != 0.0f) refuse("an attention temperature");
    for (const auto& t : f.tensors()) {
        const std::string_view name = t.name;
        if (name == "rope_freqs.weight") refuse("RoPE frequency factors (rope_freqs.weight)");
        if (name.size() >= 5 && name.substr(name.size() - 5) == ".bias") refuse("a bias, " + std::string(name));
    }
}

// ---- the reference: the same model in double, over the whole sequence ---------------

struct weights {
    std::size_t rows = 0, cols = 0;
    std::vector<double> v;
    /// y = W x
    std::vector<double> apply(const std::vector<double>& x) const {
        std::vector<double> y(rows, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            const double* w = v.data() + r * cols;
            double s = 0;
            for (std::size_t c = 0; c < cols; ++c) s += w[c] * x[c];
            y[r] = s;
        }
        return y;
    }
};

weights load(const syn::gguf::gguf_file& f, const std::string& name, std::size_t rows, std::size_t cols) {
    return {rows, cols, decode(f, name, rows, cols)};
}

std::vector<double> rms_norm(const std::vector<double>& x, const weights& g, double eps) {
    double ss = 0;
    for (double e : x) ss += e * e;
    const double scale = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    std::vector<double> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale * g.v[i];
    return y;
}

/// RoPE in llama's "normal" mode: pair i of each head is (x[2i], x[2i+1]), rotated by
/// pos * base^(-2i / head_dim).
void rope(std::vector<double>& x, std::size_t head_dim, double base, std::size_t pos) {
    for (std::size_t h = 0; h < x.size() / head_dim; ++h)
        for (std::size_t i = 0; i < head_dim / 2; ++i) {
            const double theta = static_cast<double>(pos) *
                                 std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
            double& x0 = x[h * head_dim + 2 * i];
            double& x1 = x[h * head_dim + 2 * i + 1];
            const double a = x0, b = x1;
            x0 = a * std::cos(theta) - b * std::sin(theta);
            x1 = a * std::sin(theta) + b * std::cos(theta);
        }
}

std::vector<double> reference_double(const syn::gguf::gguf_file& f, const syn::models::llama_config& c,
                              const std::vector<std::uint32_t>& tokens) {
    const std::size_t n = tokens.size(), d = c.n_embd, hd = c.head_dim, kvd = c.n_head_kv * hd;
    const std::size_t group = c.n_head / c.n_head_kv;
    const weights embd = load(f, "token_embd.weight", c.n_vocab, d);
    std::vector<std::vector<double>> x(n);
    for (std::size_t t = 0; t < n; ++t) x[t].assign(embd.v.begin() + tokens[t] * d, embd.v.begin() + (tokens[t] + 1) * d);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    for (std::size_t l = 0; l < c.n_layer; ++l) {
        const auto w = [&](const char* s, std::size_t rows, std::size_t cols) {
            return load(f, layer_tensor(l, s), rows, cols);
        };
        const weights attn_norm = w("attn_norm.weight", 1, d), wq = w("attn_q.weight", c.n_head * hd, d),
                      wk = w("attn_k.weight", kvd, d), wv = w("attn_v.weight", kvd, d),
                      wo = w("attn_output.weight", d, c.n_head * hd), ffn_norm = w("ffn_norm.weight", 1, d),
                      gate = w("ffn_gate.weight", c.n_ff, d), up = w("ffn_up.weight", c.n_ff, d),
                      down = w("ffn_down.weight", d, c.n_ff);
        std::vector<std::vector<double>> q(n), k(n), v(n);
        for (std::size_t t = 0; t < n; ++t) {
            const auto h = rms_norm(x[t], attn_norm, c.rms_eps);
            q[t] = wq.apply(h);
            k[t] = wk.apply(h);
            v[t] = wv.apply(h);
            rope(q[t], hd, c.rope_base, t);
            rope(k[t], hd, c.rope_base, t);
        }
        std::vector<double> p(n);
        for (std::size_t t = 0; t < n; ++t) {
            std::vector<double> attn(c.n_head * hd, 0.0);
            for (std::size_t h = 0; h < c.n_head; ++h) {
                const std::size_t g = h / group;
                double top = -INFINITY;
                for (std::size_t s = 0; s <= t; ++s) {
                    double dot = 0;
                    for (std::size_t i = 0; i < hd; ++i) dot += q[t][h * hd + i] * k[s][g * hd + i];
                    p[s] = scale * dot;
                    top = std::max(top, p[s]);
                }
                double sum = 0;
                for (std::size_t s = 0; s <= t; ++s) sum += (p[s] = std::exp(p[s] - top));
                for (std::size_t s = 0; s <= t; ++s)
                    for (std::size_t i = 0; i < hd; ++i) attn[h * hd + i] += p[s] / sum * v[s][g * hd + i];
            }
            const auto o = wo.apply(attn);
            for (std::size_t i = 0; i < d; ++i) x[t][i] += o[i];
            const auto h2 = rms_norm(x[t], ffn_norm, c.rms_eps);
            auto a = gate.apply(h2);
            const auto u = up.apply(h2);
            for (std::size_t i = 0; i < a.size(); ++i) a[i] = a[i] / (1.0 + std::exp(-a[i])) * u[i];
            const auto dn = down.apply(a);
            for (std::size_t i = 0; i < d; ++i) x[t][i] += dn[i];
        }
    }
    const weights out_norm = load(f, "output_norm.weight", 1, d);
    const weights out = f.find_tensor("output.weight") != nullptr ? load(f, "output.weight", c.n_vocab, d) : embd;
    return out.apply(rms_norm(x.back(), out_norm, c.rms_eps));
}

}  // namespace

/// The product weights by class (attn, ffn and embd: the token embeddings, which every
/// step looks its token up in, and the logits' projection), each checked for its shape.
std::vector<eaw::synapse::product> decoder_products(const syn::gguf::gguf_file& f, const syn::models::llama_config& c) {
    const std::size_t hd = c.head_dim, kvd = c.n_head_kv * hd;
    std::vector<eaw::synapse::product> products;
    for (std::size_t l = 0; l < c.n_layer; ++l) {
        const struct {
            const char* name;
            std::size_t rows, cols;
            const char* cls;
        } weights[] = {{"attn_q.weight", c.n_head * hd, c.n_embd, "attn"},
                       {"attn_k.weight", kvd, c.n_embd, "attn"},
                       {"attn_v.weight", kvd, c.n_embd, "attn"},
                       {"attn_output.weight", c.n_embd, c.n_head * hd, "attn"},
                       {"ffn_gate.weight", c.n_ff, c.n_embd, "ffn"},
                       {"ffn_up.weight", c.n_ff, c.n_embd, "ffn"},
                       {"ffn_down.weight", c.n_embd, c.n_ff, "ffn"}};
        for (const auto& w : weights) products.push_back({&tensor(f, layer_tensor(l, w.name), w.rows, w.cols), w.cls});
    }
    // The logits' projection is output.weight if the model has one, else the embeddings,
    // which it is tied to.
    products.push_back({&tensor(f, "token_embd.weight", c.n_vocab, c.n_embd), "embd"});
    if (f.find_tensor("output.weight") != nullptr)
        products.push_back({&tensor(f, "output.weight", c.n_vocab, c.n_embd), "embd"});
    return products;
}

/// The --reference model (the same model in another scheme, F32 say), opened and checked
/// before the timed run: the same shape and forward pass, from the same release or seed.
struct reference_model {
    eaw::synapse::model_file file;
    syn::models::llama_model model;
    std::string format;

    reference_model(const std::string& path, const eaw::synapse::model_file& primary,
                    const syn::models::llama_config& c, std::size_t context)
        : file(path), model(load(file, context)) {
        primary.check_same_origin(file);
        const syn::models::llama_config& r = model.config;
        const auto& a = r.rope_scaling;
        const auto& b = c.rope_scaling;
        if (r.arch != c.arch || r.rope != c.rope || r.n_layer != c.n_layer || r.n_embd != c.n_embd ||
            r.n_ff != c.n_ff || r.n_head != c.n_head || r.n_head_kv != c.n_head_kv || r.head_dim != c.head_dim ||
            r.n_vocab != c.n_vocab || r.rms_eps != c.rms_eps || r.rope_base != c.rope_base ||
            r.n_ctx_orig != c.n_ctx_orig || r.attn_temp_scale != c.attn_temp_scale ||
            a.freq_scale != b.freq_scale || a.ext_factor != b.ext_factor || a.attn_factor != b.attn_factor ||
            a.corr_low != b.corr_low || a.corr_high != b.corr_high)
            throw std::runtime_error("--reference " + path + " is not the same model: its shape or its forward "
                                     "pass (RoPE, norm) differs");
        format = eaw::synapse::variant_by_class(file.gguf(), decoder_products(file.gguf(), r), {"attn", "ffn", "embd"});
        eaw::synapse::check_same_rest(primary, file, decoder_products(primary.gguf(), c));
    }

    static syn::models::llama_model load(const eaw::synapse::model_file& f, std::size_t context) {
        auto m = syn::models::load_llama(f.gguf(), context, 1);
        if (!m) throw std::runtime_error("synapse cannot build --reference " + f.path() + ": " +
                                         std::string(to_string(m.error().code)));
        return std::move(*m);
    }

    /// The next-token logits after the same tokens at the same positions, in synapse.
    std::vector<double> logits(const std::vector<std::uint32_t>& tokens, unsigned threads) const {
        syn::graph::session rs(model.graph, threads);
        for (std::size_t pos = 0; pos < tokens.size(); ++pos)
            if (!rs.run(syn::graph::step{tokens[pos], static_cast<std::uint32_t>(pos)}))
                throw std::logic_error("synapse refused a reference step");
        const std::span<const float> l = rs.tensor(model.logits).first(model.config.n_vocab);
        return {l.begin(), l.end()};
    }
};

/// --part gemms: the step's products alone, each layer's seven and the logits' projection
/// (the products' last: output.weight, or the tied embeddings), as f32 products of one
/// column in device memory through the backend's library (eaw::synapse::gemm_ceiling).
static int run_gemms(eaw::description& d, const std::vector<eaw::synapse::product>& products, std::uint64_t seed,
                     const eaw::schedule& sched, const std::string& out) {
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if (d.where != eaw::space::device)
        throw std::invalid_argument("--part gemms runs in device memory: give --space device");
    std::vector<std::pair<std::size_t, std::size_t>> shapes;
    for (const auto& pr : products)
        if (std::string_view{pr.cls} != "embd") shapes.emplace_back(pr.tensor->ne[1], pr.tensor->ne[0]);
    shapes.emplace_back(products.back().tensor->ne[1], products.back().tensor->ne[0]);
    eaw::synapse::gemm_ceiling ceiling(shapes, 1, seed);
    d.format = "f32";   // the id's part=gemms tells it from the blocks' f32 run
    d.parameters.emplace_back("part", "gemms");
    d.work_per_update = ceiling.work();
    d.notes = "the step's " + std::to_string(shapes.size()) +
              " products only (no attention over the cache), as f32 products of one column in device memory "
              "through " + eaw::synapse::gemm_library() + " on " + eaw::runtime_of(d.where) +
              ": the vendor library's ceiling for the step, not a competitor";
    const eaw::synapse::gpu_profile profile(d.where, ceiling.work());
    const auto t = eaw::run(sched, [&] { ceiling.update(); }, profile.starter());
    profile.finish(d, t);
    eaw::emit(eaw::result(d, sched, t, ceiling.check()), out);
    return 0;
#else
    (void)d, (void)products, (void)seed, (void)sched, (void)out;
    throw std::invalid_argument("--part gemms: this build has no device backend");
#endif
}

int main(int argc, char** argv) try {
    eaw::options o(argc, argv);
    if (o.help()) {
        std::cout << usage;
        return 0;
    }
    eaw::description d;
    d.workload = "decoder";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    const std::string model = o.str("model", "");
    if (model.empty()) throw std::invalid_argument("--model is required (a GGUF file: models/synthetic.py)");
    const long long context = o.integer("context", 256);
    if (context < 1 || context > 1 << 16) throw std::invalid_argument("--context: 1 to 65536 tokens in the cache");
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
    } else {
        eaw::synapse::check_session_space(d.where);
    }

    const eaw::synapse::model_file file(model);
    const syn::gguf::gguf_file& f = file.gguf();
    const auto p = static_cast<std::size_t>(context);
    auto m = syn::models::load_llama(f, p + 1, 1);
    if (!m)
        throw std::runtime_error("synapse cannot build " + model + ": " + std::string(to_string(m.error().code)) +
                                 (m.error().name.empty() ? "" : " (" + m.error().name + ")"));
    const syn::models::llama_config& c = m->config;
    const std::size_t hd = c.head_dim, kvd = c.n_head_kv * hd;
    d.parameters = {{"d_model", c.n_embd}, {"heads", c.n_head}, {"kv_heads", c.n_head_kv}, {"ffn", c.n_ff},
                    {"layers", c.n_layer},  {"vocab", c.n_vocab}, {"context", p},      {"kv_cache", "f16"}};
    if (!file.slug().empty()) d.parameters.emplace_back("model", file.slug());
    d.input_shape = {1, c.n_embd};
    if (part == "gemms") return run_gemms(d, decoder_products(f, c), seed, sched, out);
    if (reference.empty()) check_plain_llama(f, c);   // the double reference's model

    return eaw::synapse::with_session_space(d.where, [&]<typename Space>() {
    // synapse's session runs on a team of MTL5's process-wide pool, which is one thread
    // unless sized before its first use: size it to --threads (clamped to the hardware).
    mtl::parallel::configure(static_cast<unsigned>(threads));
    syn::graph::session<Space> sess(m->graph, static_cast<unsigned>(threads));

    std::mt19937_64 gen(seed);
    std::uniform_int_distribution<std::uint32_t> pick(0, static_cast<std::uint32_t>(c.n_vocab - 1));
    std::vector<std::uint32_t> tokens(p + 1);
    for (auto& t : tokens) t = pick(gen);
    for (std::size_t pos = 0; pos < p; ++pos)   // the cache's P positions
        if (!sess.run(syn::graph::step{tokens[pos], static_cast<std::uint32_t>(pos)}))
            throw std::logic_error("synapse refused a prefill step");

    // One update: token P + 1, at position P, over the cache.
    auto update = [&] {
        if (!sess.run(syn::graph::step{tokens[p], static_cast<std::uint32_t>(p)}))
            throw std::logic_error("synapse refused the step");
    };

    const auto products = decoder_products(f, c);
    d.format = eaw::synapse::variant_by_class(f, products, {"attn", "ffn", "embd"});
    // The KV cache's format (d.parameters' kv_cache): synapse's cache holds F16
    // (kernels::kv_layer), its only one.
    // The products' FMAs for one token: Q, K, V and the output projection, the three FFN
    // products, the attention's q.k and its weighted sum of V over P + 1 positions per
    // head, and the logits.
    const auto dd = static_cast<double>(c.n_embd), dq = static_cast<double>(c.n_head * hd),
               dk = static_cast<double>(kvd), df = static_cast<double>(c.n_ff);
    d.work_per_update =
        static_cast<double>(c.n_layer) * (2.0 * (dd * dq + 2.0 * dd * dk + dq * dd + 3.0 * dd * df) +
                                          4.0 * static_cast<double>(p + 1) * dq) +
        2.0 * static_cast<double>(c.n_vocab) * dd;
    d.threads = static_cast<int>(sess.threads());
    eaw::synapse::describe(d, file, sess.memory().arena_bytes, sess.state_bytes());

    std::optional<reference_model> rmodel;   // before the run, so a bad file fails at once
    if (!reference.empty()) rmodel.emplace(reference, file, c, tokens.size());

    const eaw::synapse::gpu_profile profile(d.where, eaw::synapse::gpu_matmul_work(sess, m->graph, 1));
    const auto t = eaw::run(sched, update, profile.starter());
    profile.finish(d, t);
    if constexpr (syn::graph::session<Space>::gpu) d.notes += "; " + eaw::synapse::gpu_nodes_note(sess, m->graph);

    const std::span<const float> logits = sess.tensor(m->logits).first(c.n_vocab);
    eaw::precision prec;
    std::vector<double> ref;
    if (reference.empty()) {
        ref = reference_double(f, c, tokens);
        prec = eaw::synapse::compare(logits, ref, d.format,
                                     "normwise (Frobenius) over the step's n_vocab logits, against the same model "
                                     "in double over the whole sequence, on the file's weights dequantized and "
                                     "unquantized activations; max_abs_error elementwise; "
                                     "kl_divergence of the reference's next-token distribution from the step's");
    } else {
        // The error of the weights' scheme as well as of the arithmetic.
        ref = rmodel->logits(tokens, static_cast<unsigned>(threads));
        prec = eaw::synapse::compare(logits, ref, d.format,
                                     "normwise (Frobenius) over the step's n_vocab logits, against the "
                                     "--reference model in synapse after the same tokens; max_abs_error "
                                     "elementwise; kl_divergence of the reference's next-token distribution "
                                     "from the step's",
                                     rmodel->format);
        d.notes += "; reference " + std::filesystem::path(reference).filename().string();
    }
    prec.kl_divergence = eaw::synapse::kl_divergence(logits, ref);
    eaw::emit(eaw::result(d, sched, t, prec), out);
    return 0;
    });
} catch (const std::exception& e) {
    std::cerr << "eaw-decoder: " << e.what() << '\n' << usage;
    return 2;
}
