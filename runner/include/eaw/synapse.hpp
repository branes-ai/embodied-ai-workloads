#pragma once
// What the transformer workloads share: a GGUF model file read through synapse, its
// tensors checked and decoded, and the parts of a result synapse knows (its commit, the
// memory, the model's provenance, the precision of an output against a double reference).
// Only the workloads linked to eaw_synapse include it.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <utility>
#include <limits>
#include <span>
#include <stdexcept>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <branes/synapse/gguf/mapped_file.hpp>
#include <branes/synapse/gguf/reader.hpp>
#include <branes/synapse/gguf/tensor_type.hpp>
#include <branes/synapse/gguf/tensor_view.hpp>

#include <branes/synapse/graph/session.hpp>
#include <eaw/runner.hpp>
#include <eaw/space.hpp>
#include <functional>
#include <type_traits>
#include <random>
#if defined(MTL5_HAS_DEVICE_BACKEND)
#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/mult.hpp>
#endif

#ifndef EAW_SYNAPSE_COMMIT
#define EAW_SYNAPSE_COMMIT "unknown"
#endif

namespace eaw::synapse {

namespace syn = branes::synapse;

/// A GGUF file mapped and parsed. The parsed file holds views into the mapping, so the
/// two live together, and neither moves.
class model_file {
public:
    explicit model_file(const std::string& path) : path_(path) {
        auto m = syn::gguf::mapped_file::open(path);
        if (!m) throw std::runtime_error("cannot read " + path + ": " + std::string(to_string(m.error().code)));
        map_ = std::move(*m);
        auto f = syn::gguf::parse(map_.bytes());
        if (!f)
            throw std::runtime_error(path + " is not a GGUF file synapse reads: " +
                                     std::string(to_string(f.error().code)));
        file_.emplace(std::move(*f));
    }
    model_file(const model_file&) = delete;
    model_file& operator=(const model_file&) = delete;

    const syn::gguf::gguf_file& gguf() const { return *file_; }
    const std::string& path() const { return path_; }

    /// The bytes of every tensor: the weights in their schemes.
    std::uint64_t weight_bytes() const {
        std::uint64_t n = 0;
        for (const auto& t : file_->tensors()) n += t.nbytes;
        return n;
    }

    /// "model encoder-d256.gguf: synthetic, seed 1, written by gguf-py 0.19.0"; for a
    /// released model (models/released.py), the release it was written from.
    std::string provenance() const {
        std::string s = "model " + std::filesystem::path(path_).filename().string();
        if (const auto seed = file_->get<std::uint32_t>("eaw.synthetic.seed")) {
            s += ": synthetic, seed " + std::to_string(*seed);
            if (const auto writer = file_->get<std::string_view>("eaw.synthetic.writer"))
                s += ", written by " + std::string(*writer);
        } else if (const auto rel = release()) {
            s += ": written from " + *rel;
        }
        return s;
    }

    /// "repo@revision/file (sha256 ...)" of the release a models/released.py file was
    /// written from, or nullopt.
    std::optional<std::string> release() const {
        const auto repo = file_->get<std::string_view>("eaw.released.repo");
        const auto rev = file_->get<std::string_view>("eaw.released.revision");
        const auto name = file_->get<std::string_view>("eaw.released.file");
        const auto sha = file_->get<std::string_view>("eaw.released.sha256");
        if (!repo || !rev || !name || !sha) return std::nullopt;
        return std::string(*repo) + "@" + std::string(*rev) + "/" + std::string(*name) + " (sha256 " +
               std::string(*sha) + ")";
    }

    /// Throws unless reference, a --reference file, has this file's origin: the same release
    /// (its SHA-256) or the same synthetic seed, so the two share their tokenizer and their
    /// weights before the scheme. A file with neither (not written by models/) is not checked.
    void check_same_origin(const model_file& reference) const {
        const auto differs = [&](const char* key, auto tag) {
            using T = decltype(tag);
            const auto a = file_->get<T>(key), b = reference.file_->get<T>(key);
            return (a || b) && !(a && b && *a == *b);
        };
        if (differs("eaw.released.sha256", std::string_view{}) || differs("eaw.synthetic.seed", std::uint32_t{}))
            throw std::runtime_error("--reference " + reference.path() + " is not written from the same model as " +
                                     path_ + " (models/released.py, models/synthetic.py)");
    }

    /// The release's short name (eaw.released.slug, "smolvlm-256m"), or "" for a synthetic file.
    std::string slug() const {
        const auto s = file_->get<std::string_view>("eaw.released.slug");
        return s ? std::string(*s) : std::string();
    }

private:
    std::string path_;
    syn::gguf::mapped_file map_;
    std::optional<syn::gguf::gguf_file> file_;
};

/// A positive uint32 metadata value, or an error that names the key.
inline std::size_t count(const syn::gguf::gguf_file& f, const std::string& key) {
    const auto v = f.get<std::uint32_t>(key);
    if (!v || *v == 0) throw std::runtime_error("the model has no positive uint32 " + key);
    return *v;
}

/// Tensor `name`, checked to be rows x cols (GGUF's ne[0] is the columns).
inline const syn::gguf::tensor_info& tensor(const syn::gguf::gguf_file& f, const std::string& name,
                                            std::size_t rows, std::size_t cols) {
    const syn::gguf::tensor_info* t = f.find_tensor(name);
    if (t == nullptr) throw std::runtime_error("the model has no tensor " + name);
    if (t->ne[0] != cols || t->ne[1] * t->ne[2] * t->ne[3] != rows)
        throw std::runtime_error(name + " is not " + std::to_string(rows) + " x " + std::to_string(cols));
    return *t;
}

/// Tensor `name`, rows x cols, decoded to double, row by row.
inline std::vector<double> decode(const syn::gguf::gguf_file& f, const std::string& name, std::size_t rows,
                                  std::size_t cols) {
    std::vector<double> out(rows * cols);
    std::vector<float> row(cols);
    if (!syn::gguf::visit_matrix(f, tensor(f, name, rows, cols), [&](const auto& view) {
            for (std::size_t r = 0; r < rows; ++r) {
                view.decode_row(r, row.data());
                std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(r * cols));
            }
        }))
        throw std::runtime_error(name + " is in a format synapse cannot decode");
    return out;
}

/// A tensor's scheme, as the result's variant names it: "f32", "q4_k".
inline std::string scheme_name(const syn::gguf::tensor_info& t) {
    const auto info = syn::gguf::tensor_type_traits(t.type);
    std::string s = info ? std::string(info->name) : "type" + std::to_string(static_cast<int>(t.type));
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

/// The variant of a model whose product weights are in these schemes: the one scheme, or
/// "mixed".
inline std::string variant_of(const std::vector<std::string>& schemes) {
    for (const auto& s : schemes)
        if (s != schemes.front()) return "mixed";
    return schemes.empty() ? "none" : schemes.front();
}

/// A product weight and its class ("attn", "ffn", "embd"), whose scheme a synthetic file
/// records in eaw.quant.<class>.
struct product {
    const syn::gguf::tensor_info* tensor;
    std::string cls;
};

/// The scheme llama-quantize falls a K-quant back to when a weight's rows are not whole
/// 256-value blocks (models/synthetic.py's FALLBACK), or "" for any other scheme.
inline std::string k_fallback(const std::string& scheme) {
    return scheme == "q4_k" ? "q5_0" : scheme == "q6_k" ? "q8_0" : "";
}

/// The variant of a model's product weights. A file that records the scheme asked for each
/// class (eaw.quant.<class>, as models/synthetic.py writes) gets that scheme, "q4_k", or
/// "attn q4_k, ffn f32" when the classes differ, and "(q5_0 fallback)" after a K-quant
/// some of whose weights fell back. Each weight must be in its class's scheme, or in the
/// fallback with rows that are not whole blocks: anything else throws. A file without the
/// keys (a released model) gets variant_of its weights' schemes.
inline std::string variant_by_class(const syn::gguf::gguf_file& f, const std::vector<product>& products,
                                    const std::vector<std::string>& classes) {
    std::vector<std::string> asked;
    for (const auto& c : classes)
        if (const auto s = f.get<std::string_view>("eaw.quant." + c)) asked.emplace_back(*s);
    if (asked.empty()) {
        std::vector<std::string> schemes;
        for (const auto& p : products) schemes.push_back(scheme_name(*p.tensor));
        return variant_of(schemes);
    }
    if (asked.size() != classes.size()) throw std::runtime_error("the file records the schemes of some weight classes only");
    std::vector<std::string> labels;
    for (std::size_t i = 0; i < classes.size(); ++i) {
        bool fell = false;
        for (const auto& p : products) {
            if (p.cls != classes[i]) continue;
            const std::string s = scheme_name(*p.tensor);
            if (s == asked[i]) continue;
            if (s == k_fallback(asked[i]) && p.tensor->ne[0] % 256 != 0) {
                fell = true;
                continue;
            }
            throw std::runtime_error(std::string(p.tensor->name) + " is " + s + ", and the file asks " + asked[i] +
                                     " for its " + classes[i] + " weights");
        }
        labels.push_back(asked[i] + (fell ? " (" + k_fallback(asked[i]) + " fallback)" : ""));
    }
    bool one = true, fell = false;
    for (std::size_t i = 0; i < classes.size(); ++i) {
        one = one && asked[i] == asked.front();
        fell = fell || labels[i] != asked[i];
    }
    if (one) return fell ? asked.front() + " (" + k_fallback(asked.front()) + " fallback)" : asked.front();
    std::string out;
    for (std::size_t i = 0; i < classes.size(); ++i) out += (i ? ", " : "") + classes[i] + " " + labels[i];
    return out;
}

/// Throws unless primary and reference, a --reference file, have the same tensors outside
/// the product weights (norms, biases, RoPE factors, the patch embedding, ...): each in both
/// files with the same type, shape and bytes. Those are what no scheme changes, so the two
/// files compute the same operators and differ only in the products' schemes. Each product
/// weight must be in both too, with the same shape (an untied output.weight in one file and
/// not the other is a different model). RoPE's frequency factors (rope_freqs.weight) of all
/// ones are the same as none, so one file may have them and the other not.
inline void check_same_rest(const model_file& primary, const model_file& reference,
                            const std::vector<product>& products) {
    std::set<std::string, std::less<>> weights;
    for (const auto& p : products) weights.emplace(p.tensor->name);
    const auto unit_factors = [](const model_file& x, const syn::gguf::tensor_info& t) {
        if (t.name != std::string_view{"rope_freqs.weight"} || t.type != syn::gguf::tensor_type::f32) return false;
        const auto bytes = x.gguf().tensor_data(t);
        for (std::size_t i = 0; i + sizeof(float) <= bytes.size(); i += sizeof(float)) {
            float v;
            std::memcpy(&v, bytes.data() + i, sizeof v);
            if (v != 1.0f) return false;
        }
        return true;
    };
    const auto check = [&](const model_file& x, const model_file& y) {
        for (const auto& t : x.gguf().tensors()) {
            const syn::gguf::tensor_info* u = y.gguf().find_tensor(std::string(t.name));
            if (weights.contains(t.name)) {
                if (u == nullptr || u->ne != t.ne)
                    throw std::runtime_error("--reference " + reference.path() + " and " + primary.path() +
                                             " differ in their weight " + std::string(t.name));
                continue;
            }
            if (u == nullptr && unit_factors(x, t)) continue;
            if (u == nullptr || u->type != t.type || u->ne != t.ne ||
                !std::ranges::equal(x.gguf().tensor_data(t), y.gguf().tensor_data(*u)))
                throw std::runtime_error("--reference " + reference.path() + " differs from " + primary.path() +
                                         " in " + std::string(t.name) + ", which no scheme changes");
        }
    };
    check(primary, reference);
    check(reference, primary);
}

/// What a result records about synapse: its commit, the memory (the weights in their
/// schemes and the session's arena plus its states, in MB of 10^6 bytes), the model.
inline void describe(description& d, const model_file& m, std::size_t arena_bytes, std::size_t state_bytes) {
    d.dependencies = {{"synapse", EAW_SYNAPSE_COMMIT}};
    if (const auto rel = m.release()) d.dependencies.emplace_back("model", *rel);
    d.memory = json::object{
        {"model_mb", static_cast<double>(m.weight_bytes()) / 1e6},
        {"allocated_mb", static_cast<double>(arena_bytes + state_bytes) / 1e6},
    };
    d.notes = m.provenance();
}

/// Throws unless every value is finite: a NaN would pass every comparison below (std::max
/// keeps the other operand) and read as no error at all.
template <typename T>
void check_finite(std::span<const T> v, const char* what) {
    for (std::size_t i = 0; i < v.size(); ++i)
        if (!std::isfinite(static_cast<double>(v[i])))
            throw std::runtime_error(std::string(what) + " is not finite at element " + std::to_string(i));
}

/// The error of y against ref: normwise (Frobenius) in max_rel_error, elementwise in
/// max_abs_error, and the cosine similarity of the two. Throws if either is not finite.
/// ref_format: the reference's, "f64" for a double reference.
inline precision compare(std::span<const float> y, std::span<const double> ref, const std::string& format,
                         const std::string& norm, const std::string& ref_format = "f64") {
    if (y.size() != ref.size()) throw std::logic_error("output and reference differ in size");
    check_finite(y, "the output");
    check_finite(ref, "the reference");
    precision p{format, ref_format, 0.0, 0.0, norm};
    double err2 = 0, ref2 = 0, dot = 0, y2 = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double e = static_cast<double>(y[i]) - ref[i];
        p.max_abs_error = std::max(p.max_abs_error, std::fabs(e));
        err2 += e * e;
        ref2 += ref[i] * ref[i];
        dot += static_cast<double>(y[i]) * ref[i];
        y2 += static_cast<double>(y[i]) * static_cast<double>(y[i]);
    }
    if (ref2 == 0) {
        // A relative error against zero is undefined unless the output is zero too.
        if (err2 > 0) throw std::runtime_error("the double reference is all zero and the output is not");
        p.max_rel_error = 0.0;
        p.cosine_similarity = 1.0;
        return p;
    }
    p.max_rel_error = std::sqrt(err2 / ref2);
    p.cosine_similarity = y2 > 0 ? dot / std::sqrt(y2 * ref2) : 0.0;
    return p;
}

/// KL(P_ref || P_y) of the softmax distributions of two logit vectors, in nats. Throws if
/// either, or the divergence, is not finite.
inline double kl_divergence(std::span<const float> y, std::span<const double> ref) {
    if (y.size() != ref.size() || y.empty()) throw std::logic_error("logits differ in size");
    check_finite(y, "the logits");
    check_finite(ref, "the reference's logits");
    const auto log_softmax = [](auto&& at, std::size_t n) {
        double top = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < n; ++i) top = std::max(top, at(i));
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) sum += std::exp(at(i) - top);
        std::vector<double> out(n);
        for (std::size_t i = 0; i < n; ++i) out[i] = at(i) - top - std::log(sum);
        return out;
    };
    const auto lp = log_softmax([&](std::size_t i) { return ref[i]; }, ref.size());
    const auto lq = log_softmax([&](std::size_t i) { return static_cast<double>(y[i]); }, y.size());
    double kl = 0;
    for (std::size_t i = 0; i < lp.size(); ++i) kl += std::exp(lp[i]) * (lp[i] - lq[i]);
    if (!std::isfinite(kl)) throw std::runtime_error("the KL divergence is not finite");
    return std::max(kl, 0.0);
}

// ---- where a session runs (#7) -------------------------------------------------------

/// Throws unless a transformer session can run in s: host, or a backend's shared memory,
/// where synapse runs each node MTL5 has a GPU operation for on the GPU and the rest on
/// the host (synapse #100). The transformer graphs' attention, RoPE, embedding and
/// element-wise product have no GPU operation yet, and a device-memory session needs one
/// for every node, so device and copy are not offered.
inline void check_session_space(space s) {
    if (s == space::device || s == space::copy)
        throw std::invalid_argument(std::string("--space ") + to_string(s) +
                                    ": not offered for the transformer graphs: synapse runs them on a GPU only "
                                    "in shared memory, since their attention, RoPE, embedding and element-wise "
                                    "product have no GPU operation in MTL5 yet (stillwater-sc/mtl5#1137)");
    if (s == space::shared && !has_device)
        throw std::invalid_argument("--space shared: this build has no device backend (MTL5_WITH_CUDA, "
                                    "MTL5_WITH_METAL, MTL5_WITH_VULKAN or MTL5_WITH_HIP)");
}

/// f.template operator()<Space>() for the session's memory space in s (checked first).
template <typename F>
int with_session_space(space s, F&& f) {
    check_session_space(s);
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if (s == space::shared) return f.template operator()<shr_space>();
#endif
    return f.template operator()<mtl::memory_space::host>();
}

/// The FMA work, in flops, of the matmuls a session runs on the GPU in a run of n rows:
/// a GPU's utilization counts only the work its server does, not the host nodes'.
template <typename Session>
double gpu_matmul_work(const Session& sess, const syn::graph::compute_graph& g, std::size_t n) {
    double work = 0.0;
    const auto nodes = g.nodes();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto* m = std::get_if<syn::graph::op_matmul>(&nodes[i]);
        if (m == nullptr || !sess.on_gpu(i)) continue;
        const auto& in = g.tensors()[m->in];
        const std::size_t rows = in.batched ? n / in.row_div : 1;
        work += 2.0 * static_cast<double>(syn::graph::rows(m->w)) * static_cast<double>(syn::graph::cols(m->w)) *
                static_cast<double>(rows);
    }
    return work;
}

/// How many of a session's nodes run on the GPU, for the result's notes.
template <typename Session>
std::string gpu_nodes_note(const Session& sess, const syn::graph::compute_graph& g) {
    std::size_t on = 0;
    for (std::size_t i = 0; i < g.nodes().size(); ++i) on += sess.on_gpu(i) ? 1 : 0;
    return "GPU nodes " + std::to_string(on) + " of " + std::to_string(g.nodes().size()) +
           " (the rest on the host, in shared memory)";
}

/// The GPU's own time in the timed updates, by kernel, from the Vulkan backend's
/// timestamps (MTL5's profile, #1022): the result's utilization, with the GPU as its
/// server and source gpu_timestamps, when Vulkan is the runtime the device spaces use.
/// On other runtimes, and on the host, nothing: power/run.py reads the driver's counters.
/// Either way a device run's work per update becomes the GPU's alone, which the
/// "eaw: device work" line reports.
class gpu_profile {
public:
    /// gpu_work: the work, in flops per update, of what runs on the GPU.
    gpu_profile(space s, double gpu_work) : work_(gpu_work) {
        where_ = s;
#if defined(MTL5_HAS_VULKAN)
        // A build with more than one backend profiles only when Vulkan runs the work.
        if constexpr (std::is_same_v<rt, mtl::runtime::vulkan>)
            on_ = s != space::host && mtl::runtime::vulkan_profile::supported();
#endif
    }
    /// For eaw::run's before_timed: clears the totals and starts the profile.
    std::function<void()> starter() const {
#if defined(MTL5_HAS_VULKAN)
        if (on_) return [] { mtl::runtime::vulkan_profile::start(); };
#endif
        return {};
    }
    /// Stops the profile and records its totals over the timed window in d.utilization;
    /// on a device run, sets d.work_per_update to the GPU's work.
    void finish(description& d, const timing& t) const {
        if (where_ != space::host) d.work_per_update = work_;
#if defined(MTL5_HAS_VULKAN)
        if (!on_) return;
        using P = mtl::runtime::vulkan_profile;
        const P p = P::read();
        P::stop();
        static constexpr const char* names[] = {"sgemm",       "sgemm_staged", "sgemv",     "saxpy2d",
                                                "srowperm",    "strsm",        "srowreduce", "srowsoftmax",
                                                "srownorm",    "sepilogue",    "sblockgemv", "sblockgemm"};
        static_assert(std::size(names) == static_cast<std::size_t>(P::kernels), "a name for every shader");
        json::object by_kernel;
        double busy = 0.0;
        for (int k = 0; k < P::kernels; ++k) {
            double ms = 0.0;
            for (int ph = 0; ph < P::phases; ++ph) ms += p.gpu_ms[ph][k];
            if (ms <= 0.0) continue;
            by_kernel.emplace_back(names[k], ms / 1000.0);
            busy += ms / 1000.0;
        }
        if (t.wall_s <= 0.0) return;
        d.utilization = json::object{
            {"operator", "fma"},
            {"work_per_update", work_},
            {"server", "gpu"},
            {"server_units", 1},
            {"window_s", t.wall_s},
            {"busy_s", busy},
            {"utilization", busy / t.wall_s},
            {"source", "gpu_timestamps"},
            {"busy_by_kernel", by_kernel},
        };
#else
        (void)d;
        (void)t;
#endif
    }

private:
    space where_ = space::host;
    bool on_ = false;
    double work_ = 0.0;
};

// ---- the vendor BLAS ceiling (#7) -----------------------------------------------------

#if defined(MTL5_HAS_DEVICE_BACKEND)
/// The library MTL5's backend hands an f32 gemm to.
inline std::string gemm_library() {
    const std::string_view r = rt::name;
    if (r == "cuda") return "cuBLAS";
    if (r == "hip") return "rocBLAS";
    if (r == "metal") return "MPS";
    if (r == "vulkan") return "MTL5's own Vulkan shader (no vendor BLAS)";
    return std::string(r);
}

/// A model's matmuls, each as an f32 gemm in device memory through MTL5's backend: cuBLAS
/// on CUDA, rocBLAS on HIP, MPS on Metal, and MTL5's own shader on Vulkan. Each W (out x
/// in) times n columns of activations, laid out as synapse's GPU matmul lays them out (W
/// row-major, the activations and the output column-major). The block's time with
/// nothing but its products, in the vendor's library: a lower bound for the block, the
/// machine's ceiling, not a competitor. The weights and activations are random: a gemm's
/// time does not depend on the values.
class gemm_ceiling {
public:
    using row = mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::row_major, mtl::detail::c_index,
                                                              mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                                              std::size_t, dev_space>>;
    using col = mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::col_major, mtl::detail::c_index,
                                                              mtl::mat::non_fixed::dimensions, mtl::tag::on_heap,
                                                              std::size_t, dev_space>>;
    static_assert(mtl::interface::device::gemm_dispatches_v<void, row, col, col>,
                  "the ceiling's gemms must run on the device");

    /// shapes: each matmul's (out, in); n: the activations' columns (tokens).
    gemm_ceiling(const std::vector<std::pair<std::size_t, std::size_t>>& shapes, std::size_t n, std::uint64_t seed)
        : n_(n) {
        if (shapes.empty()) throw std::logic_error("gemm_ceiling: no products");
        std::mt19937_64 gen(seed);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (const auto& [out, in] : shapes) {
            mtl::mat::dense2D<float> w(out, in);
            mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::col_major>> x(in, n);
            const float scale = 1.0f / std::sqrt(static_cast<float>(in));
            for (std::size_t i = 0; i < out; ++i)
                for (std::size_t j = 0; j < in; ++j) w(i, j) = normal(gen) * scale;
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t i = 0; i < in; ++i) x(i, j) = normal(gen);
            op o{row(out, in), col(in, n), col(out, n)};
            mtl::copy(w, o.w);
            mtl::copy(x, o.x);
            ops_.push_back(std::move(o));
            work_ += 2.0 * static_cast<double>(out) * static_cast<double>(in) * static_cast<double>(n);
            last_w_ = std::move(w);
            last_x_ = std::move(x);
        }
    }

    void update() {
        for (op& o : ops_) mtl::mult(o.w, o.x, o.y);
    }

    /// The flops of one update.
    double work() const noexcept { return work_; }

    /// The last product's error against the same product in double on the host.
    precision check() const {
        const op& o = ops_.back();
        mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::col_major>> y(o.y.num_rows(), o.y.num_cols());
        mtl::copy(o.y, y);
        const std::size_t out = last_w_.num_rows(), in = last_w_.num_cols();
        std::vector<float> got(out * n_);
        std::vector<double> ref(out * n_);
        for (std::size_t j = 0; j < n_; ++j)
            for (std::size_t i = 0; i < out; ++i) {
                double acc = 0.0;
                for (std::size_t k = 0; k < in; ++k)
                    acc += static_cast<double>(last_w_(i, k)) * static_cast<double>(last_x_(k, j));
                ref[j * out + i] = acc;
                got[j * out + i] = y(i, j);
            }
        return compare(got, ref, "f32",
                       "normwise (Frobenius) over the last product's out x n output, against the same "
                       "product in double on the host; max_abs_error elementwise");
    }

private:
    struct op {
        row w;
        col x;
        col y;
    };
    std::vector<op> ops_;
    mtl::mat::dense2D<float> last_w_;
    mtl::mat::dense2D<float, mtl::mat::parameters<mtl::tag::col_major>> last_x_;
    std::size_t n_;
    double work_ = 0.0;
};
#endif

}  // namespace eaw::synapse
