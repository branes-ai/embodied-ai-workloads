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

#include <eaw/runner.hpp>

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

}  // namespace eaw::synapse
