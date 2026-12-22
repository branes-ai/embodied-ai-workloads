#pragma once
// A minimal JSON writer: enough for one result file, with no dependency.

#include <charconv>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace eaw::json {

struct value;
using object = std::vector<std::pair<std::string, value>>;  // keeps insertion order
using array = std::vector<value>;

struct value {
    std::variant<std::nullptr_t, bool, long long, double, std::string,
                 std::shared_ptr<object>, std::shared_ptr<array>> v;

    value() : v(nullptr) {}
    value(std::nullptr_t) : v(nullptr) {}
    value(bool b) : v(b) {}
    value(int i) : v(static_cast<long long>(i)) {}
    value(long i) : v(static_cast<long long>(i)) {}
    value(long long i) : v(i) {}
    value(unsigned i) : v(static_cast<long long>(i)) {}
    value(unsigned long i) : v(static_cast<long long>(i)) {}
    value(unsigned long long i) : v(static_cast<long long>(i)) {}
    value(double d) : v(d) {}
    value(const char* s) : v(std::string(s)) {}
    value(std::string s) : v(std::move(s)) {}
    value(object o) : v(std::make_shared<object>(std::move(o))) {}
    value(array a) : v(std::make_shared<array>(std::move(a))) {}

    bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(v); }
};

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
        }
    }
    return out;
}

inline void write(std::string& out, const value& x, int indent, int depth) {
    const std::string pad(static_cast<std::size_t>(indent * (depth + 1)), ' ');
    const std::string end_pad(static_cast<std::size_t>(indent * depth), ' ');
    const char* nl = indent ? "\n" : "";
    if (std::holds_alternative<std::nullptr_t>(x.v)) {
        out += "null";
    } else if (auto b = std::get_if<bool>(&x.v)) {
        out += *b ? "true" : "false";
    } else if (auto i = std::get_if<long long>(&x.v)) {
        out += std::to_string(*i);
    } else if (auto d = std::get_if<double>(&x.v)) {
        if (!std::isfinite(*d)) {
            out += "null";  // JSON has no inf or NaN
        } else {
            char buf[32];  // the shortest text that reads back as the same double
            const auto r = std::to_chars(buf, buf + sizeof buf, *d);
            out.append(buf, r.ptr);
        }
    } else if (auto s = std::get_if<std::string>(&x.v)) {
        out += '"' + escape(*s) + '"';
    } else if (auto o = std::get_if<std::shared_ptr<object>>(&x.v)) {
        if ((*o)->empty()) { out += "{}"; return; }
        out += "{";
        out += nl;
        bool first = true;
        for (const auto& [k, val] : **o) {
            if (!first) { out += ","; out += nl; }
            first = false;
            out += pad + '"' + escape(k) + "\":" + (indent ? " " : "");
            write(out, val, indent, depth + 1);
        }
        out += nl + end_pad + "}";
    } else if (auto a = std::get_if<std::shared_ptr<array>>(&x.v)) {
        if ((*a)->empty()) { out += "[]"; return; }
        out += "[";
        out += nl;
        bool first = true;
        for (const auto& val : **a) {
            if (!first) { out += ","; out += nl; }
            first = false;
            out += pad;
            write(out, val, indent, depth + 1);
        }
        out += nl + end_pad + "]";
    }
}

inline std::string dump(const value& x, int indent = 2) {
    std::string out;
    write(out, x, indent, 0);
    out += '\n';
    return out;
}

}  // namespace eaw::json
