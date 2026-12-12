#pragma once
// Command-line options: `--key value` pairs, and the command line itself,
// which every result records.

#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

namespace eaw {

class options {
public:
    options(int argc, char** argv) {
        for (int i = 0; i < argc; ++i) {
            if (i) command_ += ' ';
            command_ += argv[i];
        }
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "-h" || a == "--help") { values_["help"] = "1"; continue; }
            if (a.rfind("--", 0) != 0 || a.size() < 3)
                throw std::invalid_argument("expected --key value, got '" + a + "'");
            std::string key = a.substr(2), val;
            if (auto eq = key.find('='); eq != std::string::npos) {
                val = key.substr(eq + 1);
                key = key.substr(0, eq);
            } else {
                if (i + 1 >= argc) throw std::invalid_argument("--" + key + " needs a value");
                val = argv[++i];
            }
            values_[key] = val;
        }
    }

    bool help() const { return values_.count("help") != 0; }
    bool has(const std::string& k) const { return values_.count(k) != 0; }
    const std::string& command() const { return command_; }

    std::string str(const std::string& k, const std::string& def) {
        used_[k] = true;
        auto it = values_.find(k);
        return it == values_.end() ? def : it->second;
    }
    long long integer(const std::string& k, long long def) {
        auto s = str(k, "");
        if (s.empty()) return def;
        std::size_t pos = 0;
        long long v = std::stoll(s, &pos);
        if (pos != s.size()) throw std::invalid_argument("--" + k + ": not an integer: " + s);
        return v;
    }
    double real(const std::string& k, double def) {
        auto s = str(k, "");
        if (s.empty()) return def;
        std::size_t pos = 0;
        double v = std::stod(s, &pos);
        if (pos != s.size()) throw std::invalid_argument("--" + k + ": not a number: " + s);
        return v;
    }

    /// Throws on an option nothing asked for, so a misspelt option cannot be ignored.
    void check_all_used() const {
        for (const auto& [k, v] : values_)
            if (k != "help" && !used_.count(k)) throw std::invalid_argument("unknown option --" + k);
    }

private:
    std::string command_;
    std::map<std::string, std::string> values_;
    std::map<std::string, bool> used_;
};

}  // namespace eaw
