// eaw-posegraph-check: the precision's step error is taken in the reference's
// format (issue 8). A double solution of 1 against a long double reference of
// 1 + 2^-60 differs by 2^-60, which rounding the reference to double first would
// lose (it rounds to 1). Where long double is double (Apple silicon, MSVC) there is
// no wider value to lose, and the check says so.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "posegraph.hpp"

int main() {
    using eaw::posegraph_model::step_error_of;
    if (std::numeric_limits<long double>::digits <= std::numeric_limits<double>::digits) {
        std::puts("ok (long double is double here: nothing to check)");
        return 0;
    }
    const long double tiny = std::ldexp(1.0L, -60);
    const std::vector<long double> x{1.0L, 0, 0, 0, 0, 0}, r{1.0L + tiny, 0, 0, 0, 0, 0};
    const auto e = step_error_of(x, r);
    if (e.all != static_cast<double>(tiny) || e.translation != static_cast<double>(tiny) || e.big != 1.0) {
        std::printf("FAILED: all %g translation %g big %g, want %g\n", e.all, e.translation, e.big,
                    static_cast<double>(tiny));
        return 1;
    }
    std::puts("ok");
    return 0;
}
