#pragma once

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>

namespace levenshtein {

// Standard 2-row DP Levenshtein distance
// O(m*n) time, O(min(m,n)) space
inline size_t distance(std::string_view a, std::string_view b) {
    if (a.size() > b.size()) std::swap(a, b);

    const size_t m = a.size();
    const size_t n = b.size();

    if (m == 0) return n;

    std::vector<size_t> prev(m + 1);
    std::vector<size_t> curr(m + 1);

    for (size_t i = 0; i <= m; ++i) {
        prev[i] = i;
    }

    for (size_t j = 1; j <= n; ++j) {
        curr[0] = j;
        for (size_t i = 1; i <= m; ++i) {
            size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            curr[i] = std::min({
                prev[i] + 1,       // deletion
                curr[i - 1] + 1,   // insertion
                prev[i - 1] + cost // substitution
            });
        }
        std::swap(prev, curr);
    }

    return prev[m];
}

} // namespace levenshtein
