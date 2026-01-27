#pragma once

#include <cstddef>
#include <cstdint>

namespace fast_compare {

enum class CharSet { Fast, Full };

template <CharSet CS>
struct CharSetTraits;

// Fast: lowercase a-z only → C=26
template <>
struct CharSetTraits<CharSet::Fast> {
    static constexpr size_t SIZE = 26;

    static constexpr int map(char c) {
        if (c >= 'a' && c <= 'z') return c - 'a';
        return -1;
    }
};

// Full: printable ASCII 32-126 → C=95
template <>
struct CharSetTraits<CharSet::Full> {
    static constexpr size_t SIZE = 95;

    static constexpr int map(char c) {
        if (c >= 32 && c <= 126) return c - 32;
        return -1;
    }
};

// Compile-time log2 for power-of-2 values
static constexpr uint32_t clog2(uint32_t v) {
    uint32_t r = 0;
    while (v > 1) { v >>= 1; ++r; }
    return r;
}

enum class Extractor {
    Bigram,
    Qgram,
    PositionalBin
};

struct SearchResult {
    size_t index;
    size_t lev_distance;
};

struct SearchOpts {
    size_t k           = 10;
    float  filter_pct  = 0.05f;
    size_t num_threads = 1;
};

} // namespace fast_compare
