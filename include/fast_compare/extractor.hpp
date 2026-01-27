#pragma once

#include "types.hpp"

#include <cstddef>
#include <string_view>

namespace fast_compare {

class IExtractor {
public:
    virtual ~IExtractor() = default;
    virtual void   encode(std::string_view s, size_t idx) = 0;
    virtual size_t add(std::string_view s) = 0;
    virtual float  compare(size_t i, size_t j) const = 0;
    virtual void   compare_batch(size_t query_idx, float* out) const = 0;
    virtual size_t capacity() const = 0;
    virtual size_t count() const = 0;
};

} // namespace fast_compare
