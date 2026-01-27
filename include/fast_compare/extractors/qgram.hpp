#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "../extractor.hpp"

namespace fast_compare {

template <CharSet CS>
class FastCompareQgram : public IExtractor {
public:
    using Traits = CharSetTraits<CS>;
    static constexpr size_t C = Traits::SIZE;
    static constexpr size_t NUM_FEATURES = C * C;

    FastCompareQgram() : data_(nullptr), capacity_(0), count_(0) {}

    explicit FastCompareQgram(size_t capacity)
        : capacity_(capacity), count_(0) {
        size_t bytes = NUM_FEATURES * capacity_ * sizeof(float);
        data_ = static_cast<float*>(::aligned_alloc(64, ((bytes + 63) / 64) * 64));
        std::memset(data_, 0, ((bytes + 63) / 64) * 64);
    }

    ~FastCompareQgram() {
        if (data_) std::free(data_);
    }

    FastCompareQgram(FastCompareQgram&& o) noexcept
        : data_(o.data_), capacity_(o.capacity_), count_(o.count_) {
        o.data_ = nullptr;
        o.capacity_ = 0;
        o.count_ = 0;
    }

    FastCompareQgram& operator=(FastCompareQgram&& o) noexcept {
        if (this != &o) {
            if (data_) std::free(data_);
            data_ = o.data_;
            capacity_ = o.capacity_;
            count_ = o.count_;
            o.data_ = nullptr;
            o.capacity_ = 0;
            o.count_ = 0;
        }
        return *this;
    }

    FastCompareQgram(const FastCompareQgram&) = delete;
    FastCompareQgram& operator=(const FastCompareQgram&) = delete;

    size_t capacity() const override { return capacity_; }
    size_t count() const override { return count_; }

    void encode(std::string_view s, size_t idx) override {
        const size_t len = s.size();
        if (len <= 1) {
            for (size_t f = 0; f < NUM_FEATURES; ++f) {
                data_[f * capacity_ + idx] = 0.0f;
            }
            if (idx >= count_) count_ = idx + 1;
            return;
        }

        float counts[NUM_FEATURES] = {};
        const float inv = 1.0f / static_cast<float>(len - 1);

        for (size_t i = 0; i + 1 < len; ++i) {
            int ci0 = Traits::map(s[i]);
            int ci1 = Traits::map(s[i + 1]);
            if (ci0 >= 0 && ci1 >= 0) {
                counts[static_cast<size_t>(ci0) * C + static_cast<size_t>(ci1)] += 1.0f;
            }
        }

        for (size_t f = 0; f < NUM_FEATURES; ++f) {
            data_[f * capacity_ + idx] = counts[f] * inv;
        }

        if (idx >= count_) count_ = idx + 1;
    }

    size_t add(std::string_view s) override {
        size_t idx = count_;
        encode(s, idx);
        return idx;
    }

    float compare(size_t i, size_t j) const override {
        float dist = 0.0f;
        for (size_t f = 0; f < NUM_FEATURES; ++f) {
            float diff = data_[f * capacity_ + i] - data_[f * capacity_ + j];
            dist += diff * diff;
        }
        return dist;
    }

    void compare_batch(size_t query_idx, float* __restrict__ out) const override {
        const size_t n = count_;

        for (size_t s = 0; s < n; ++s) {
            out[s] = 0.0f;
        }

        for (size_t f = 0; f < NUM_FEATURES; ++f) {
            const float qval = data_[f * capacity_ + query_idx];
            const float* __restrict__ col = data_ + f * capacity_;

            for (size_t s = 0; s < n; ++s) {
                float diff = qval - col[s];
                out[s] += diff * diff;
            }
        }
    }

    const float* feature_column(size_t f) const {
        return data_ + f * capacity_;
    }

private:
    float* data_;
    size_t capacity_;
    size_t count_;
};

} // namespace fast_compare
