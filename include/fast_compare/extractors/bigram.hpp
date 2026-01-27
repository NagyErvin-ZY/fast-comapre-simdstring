#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "../extractor.hpp"

namespace fast_compare {

template <CharSet CS>
class FastCompareBigram : public IExtractor {
public:
    using Traits = CharSetTraits<CS>;
    static constexpr size_t C = Traits::SIZE;
    static constexpr size_t NUM_BINS = 4;
    static constexpr size_t NUM_FEATURES = (3 + NUM_BINS) * C;

    FastCompareBigram() : data_(nullptr), capacity_(0), count_(0) {}

    explicit FastCompareBigram(size_t capacity)
        : capacity_(capacity), count_(0) {
        size_t bytes = NUM_FEATURES * capacity_ * sizeof(float);
        data_ = static_cast<float*>(::aligned_alloc(64, ((bytes + 63) / 64) * 64));
        std::memset(data_, 0, ((bytes + 63) / 64) * 64);
    }

    ~FastCompareBigram() {
        if (data_) std::free(data_);
    }

    FastCompareBigram(FastCompareBigram&& o) noexcept
        : data_(o.data_), capacity_(o.capacity_), count_(o.count_) {
        o.data_ = nullptr;
        o.capacity_ = 0;
        o.count_ = 0;
    }

    FastCompareBigram& operator=(FastCompareBigram&& o) noexcept {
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

    FastCompareBigram(const FastCompareBigram&) = delete;
    FastCompareBigram& operator=(const FastCompareBigram&) = delete;

    size_t capacity() const override { return capacity_; }
    size_t count() const override { return count_; }

    void encode(std::string_view s, size_t idx) override {
        float counts[C] = {};
        float pos_sum[C] = {};
        float pos_sq_sum[C] = {};
        float bin_counts[NUM_BINS][C] = {};

        const size_t len = s.size();
        if (len == 0) {
            for (size_t f = 0; f < NUM_FEATURES; ++f) {
                data_[f * capacity_ + idx] = 0.0f;
            }
            if (idx >= count_) count_ = idx + 1;
            return;
        }

        const float inv_len = 1.0f / static_cast<float>(len);
        const float bin_scale = static_cast<float>(NUM_BINS) / static_cast<float>(len);

        for (size_t i = 0; i < len; ++i) {
            int ci = Traits::map(s[i]);
            if (ci >= 0) {
                float fi = static_cast<float>(i);
                counts[ci] += 1.0f;
                pos_sum[ci] += fi;
                pos_sq_sum[ci] += fi * fi;

                size_t bin = static_cast<size_t>(fi * bin_scale);
                if (bin >= NUM_BINS) bin = NUM_BINS - 1;
                bin_counts[bin][ci] += 1.0f;
            }
        }

        for (size_t c = 0; c < C; ++c) {
            data_[c * capacity_ + idx] = counts[c] * inv_len;
        }

        for (size_t c = 0; c < C; ++c) {
            if (counts[c] > 0.0f) {
                data_[(C + c) * capacity_ + idx] = (pos_sum[c] / counts[c]) * inv_len;
            } else {
                data_[(C + c) * capacity_ + idx] = 0.0f;
            }
        }

        for (size_t c = 0; c < C; ++c) {
            if (counts[c] > 1.0f) {
                float mean = pos_sum[c] / counts[c];
                float var = (pos_sq_sum[c] / counts[c]) - (mean * mean);
                data_[(2 * C + c) * capacity_ + idx] =
                    (var > 0.0f ? __builtin_sqrtf(var) : 0.0f) * inv_len;
            } else {
                data_[(2 * C + c) * capacity_ + idx] = 0.0f;
            }
        }

        for (size_t b = 0; b < NUM_BINS; ++b) {
            size_t base = (3 + b) * C;
            for (size_t c = 0; c < C; ++c) {
                data_[(base + c) * capacity_ + idx] = bin_counts[b][c] * inv_len;
            }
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
