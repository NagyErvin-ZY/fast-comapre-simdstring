#pragma once

#include "extractor.hpp"
#include "levenshtein.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fast_compare {

class FastCompare {
public:
    class Builder;
    static Builder builder();

    FastCompare(FastCompare&&) = default;
    FastCompare& operator=(FastCompare&&) = default;
    FastCompare(const FastCompare&) = delete;
    FastCompare& operator=(const FastCompare&) = delete;

    // Low-level: encode string into a specific slot
    void encode(std::string_view s, size_t idx) {
        store_->encode(s, idx);
        if (idx >= corpus_count_) corpus_count_ = idx + 1;
        if (store_strings_) {
            if (idx >= strings_.size()) strings_.resize(idx + 1);
            strings_[idx] = std::string(s);
        }
    }

    // High-level: append string, return its index
    size_t add(std::string_view s) {
        size_t idx = corpus_count_;
        store_->encode(s, idx);
        if (store_strings_) {
            if (idx >= strings_.size()) strings_.resize(idx + 1);
            strings_[idx] = std::string(s);
        }
        ++corpus_count_;
        return idx;
    }

    float compare(size_t i, size_t j) const {
        return store_->compare(i, j);
    }

    void compare_batch(size_t query_idx, float* out) const {
        store_->compare_batch(query_idx, out);
    }

    size_t capacity() const { return store_->capacity(); }
    size_t count() const { return corpus_count_; }

    // High-level search: feature filter -> Levenshtein rerank
    std::vector<SearchResult> find_nearest(std::string_view query,
                                           const SearchOpts& opts = {}) {
        if (!store_strings_) {
            throw std::logic_error(
                "find_nearest() requires storeStrings(true)");
        }

        const size_t n = corpus_count_;
        const size_t query_slot = n;

        if (query_slot >= store_->capacity()) {
            throw std::logic_error(
                "find_nearest(): no room for query slot (count >= capacity)");
        }

        // 1. Encode query at scratch slot (does NOT bump corpus_count_)
        store_->encode(query, query_slot);

        // 2. Feature distances for all items (store count is now n+1)
        std::vector<float> dists(n + 1);
        store_->compare_batch(query_slot, dists.data());

        // 3. nth_element to select top-P candidates by feature distance
        size_t P = static_cast<size_t>(
            std::ceil(opts.filter_pct * static_cast<float>(n)));
        if (P < opts.k) P = opts.k;
        if (P > n) P = n;

        std::vector<size_t> indices(n);
        std::iota(indices.begin(), indices.end(), size_t(0));

        if (P < n) {
            std::nth_element(
                indices.begin(),
                indices.begin() + static_cast<ptrdiff_t>(P),
                indices.end(),
                [&](size_t a, size_t b) { return dists[a] < dists[b]; });
            indices.resize(P);
        }

        // 4. Levenshtein on P candidates (optionally parallel)
        std::vector<SearchResult> candidates(P);

        auto compute_lev = [&](size_t start, size_t end) {
            for (size_t i = start; i < end; ++i) {
                size_t idx = indices[i];
                candidates[i] = {idx,
                                 levenshtein::distance(query, strings_[idx])};
            }
        };

        if (opts.num_threads <= 1 || P <= opts.num_threads) {
            compute_lev(0, P);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(opts.num_threads);
            size_t chunk     = P / opts.num_threads;
            size_t remainder = P % opts.num_threads;
            size_t start     = 0;

            for (size_t t = 0; t < opts.num_threads; ++t) {
                size_t end = start + chunk + (t < remainder ? 1 : 0);
                threads.emplace_back(compute_lev, start, end);
                start = end;
            }

            for (auto& th : threads) th.join();
        }

        // 5. partial_sort to extract top-k by Levenshtein distance
        size_t k = std::min(opts.k, P);
        std::partial_sort(
            candidates.begin(),
            candidates.begin() + static_cast<ptrdiff_t>(k),
            candidates.end(),
            [](const SearchResult& a, const SearchResult& b) {
                return a.lev_distance < b.lev_distance;
            });

        candidates.resize(k);
        return candidates;
    }

private:
    friend class Builder;

    FastCompare(std::unique_ptr<IExtractor> store, bool store_strings)
        : store_(std::move(store)),
          store_strings_(store_strings),
          corpus_count_(0) {
        if (store_strings_) {
            strings_.reserve(store_->capacity());
        }
    }

    std::unique_ptr<IExtractor> store_;
    bool                        store_strings_;
    size_t                      corpus_count_;
    std::vector<std::string>    strings_;
};

} // namespace fast_compare
