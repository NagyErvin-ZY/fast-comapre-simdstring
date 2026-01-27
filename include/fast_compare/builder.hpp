#pragma once

#include "search.hpp"
#include "extractors/bigram.hpp"
#include "extractors/qgram.hpp"
#include "extractors/positional_bin.hpp"

#include <memory>
#include <stdexcept>

namespace fast_compare {

class FastCompare::Builder {
public:
    Builder& extractor(Extractor e)   { extractor_ = e;        return *this; }
    Builder& charSet(CharSet cs)      { charset_ = cs;         return *this; }
    Builder& capacity(size_t cap)     { capacity_ = cap;       return *this; }
    Builder& storeStrings(bool v)     { store_strings_ = v;    return *this; }
    Builder& bins(size_t v)           { bins_ = v;             return *this; }

    FastCompare build() const {
        if (capacity_ == 0) {
            throw std::invalid_argument("capacity must be > 0");
        }

        std::unique_ptr<IExtractor> store;

        if (charset_ == CharSet::Fast) {
            store = build_store<CharSet::Fast>();
        } else {
            store = build_store<CharSet::Full>();
        }

        return FastCompare(std::move(store), store_strings_);
    }

private:
    template <CharSet CS>
    std::unique_ptr<IExtractor> build_store() const {
        switch (extractor_) {
        case Extractor::Bigram:
            return std::make_unique<FastCompareBigram<CS>>(capacity_);
        case Extractor::Qgram:
            return std::make_unique<FastCompareQgram<CS>>(capacity_);
        case Extractor::PositionalBin:
            return build_positional_bin<CS>();
        }
        throw std::invalid_argument("unknown extractor");
    }

    template <CharSet CS>
    std::unique_ptr<IExtractor> build_positional_bin() const {
        switch (bins_) {
        case 4:
            return std::make_unique<PositionalBin<CS, 4>>(capacity_);
        case 8:
            return std::make_unique<PositionalBin<CS, 8>>(capacity_);
        case 16:
            return std::make_unique<PositionalBin<CS, 16>>(capacity_);
        default:
            throw std::invalid_argument(
                "PositionalBin bins must be 4, 8, or 16");
        }
    }

    Extractor extractor_    = Extractor::PositionalBin;
    CharSet   charset_      = CharSet::Fast;
    size_t    capacity_     = 0;
    bool      store_strings_= false;
    size_t    bins_         = 8;
};

// ── Inline definitions ──────────────────────────────────────────────────────

inline FastCompare::Builder FastCompare::builder() {
    return Builder{};
}

} // namespace fast_compare
