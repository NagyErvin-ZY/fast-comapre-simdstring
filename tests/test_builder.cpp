#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include <fast_compare/fast_compare.hpp>
#include <fast_compare/levenshtein.hpp>

using namespace fast_compare;

// ── Helpers ─────────────────────────────────────────────────────────────────

static std::string random_string(std::mt19937& rng, size_t len) {
    std::string s(len, ' ');
    std::uniform_int_distribution<int> dist('a', 'z');
    for (auto& c : s) c = static_cast<char>(dist(rng));
    return s;
}

static std::string random_string_full(std::mt19937& rng, size_t len) {
    std::string s(len, ' ');
    std::uniform_int_distribution<int> dist(32, 126);
    for (auto& c : s) c = static_cast<char>(dist(rng));
    return s;
}

static bool approx_eq(float a, float b) {
    float diff = std::fabs(a - b);
    float mag  = std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
    return diff <= mag * 1e-6f;
}

// ── Parity fixture: builder vs direct template ──────────────────────────────

struct ParityData {
    std::vector<std::string> strs_fast;
    std::vector<std::string> strs_full;
    static constexpr size_t N   = 50;
    static constexpr size_t CAP = N + 1;

    ParityData() : strs_fast(N), strs_full(N) {
        std::mt19937 rng(100);
        for (size_t i = 0; i < N; ++i) {
            size_t len = 5 + (rng() % 50);
            strs_fast[i] = random_string(rng, len);
            strs_full[i] = random_string_full(rng, len);
        }
    }
};

static ParityData parity_data;

template <typename DirectStore>
void check_parity(DirectStore& direct, FastCompare& builder,
                  const std::vector<std::string>& strings) {
    size_t N = strings.size();
    for (size_t i = 0; i < N; ++i) {
        direct.encode(strings[i], i);
        builder.encode(strings[i], i);
    }
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i; j < N; ++j) {
            EXPECT_TRUE(approx_eq(direct.compare(i, j), builder.compare(i, j)))
                << "compare(" << i << "," << j << ")";
        }
    }
    std::vector<float> out_d(N), out_b(N);
    for (size_t q = 0; q < N; ++q) {
        direct.compare_batch(q, out_d.data());
        builder.compare_batch(q, out_b.data());
        for (size_t i = 0; i < N; ++i) {
            EXPECT_TRUE(approx_eq(out_d[i], out_b[i]))
                << "compare_batch q=" << q << " i=" << i;
        }
    }
}

// -- Parity: Bigram --

TEST(ParityBigram, Fast) {
    FastCompareBigram<CharSet::Fast> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::Bigram).charSet(CharSet::Fast).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_fast);
}

TEST(ParityBigram, Full) {
    FastCompareBigram<CharSet::Full> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::Bigram).charSet(CharSet::Full).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_full);
}

// -- Parity: Qgram --

TEST(ParityQgram, Fast) {
    FastCompareQgram<CharSet::Fast> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::Qgram).charSet(CharSet::Fast).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_fast);
}

TEST(ParityQgram, Full) {
    FastCompareQgram<CharSet::Full> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::Qgram).charSet(CharSet::Full).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_full);
}

// -- Parity: PositionalBin --

TEST(ParityPositionalBin, Fast4) {
    PositionalBin<CharSet::Fast, 4> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::PositionalBin).charSet(CharSet::Fast).bins(4).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_fast);
}
TEST(ParityPositionalBin, Full4) {
    PositionalBin<CharSet::Full, 4> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::PositionalBin).charSet(CharSet::Full).bins(4).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_full);
}
TEST(ParityPositionalBin, Fast8) {
    PositionalBin<CharSet::Fast, 8> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::PositionalBin).charSet(CharSet::Fast).bins(8).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_fast);
}
TEST(ParityPositionalBin, Full8) {
    PositionalBin<CharSet::Full, 8> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::PositionalBin).charSet(CharSet::Full).bins(8).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_full);
}
TEST(ParityPositionalBin, Fast16) {
    PositionalBin<CharSet::Fast, 16> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::PositionalBin).charSet(CharSet::Fast).bins(16).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_fast);
}
TEST(ParityPositionalBin, Full16) {
    PositionalBin<CharSet::Full, 16> d(parity_data.CAP);
    auto b = FastCompare::builder().extractor(Extractor::PositionalBin).charSet(CharSet::Full).bins(16).capacity(parity_data.CAP).build();
    check_parity(d, b, parity_data.strs_full);
}

// ── Fuzz helper ─────────────────────────────────────────────────────────────

static void fuzz_self_distance_zero(FastCompare& fc, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        EXPECT_FLOAT_EQ(fc.compare(i, i), 0.0f) << "self-distance at " << i;
    }
}

static void fuzz_symmetry(FastCompare& fc, size_t N, std::mt19937& rng) {
    for (size_t t = 0; t < 20; ++t) {
        size_t a = rng() % N, b = rng() % N;
        EXPECT_FLOAT_EQ(fc.compare(a, b), fc.compare(b, a))
            << "symmetry a=" << a << " b=" << b;
    }
}

static void fuzz_non_negative(FastCompare& fc, size_t N, std::mt19937& rng) {
    for (size_t t = 0; t < 20; ++t) {
        size_t a = rng() % N, b = rng() % N;
        EXPECT_GE(fc.compare(a, b), 0.0f) << "negative dist a=" << a << " b=" << b;
    }
}

static void fuzz_batch_matches_single(FastCompare& fc, size_t N, std::mt19937& rng) {
    for (size_t q = 0; q < 5; ++q) {
        size_t qi = rng() % N;
        std::vector<float> batch(N + 1);
        fc.compare_batch(qi, batch.data());
        for (size_t i = 0; i < N; ++i) {
            EXPECT_TRUE(approx_eq(batch[i], fc.compare(qi, i)))
                << "batch vs single qi=" << qi << " i=" << i;
        }
    }
}

struct FuzzFixture {
    FastCompare fc;
    std::vector<std::string> strings;
    std::mt19937 rng;
    size_t N;

    FuzzFixture(Extractor ext, CharSet cs, size_t bins = 8)
        : fc(FastCompare::builder()
                .extractor(ext).charSet(cs).capacity(101)
                .storeStrings(true)
                .bins(bins)
                .build()),
          rng(42 + static_cast<unsigned>(ext) * 7 + static_cast<unsigned>(cs) * 3),
          N(100)
    {
        strings.resize(N);
        for (size_t i = 0; i < N; ++i) {
            size_t len = rng() % 80;
            strings[i] = (cs == CharSet::Fast) ? random_string(rng, len)
                                               : random_string_full(rng, len);
            fc.add(strings[i]);
        }
    }
};

// ── Fuzz: per-extractor tests ───────────────────────────────────────────────

#define FUZZ_TESTS(Suite, ext, cs, ...)                                         \
TEST(Suite, AddReturnsCorrectCount) {                                           \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    EXPECT_EQ(f.fc.count(), f.N);                                               \
    EXPECT_EQ(f.fc.capacity(), f.N + 1);                                        \
}                                                                               \
TEST(Suite, SelfDistanceZero) {                                                 \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    fuzz_self_distance_zero(f.fc, f.N);                                         \
}                                                                               \
TEST(Suite, Symmetry) {                                                         \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    fuzz_symmetry(f.fc, f.N, f.rng);                                            \
}                                                                               \
TEST(Suite, NonNegative) {                                                      \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    fuzz_non_negative(f.fc, f.N, f.rng);                                        \
}                                                                               \
TEST(Suite, BatchMatchesSingle) {                                               \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    fuzz_batch_matches_single(f.fc, f.N, f.rng);                                \
}                                                                               \
TEST(Suite, FindNearestExactMatch) {                                            \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    size_t pick = f.rng() % f.N;                                                \
    while (f.strings[pick].empty()) pick = (pick + 1) % f.N;                    \
    auto res = f.fc.find_nearest(f.strings[pick], {1, 1.0f, 1});               \
    ASSERT_EQ(res.size(), 1u);                                                  \
    EXPECT_EQ(res[0].lev_distance, 0u);                                         \
    EXPECT_EQ(f.strings[res[0].index], f.strings[pick]);                        \
}                                                                               \
TEST(Suite, FindNearestSorted) {                                                \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    std::string q = (cs == CharSet::Fast) ? random_string(f.rng, 20)            \
                                          : random_string_full(f.rng, 20);      \
    auto res = f.fc.find_nearest(q, {10, 0.3f, 2});                            \
    ASSERT_EQ(res.size(), 10u);                                                 \
    for (size_t i = 1; i < res.size(); ++i) {                                   \
        EXPECT_GE(res[i].lev_distance, res[i-1].lev_distance) << "rank " << i; \
    }                                                                           \
}                                                                               \
TEST(Suite, FindNearestLevDistanceCorrect) {                                    \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    std::string q = (cs == CharSet::Fast) ? random_string(f.rng, 15)            \
                                          : random_string_full(f.rng, 15);      \
    auto res = f.fc.find_nearest(q, {5, 1.0f, 1});                             \
    for (auto& r : res) {                                                       \
        EXPECT_EQ(r.lev_distance, levenshtein::distance(q, f.strings[r.index]))\
            << "idx=" << r.index;                                               \
    }                                                                           \
}                                                                               \
TEST(Suite, CountStableAfterFindNearest) {                                      \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    size_t before = f.fc.count();                                               \
    f.fc.find_nearest("test", {3, 0.2f, 1});                                   \
    EXPECT_EQ(f.fc.count(), before);                                            \
}                                                                               \
TEST(Suite, RepeatedFindNearestStable) {                                        \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    for (int t = 0; t < 10; ++t) {                                              \
        std::string q = (cs == CharSet::Fast) ? random_string(f.rng, 10 + t)   \
                                              : random_string_full(f.rng, 10+t);\
        auto res = f.fc.find_nearest(q, {3, 0.2f, 1});                         \
        EXPECT_EQ(res.size(), 3u) << "trial " << t;                             \
        EXPECT_EQ(f.fc.count(), f.N) << "trial " << t;                          \
        for (auto& r : res) EXPECT_LT(r.index, f.N);                           \
    }                                                                           \
}                                                                               \
TEST(Suite, MultithreadedMatchesSingleThreaded) {                               \
    FuzzFixture f(ext, cs, ##__VA_ARGS__);                                      \
    std::string q = (cs == CharSet::Fast) ? random_string(f.rng, 25)            \
                                          : random_string_full(f.rng, 25);      \
    auto st = f.fc.find_nearest(q, {5, 1.0f, 1});                              \
    auto mt = f.fc.find_nearest(q, {5, 1.0f, 4});                              \
    ASSERT_EQ(st.size(), mt.size());                                            \
    for (size_t i = 0; i < st.size(); ++i) {                                    \
        EXPECT_EQ(st[i].index, mt[i].index) << "rank " << i;                   \
        EXPECT_EQ(st[i].lev_distance, mt[i].lev_distance) << "rank " << i;     \
    }                                                                           \
}

FUZZ_TESTS(FuzzBigramFast, Extractor::Bigram, CharSet::Fast)
FUZZ_TESTS(FuzzBigramFull, Extractor::Bigram, CharSet::Full)
FUZZ_TESTS(FuzzQgramFast,  Extractor::Qgram, CharSet::Fast)
FUZZ_TESTS(FuzzQgramFull,  Extractor::Qgram, CharSet::Full)

FUZZ_TESTS(FuzzPosBinFast4,  Extractor::PositionalBin, CharSet::Fast, 4)
FUZZ_TESTS(FuzzPosBinFull4,  Extractor::PositionalBin, CharSet::Full, 4)
FUZZ_TESTS(FuzzPosBinFast8,  Extractor::PositionalBin, CharSet::Fast, 8)
FUZZ_TESTS(FuzzPosBinFull8,  Extractor::PositionalBin, CharSet::Full, 8)
FUZZ_TESTS(FuzzPosBinFast16, Extractor::PositionalBin, CharSet::Fast, 16)
FUZZ_TESTS(FuzzPosBinFull16, Extractor::PositionalBin, CharSet::Full, 16)

// ── Edge cases ──────────────────────────────────────────────────────────────

TEST(EdgeCase, EmptyStringsEqual) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(10).storeStrings(true).build();
    fc.add("");
    fc.add("");
    fc.add("hello");
    EXPECT_FLOAT_EQ(fc.compare(0, 1), 0.0f);
}

TEST(EdgeCase, EmptyStringFindNearest) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(10).storeStrings(true).build();
    fc.add("");
    fc.add("hello");
    auto res = fc.find_nearest("", {1, 1.0f, 1});
    EXPECT_EQ(res[0].lev_distance, 0u);
}

TEST(EdgeCase, SingleCharEqual) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::PositionalBin).charSet(CharSet::Fast)
        .capacity(10).storeStrings(true).build();
    fc.add("a");
    fc.add("b");
    fc.add("a");
    EXPECT_FLOAT_EQ(fc.compare(0, 2), 0.0f);
    EXPECT_GT(fc.compare(0, 1), 0.0f);
}

TEST(EdgeCase, AllSameCharacter) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(10).build();
    fc.encode("aaaaaaaaaa", 0);
    fc.encode("aaaaaaaaaa", 1);
    fc.encode("bbbbbbbbbb", 2);
    EXPECT_FLOAT_EQ(fc.compare(0, 1), 0.0f);
    EXPECT_GT(fc.compare(0, 2), 0.0f);
}

TEST(EdgeCase, NonAlphaFastCharsetIgnored) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(10).build();
    fc.encode("hello", 0);
    fc.encode("HELLO", 1);
    fc.encode("12345", 2);
    EXPECT_FLOAT_EQ(fc.compare(1, 2), 0.0f);
}

TEST(EdgeCase, FullCharsetCaseSensitive) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Full)
        .capacity(10).build();
    fc.encode("Hello", 0);
    fc.encode("hello", 1);
    EXPECT_GT(fc.compare(0, 1), 0.0f);
}

TEST(EdgeCase, LongStrings5000Chars) {
    std::mt19937 rng(999);
    auto fc = FastCompare::builder()
        .extractor(Extractor::PositionalBin).charSet(CharSet::Fast)
        .capacity(5).storeStrings(true).build();
    std::string long1 = random_string(rng, 5000);
    std::string long2 = random_string(rng, 5000);
    fc.add(long1);
    fc.add(long2);
    fc.add(long1);
    EXPECT_FLOAT_EQ(fc.compare(0, 2), 0.0f);
    EXPECT_GT(fc.compare(0, 1), 0.0f);
}

TEST(EdgeCase, CountTracking) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(10).build();
    EXPECT_EQ(fc.count(), 0u);
    fc.add("a");
    EXPECT_EQ(fc.count(), 1u);
    fc.add("b");
    EXPECT_EQ(fc.count(), 2u);
    fc.encode("c", 5);
    EXPECT_EQ(fc.count(), 6u);
}

TEST(EdgeCase, KClampedToCorpusSize) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(5).storeStrings(true).build();
    fc.add("hello");
    fc.add("world");
    auto res = fc.find_nearest("hello", {100, 1.0f, 1});
    EXPECT_EQ(res.size(), 2u);
}

TEST(EdgeCase, FullSearchFindsExactMatch) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::PositionalBin).charSet(CharSet::Fast)
        .capacity(21).storeStrings(true).build();
    std::mt19937 rng(777);
    std::vector<std::string> corpus(20);
    for (size_t i = 0; i < 20; ++i) {
        corpus[i] = random_string(rng, 10 + i);
        fc.add(corpus[i]);
    }
    auto res = fc.find_nearest(corpus[7], {1, 1.0f, 1});
    EXPECT_EQ(res[0].lev_distance, 0u);
    EXPECT_EQ(res[0].index, 7u);
}

// ── Error handling ──────────────────────────────────────────────────────────

TEST(ErrorHandling, CapacityZeroThrows) {
    EXPECT_THROW(
        FastCompare::builder().extractor(Extractor::Bigram).charSet(CharSet::Fast).capacity(0).build(),
        std::invalid_argument
    );
}

TEST(ErrorHandling, FindNearestWithoutStoreStringsThrows) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(10).build();
    fc.add("hello");
    EXPECT_THROW(fc.find_nearest("hello"), std::logic_error);
}

TEST(ErrorHandling, FindNearestAtFullCapacityThrows) {
    auto fc = FastCompare::builder()
        .extractor(Extractor::Bigram).charSet(CharSet::Fast)
        .capacity(2).storeStrings(true).build();
    fc.add("hello");
    fc.add("world");
    EXPECT_THROW(fc.find_nearest("test"), std::logic_error);
}

TEST(ErrorHandling, InvalidPositionalBinBinsThrows) {
    EXPECT_THROW(
        FastCompare::builder().extractor(Extractor::PositionalBin)
            .charSet(CharSet::Fast).capacity(10).bins(5).build(),
        std::invalid_argument
    );
}

// ── Brute-force validation ──────────────────────────────────────────────────

TEST(BruteForce, FindNearestMatchesFullLevenshtein) {
    std::mt19937 rng(2024);
    const size_t N = 200;
    const size_t K = 10;
    const size_t NUM_QUERIES = 20;

    auto fc = FastCompare::builder()
        .extractor(Extractor::PositionalBin).charSet(CharSet::Fast)
        .capacity(N + 1).storeStrings(true).bins(8).build();

    std::vector<std::string> corpus(N);
    for (size_t i = 0; i < N; ++i) {
        corpus[i] = random_string(rng, 10 + rng() % 30);
        fc.add(corpus[i]);
    }

    for (size_t q = 0; q < NUM_QUERIES; ++q) {
        std::string query = random_string(rng, 10 + rng() % 30);

        std::vector<std::pair<size_t, size_t>> all_lev(N);
        for (size_t i = 0; i < N; ++i) {
            all_lev[i] = {levenshtein::distance(query, corpus[i]), i};
        }
        std::sort(all_lev.begin(), all_lev.end());

        auto res = fc.find_nearest(query, {K, 1.0f, 1});
        ASSERT_EQ(res.size(), K) << "query " << q;

        for (size_t i = 0; i < K; ++i) {
            EXPECT_EQ(res[i].lev_distance, all_lev[i].first)
                << "query " << q << " rank " << i;
        }

        for (size_t i = 0; i < K; ++i) {
            size_t actual = levenshtein::distance(query, corpus[res[i].index]);
            EXPECT_EQ(res[i].lev_distance, actual)
                << "query " << q << " idx " << res[i].index;
        }
    }
}
