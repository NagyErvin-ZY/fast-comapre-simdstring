// Benchmark harness for fast_compare.
//
//   bench quality <corpus.txt> <queries.txt> <K> <out.csv>
//       For every query and every extractor: where do the true nearest neighbours sit in the
//       fingerprint ranking? One run gives recall at every filter percentage.
//
//   bench timing <corpus.txt> <queries.txt> <K> <num_queries> <out.csv>
//       Single-threaded end-to-end time per query for:
//         naive_brute   the library's own DP Levenshtein on every string (the article's baseline)
//         strong_exact  bit-parallel Levenshtein (rapidfuzz) with a running top-K cutoff; exact
//         lib           FastCompare::find_nearest as shipped (fingerprint filter + DP refine)
//         filter_strong fingerprint filter + bit-parallel refine
//
// Ground truth is the exact byte-level Levenshtein distance to every corpus string.

#include <fast_compare/fast_compare.hpp>
#include <fast_compare/builder.hpp>
#include <rapidfuzz/distance/Levenshtein.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <queue>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
namespace fc = fast_compare;

static std::vector<std::string> read_lines(const char* path) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    std::vector<std::string> out;
    std::string line;
    while (std::getline(in, line)) if (!line.empty()) out.push_back(line);
    return out;
}

static double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

struct Ext {
    const char* name;
    std::unique_ptr<fc::IExtractor> store;
};

static std::vector<Ext> make_stores(size_t capacity) {
    using CS = fc::CharSet;
    std::vector<Ext> v;
    v.push_back({"stats182", std::make_unique<fc::FastCompareBigram<CS::Fast>>(capacity)});
    v.push_back({"posbin208", std::make_unique<fc::PositionalBin<CS::Fast, 8>>(capacity)});
    v.push_back({"qgram676", std::make_unique<fc::FastCompareQgram<CS::Fast>>(capacity)});
    return v;
}

// Exact distances from one query to the whole corpus, bit-parallel.
static void exact_row(const std::string& q, const std::vector<std::string>& corpus, uint16_t* out) {
    rapidfuzz::CachedLevenshtein<char> scorer(q.begin(), q.end());
    for (size_t i = 0; i < corpus.size(); ++i)
        out[i] = static_cast<uint16_t>(scorer.distance(corpus[i].begin(), corpus[i].end()));
}

// Exact top-K with a running cutoff. Returns the K-th smallest distance.
static size_t strong_topk(const std::string& q, const std::vector<std::string>& corpus,
                          const size_t* subset, size_t n, size_t k,
                          std::vector<std::pair<size_t, size_t>>* result = nullptr) {
    rapidfuzz::CachedLevenshtein<char> scorer(q.begin(), q.end());
    std::priority_queue<std::pair<size_t, size_t>> heap;  // (distance, index), worst on top
    size_t cutoff = std::numeric_limits<size_t>::max() - 1;
    for (size_t j = 0; j < n; ++j) {
        size_t i = subset ? subset[j] : j;
        size_t d = scorer.distance(corpus[i].begin(), corpus[i].end(), cutoff);
        if (d > cutoff) continue;
        if (heap.size() < k) {
            heap.emplace(d, i);
            if (heap.size() == k) cutoff = heap.top().first;
        } else if (d < heap.top().first) {
            heap.pop();
            heap.emplace(d, i);
            cutoff = heap.top().first;
        }
    }
    size_t kth = heap.empty() ? 0 : heap.top().first;
    if (result) {
        result->clear();
        while (!heap.empty()) { result->push_back(heap.top()); heap.pop(); }
    }
    return kth;
}

static int run_quality(int argc, char** argv) {
    if (argc < 6) return 2;
    auto corpus = read_lines(argv[2]);
    auto queries = read_lines(argv[3]);
    const size_t K = std::strtoul(argv[4], nullptr, 10);
    const size_t N = corpus.size(), Q = queries.size();

    // Sanity: the bit-parallel distance must equal the library's DP distance.
    for (size_t q = 0; q < std::min<size_t>(Q, 3); ++q)
        for (size_t i = 0; i < std::min<size_t>(N, 500); ++i) {
            rapidfuzz::CachedLevenshtein<char> s(queries[q].begin(), queries[q].end());
            if (s.distance(corpus[i].begin(), corpus[i].end()) != levenshtein::distance(queries[q], corpus[i])) {
                std::fprintf(stderr, "distance mismatch\n");
                return 1;
            }
        }

    std::vector<uint16_t> lev(Q * N);
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        unsigned T = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned t = 0; t < T; ++t)
            pool.emplace_back([&] {
                for (size_t q; (q = next.fetch_add(1)) < Q;) exact_row(queries[q], corpus, &lev[q * N]);
            });
        for (auto& th : pool) th.join();
    }

    auto stores = make_stores(N + 1);
    for (auto& e : stores)
        for (size_t i = 0; i < N; ++i) e.store->encode(corpus[i], i);

    std::ofstream csv(argv[5]);
    csv << "query,extractor,k,n,d1,dk,tie_size,strict_ranks,strict_dists,tie_ranks\n";

    std::vector<size_t> order(N), rank(N), by_lev(N);
    std::vector<float> dist(N + 1);
    for (size_t q = 0; q < Q; ++q) {
        const uint16_t* row = &lev[q * N];
        std::iota(by_lev.begin(), by_lev.end(), size_t(0));
        std::partial_sort(by_lev.begin(), by_lev.begin() + K, by_lev.end(), [&](size_t a, size_t b) {
            return row[a] != row[b] ? row[a] < row[b] : a < b;
        });
        const size_t dk = row[by_lev[K - 1]], d1 = row[by_lev[0]];
        std::vector<size_t> tie;
        for (size_t i = 0; i < N; ++i) if (row[i] <= dk) tie.push_back(i);

        for (auto& e : stores) {
            e.store->encode(queries[q], N);
            e.store->compare_batch(N, dist.data());
            std::iota(order.begin(), order.end(), size_t(0));
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
            });
            for (size_t r = 0; r < N; ++r) rank[order[r]] = r;

            std::vector<size_t> tie_ranks;
            tie_ranks.reserve(tie.size());
            for (size_t i : tie) tie_ranks.push_back(rank[i]);
            std::partial_sort(tie_ranks.begin(), tie_ranks.begin() + K, tie_ranks.end());

            csv << q << ',' << e.name << ',' << K << ',' << N << ',' << d1 << ',' << dk << ',' << tie.size() << ',';
            for (size_t j = 0; j < K; ++j) csv << (j ? " " : "") << rank[by_lev[j]];
            csv << ',';
            for (size_t j = 0; j < K; ++j) csv << (j ? " " : "") << row[by_lev[j]];
            csv << ',';
            for (size_t j = 0; j < K; ++j) csv << (j ? " " : "") << tie_ranks[j];
            csv << '\n';
        }
    }
    std::fprintf(stderr, "quality: N=%zu Q=%zu K=%zu -> %s\n", N, Q, K, argv[5]);
    return 0;
}

static int run_timing(int argc, char** argv) {
    if (argc < 7) return 2;
    auto corpus = read_lines(argv[2]);
    auto queries = read_lines(argv[3]);
    const size_t K = std::strtoul(argv[4], nullptr, 10);
    const size_t Q = std::min<size_t>(queries.size(), std::strtoul(argv[5], nullptr, 10));
    const size_t N = corpus.size();
    const std::vector<float> PCTS = {0.01f, 0.02f, 0.05f, 0.10f, 0.20f};

    // The shipped library, one instance per extractor.
    struct Lib { const char* name; fc::FastCompare index; };
    std::vector<Lib> libs;
    auto add_lib = [&](const char* name, fc::Extractor ex) {
        auto idx = fc::FastCompare::builder().extractor(ex).charSet(fc::CharSet::Fast)
                       .capacity(N + 1).storeStrings(true).bins(8).build();
        for (auto& s : corpus) idx.add(s);
        libs.push_back({name, std::move(idx)});
    };
    add_lib("stats182", fc::Extractor::Bigram);
    add_lib("posbin208", fc::Extractor::PositionalBin);
    add_lib("qgram676", fc::Extractor::Qgram);

    auto stores = make_stores(N + 1);
    for (auto& e : stores)
        for (size_t i = 0; i < N; ++i) e.store->encode(corpus[i], i);

    std::ofstream csv(argv[6]);
    csv << "query,method,extractor,pct,k,n,us,recall_tie\n";

    std::vector<float> dist(N + 1);
    std::vector<size_t> idx(N), naive(N);
    std::vector<std::pair<size_t, size_t>> top;

    for (size_t pass = 0; pass < 2; ++pass) {          // pass 0 = warm-up on the first query
        for (size_t q = 0; q < (pass == 0 ? 1 : Q); ++q) {
            const std::string& query = queries[q];

            auto t0 = Clock::now();
            for (size_t i = 0; i < N; ++i) naive[i] = levenshtein::distance(query, corpus[i]);
            std::iota(idx.begin(), idx.end(), size_t(0));
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                              [&](size_t a, size_t b) { return naive[a] < naive[b]; });
            double naive_us = us_since(t0);
            const size_t dk = naive[idx[K - 1]];

            t0 = Clock::now();
            size_t dk_strong = strong_topk(query, corpus, nullptr, N, K, &top);
            double strong_us = us_since(t0);
            if (dk_strong != dk) { std::fprintf(stderr, "exact baselines disagree\n"); return 1; }

            if (pass == 1) {
                csv << q << ",naive_brute,,," << K << ',' << N << ',' << naive_us << ",1\n";
                csv << q << ",strong_exact,,," << K << ',' << N << ',' << strong_us << ",1\n";
            }

            for (size_t e = 0; e < libs.size(); ++e) {
                for (float pct : PCTS) {
                    fc::SearchOpts opts;
                    opts.k = K; opts.filter_pct = pct; opts.num_threads = 1;

                    t0 = Clock::now();
                    auto res = libs[e].index.find_nearest(query, opts);
                    double lib_us = us_since(t0);
                    size_t hits = 0;
                    for (auto& r : res) hits += r.lev_distance <= dk;

                    // Same filter, bit-parallel refine.
                    t0 = Clock::now();
                    auto& st = *stores[e].store;
                    st.encode(query, N);
                    st.compare_batch(N, dist.data());
                    size_t P = static_cast<size_t>(std::ceil(pct * static_cast<float>(N)));
                    P = std::min(std::max(P, K), N);
                    std::iota(idx.begin(), idx.end(), size_t(0));
                    if (P < N)
                        std::nth_element(idx.begin(), idx.begin() + P, idx.end(),
                                         [&](size_t a, size_t b) { return dist[a] < dist[b]; });
                    strong_topk(query, corpus, idx.data(), P, K, &top);
                    double fs_us = us_since(t0);
                    size_t hits2 = 0;
                    for (auto& r : top) hits2 += r.first <= dk;

                    if (pass == 1) {
                        csv << q << ",lib," << libs[e].name << ',' << pct << ',' << K << ',' << N << ','
                            << lib_us << ',' << static_cast<double>(hits) / K << '\n';
                        csv << q << ",filter_strong," << libs[e].name << ',' << pct << ',' << K << ',' << N << ','
                            << fs_us << ',' << static_cast<double>(hits2) / K << '\n';
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "timing: N=%zu Q=%zu K=%zu -> %s\n", N, Q, K, argv[6]);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "quality") return run_quality(argc, argv);
    if (argc >= 2 && std::string(argv[1]) == "timing") return run_timing(argc, argv);
    std::fprintf(stderr, "usage: bench quality|timing ... (see the header of bench.cpp)\n");
    return 2;
}
