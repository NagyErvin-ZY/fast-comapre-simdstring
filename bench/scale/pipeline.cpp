// Two-stage search at scale.
//
//   Stage 1 (cheap, imprecise): the library's positional-bin fingerprint (208 floats) of the
//            query against C cluster centroids. Pick the nearest `nprobe` clusters.
//   Stage 2 (exact):            Levenshtein distance against the strings in those clusters only.
//
// The clusters come from k-means on fingerprints. The generator's family labels are never read.
// Only the centroids and the member lists are kept in memory; the per-string fingerprints are not.
//
//   pipeline <corpus.txt> <queries.txt> <C> <out_prefix> <Q_truth> <Q_brute_bitparallel> <Q_brute_dp>
//            [fresh|reuse] [idle_seconds] [tag]
//
//   reuse         load <out_prefix>_index.bin and <out_prefix>_truth.bin from an earlier run
//   idle_seconds  wait before the timed part (the build and the ground truth use all cores)
//   tag           suffix for the output files of a timing-only repeat
//
// Outputs <out_prefix><tag>_queries.csv, <out_prefix><tag>_pairs.csv, <out_prefix><tag>_meta.json.
// All timings are single-threaded. macOS only: k-means uses Accelerate (cblas_sgemm).

#include <fast_compare/fast_compare.hpp>
#include <rapidfuzz/distance/Levenshtein.hpp>

#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fc = fast_compare;
using Clock = std::chrono::steady_clock;
using FP = fc::PositionalBin<fc::CharSet::Fast, 8>;
static constexpr size_t D = FP::NUM_FEATURES;
static constexpr size_t K = 10;

static double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
static double us(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }

struct Corpus {
    const char* base = nullptr;
    size_t bytes = 0;
    std::vector<uint64_t> off;  // n + 1 line starts
    size_t n = 0;
    std::string_view get(size_t i) const { return {base + off[i], static_cast<size_t>(off[i + 1] - off[i] - 1)}; }
};

static Corpus map_corpus(const char* path) {
    Corpus c;
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) { std::perror(path); std::exit(1); }
    struct stat st;
    ::fstat(fd, &st);
    c.bytes = static_cast<size_t>(st.st_size);
    c.base = static_cast<const char*>(::mmap(nullptr, c.bytes, PROT_READ, MAP_PRIVATE, fd, 0));
    ::close(fd);
    c.off.push_back(0);
    const char* p = c.base;
    const char* end = c.base + c.bytes;
    while (p < end) {
        const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
        if (!nl) break;
        c.off.push_back(static_cast<uint64_t>(nl - c.base) + 1);
        p = nl + 1;
    }
    c.n = c.off.size() - 1;
    return c;
}

static std::vector<std::string> read_lines(const char* path) {
    std::ifstream in(path);
    std::vector<std::string> out;
    std::string line;
    while (std::getline(in, line)) if (!line.empty()) out.push_back(line);
    return out;
}

template <class F>
static void parallel_for(size_t total, F fn) {
    unsigned T = std::max(1u, std::thread::hardware_concurrency());
    if (total < 64) T = 1;
    std::vector<std::thread> pool;
    size_t chunk = (total + T - 1) / T;
    for (unsigned t = 0; t < T; ++t) {
        size_t b = std::min(total, t * chunk), e = std::min(total, b + chunk);
        if (b < e) pool.emplace_back([=] { fn(b, e, t); });
    }
    for (auto& th : pool) th.join();
}

// Fingerprints of corpus strings ids[0..count) into a row-major count x D matrix.
static void encode_rows(const Corpus& corpus, const uint32_t* ids, size_t first, size_t count, float* out) {
    parallel_for(count, [&](size_t b, size_t e, unsigned) {
        FP store(e - b);
        for (size_t j = b; j < e; ++j) store.encode(corpus.get(ids ? ids[j] : first + j), j - b);
        for (size_t f = 0; f < D; ++f) {
            const float* col = store.feature_column(f);
            for (size_t j = b; j < e; ++j) out[j * D + f] = col[j - b];
        }
    });
}

// Nearest centroid for each row of X (rows x D). cent is C x D row-major.
static void nearest_centroid(const float* X, size_t rows, const float* cent, const float* cnorm, size_t C,
                             std::vector<float>& scores, uint32_t* out) {
    scores.resize(rows * C);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(rows), static_cast<int>(C),
                static_cast<int>(D), -2.0f, X, static_cast<int>(D), cent, static_cast<int>(D), 0.0f,
                scores.data(), static_cast<int>(C));
    parallel_for(rows, [&](size_t b, size_t e, unsigned) {
        for (size_t r = b; r < e; ++r) {
            const float* s = &scores[r * C];
            float best = s[0] + cnorm[0];
            uint32_t bi = 0;
            for (size_t c = 1; c < C; ++c) {
                float v = s[c] + cnorm[c];
                if (v < best) { best = v; bi = static_cast<uint32_t>(c); }
            }
            out[r] = bi;
        }
    });
}

static void norms(const float* cent, size_t C, std::vector<float>& cnorm) {
    cnorm.resize(C);
    for (size_t c = 0; c < C; ++c) {
        float s = 0;
        for (size_t f = 0; f < D; ++f) s += cent[c * D + f] * cent[c * D + f];
        cnorm[c] = s;
    }
}

// Plain two-row DP, the same recurrence as the library's levenshtein::distance. The rows live in
// one caller-owned buffer: with the library's per-call allocation the time per comparison depended
// on where the allocator put the two rows (4x slower for some query lengths in this process).
static size_t dp_distance(std::string_view a, std::string_view b, std::vector<size_t>& rows) {
    if (a.size() > b.size()) std::swap(a, b);
    const size_t m = a.size(), n = b.size();
    if (m == 0) return n;
    if (rows.size() < 2 * (m + 1)) rows.resize(2 * (m + 1));
    size_t* prev = rows.data();
    size_t* curr = rows.data() + m + 1;
    for (size_t i = 0; i <= m; ++i) prev[i] = i;
    for (size_t j = 1; j <= n; ++j) {
        curr[0] = j;
        for (size_t i = 1; i <= m; ++i) {
            size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            curr[i] = std::min({prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost});
        }
        std::swap(prev, curr);
    }
    return prev[m];
}

struct TopK {
    std::priority_queue<std::pair<size_t, uint32_t>> heap;  // worst on top
    size_t cutoff = std::numeric_limits<size_t>::max() - 1;
    void offer(size_t d, uint32_t id) {
        if (heap.size() < K) {
            heap.emplace(d, id);
            if (heap.size() == K) cutoff = heap.top().first;
        } else if (d < heap.top().first) {
            heap.pop();
            heap.emplace(d, id);
            cutoff = heap.top().first;
        }
    }
    std::vector<size_t> sorted() {
        std::vector<size_t> v;
        while (!heap.empty()) { v.push_back(heap.top().first); heap.pop(); }
        std::reverse(v.begin(), v.end());
        return v;
    }
};

int main(int argc, char** argv) {
    if (argc < 8) { std::fprintf(stderr, "usage: see header\n"); return 2; }
    Corpus corpus = map_corpus(argv[1]);
    auto queries = read_lines(argv[2]);
    const size_t C = std::strtoul(argv[3], nullptr, 10);
    const std::string prefix = argv[4];
    const size_t Qt = std::min<size_t>(queries.size(), std::strtoul(argv[5], nullptr, 10));
    const size_t Qs = std::min<size_t>(Qt, std::strtoul(argv[6], nullptr, 10));
    const size_t Qn = std::min<size_t>(Qt, std::strtoul(argv[7], nullptr, 10));
    const size_t N = corpus.n;
    const bool reuse = argc > 8 && std::string(argv[8]) == "reuse";  // load a saved index and ground truth
    const int cooldown = argc > 9 ? std::atoi(argv[9]) : 0;          // idle seconds before the timed part
    const std::string tag = argc > 10 ? argv[10] : "";              // suffix for the output files of a repeat run
    std::fprintf(stderr, "N=%zu bytes=%zu C=%zu D=%zu\n", N, corpus.bytes, C, D);

    // Sanity: bit-parallel distance equals the library's DP distance.
    for (size_t q = 0; q < 3; ++q) {
        rapidfuzz::CachedLevenshtein<char> s(queries[q].begin(), queries[q].end());
        for (size_t i = 0; i < 300; ++i) {
            auto v = corpus.get(i * (N / 300));
            size_t ref = levenshtein::distance(queries[q], v);
            std::vector<size_t> rows;
            if (s.distance(v.begin(), v.end()) != ref || dp_distance(queries[q], v, rows) != ref) {
                std::fprintf(stderr, "distance mismatch\n");
                return 1;
            }
        }
    }

    // ---------------- build (or load) ----------------
    std::mt19937_64 rng(12345);
    std::vector<float> cent(C * D);
    std::vector<uint32_t> list_start(C + 1, 0), members(N);
    double t_kmeans = 0, t_total_build = 0;
    size_t S = std::min<size_t>({N, 40 * C, size_t(1000000)});
    const int ITER = 10;
    const std::string index_path = prefix + "_index.bin";
    FILE* idx = reuse ? std::fopen(index_path.c_str(), "rb") : nullptr;
    if (idx) {
        double t[2];
        bool ok = std::fread(t, sizeof(double), 2, idx) == 2 && std::fread(cent.data(), sizeof(float), C * D, idx) == C * D &&
                  std::fread(list_start.data(), sizeof(uint32_t), C + 1, idx) == C + 1 &&
                  std::fread(members.data(), sizeof(uint32_t), N, idx) == N;
        std::fclose(idx);
        if (!ok) { std::fprintf(stderr, "bad index file\n"); return 1; }
        t_kmeans = t[0];
        t_total_build = t[1];
        std::fprintf(stderr, "loaded index (built in %.1fs)\n", t_total_build);
    } else {
        auto t_build = Clock::now();
        std::vector<uint32_t> sample(N);
        std::iota(sample.begin(), sample.end(), 0u);
        for (size_t i = 0; i < S; ++i) std::swap(sample[i], sample[i + rng() % (N - i)]);
        sample.resize(S);
        std::vector<float> X(S * D);
        encode_rows(corpus, sample.data(), 0, S, X.data());

        std::vector<float> cnorm, scores;
        for (size_t c = 0; c < C; ++c) std::memcpy(&cent[c * D], &X[c * D], D * sizeof(float));  // sample is shuffled
        std::vector<uint32_t> sa(S);
        const size_t BLK = std::max<size_t>(256, std::min<size_t>(8192, (size_t(1) << 28) / C));
        for (int it = 0; it < ITER; ++it) {
            norms(cent.data(), C, cnorm);
            for (size_t b = 0; b < S; b += BLK)
                nearest_centroid(&X[b * D], std::min(BLK, S - b), cent.data(), cnorm.data(), C, scores, &sa[b]);
            std::vector<double> sum(C * D, 0.0);
            std::vector<size_t> cnt(C, 0);
            for (size_t i = 0; i < S; ++i) {
                ++cnt[sa[i]];
                double* dst = &sum[sa[i] * D];
                const float* src = &X[i * D];
                for (size_t f = 0; f < D; ++f) dst[f] += src[f];
            }
            size_t empty = 0;
            for (size_t c = 0; c < C; ++c) {
                if (cnt[c] == 0) {
                    ++empty;
                    std::memcpy(&cent[c * D], &X[(rng() % S) * D], D * sizeof(float));
                } else {
                    for (size_t f = 0; f < D; ++f) cent[c * D + f] = static_cast<float>(sum[c * D + f] / static_cast<double>(cnt[c]));
                }
            }
            std::fprintf(stderr, "kmeans iter %d empty=%zu (%.1fs)\n", it, empty, secs(t_build));
        }
        t_kmeans = secs(t_build);

        norms(cent.data(), C, cnorm);
        std::vector<uint32_t> assign(N);
        {
            std::vector<float> xb(BLK * D);
            for (size_t b = 0; b < N; b += BLK) {
                size_t rows = std::min(BLK, N - b);
                encode_rows(corpus, nullptr, b, rows, xb.data());
                nearest_centroid(xb.data(), rows, cent.data(), cnorm.data(), C, scores, &assign[b]);
            }
            scores.clear();
            scores.shrink_to_fit();
        }
        for (size_t i = 0; i < N; ++i) ++list_start[assign[i] + 1];
        for (size_t c = 0; c < C; ++c) list_start[c + 1] += list_start[c];
        {
            std::vector<uint32_t> cur(list_start.begin(), list_start.end() - 1);
            for (size_t i = 0; i < N; ++i) members[cur[assign[i]]++] = static_cast<uint32_t>(i);
        }
        t_total_build = secs(t_build);
        FILE* w = std::fopen(index_path.c_str(), "wb");
        double t[2] = {t_kmeans, t_total_build};
        std::fwrite(t, sizeof(double), 2, w);
        std::fwrite(cent.data(), sizeof(float), C * D, w);
        std::fwrite(list_start.data(), sizeof(uint32_t), C + 1, w);
        std::fwrite(members.data(), sizeof(uint32_t), N, w);
        std::fclose(w);
    }
    size_t max_list = 0, empty_lists = 0;
    for (size_t c = 0; c < C; ++c) {
        size_t m = list_start[c + 1] - list_start[c];
        max_list = std::max(max_list, m);
        empty_lists += (m == 0);
    }
    std::fprintf(stderr, "build %.1fs (kmeans %.1fs), max list %zu, empty %zu\n", t_total_build, t_kmeans, max_list, empty_lists);

    // Centroids column-major for the query-time scan: the same loop shape as the library's compare_batch.
    std::vector<float> centT(D * C);
    for (size_t c = 0; c < C; ++c) for (size_t f = 0; f < D; ++f) centT[f * C + c] = cent[c * D + f];

    // ---------------- exact ground truth (all cores) ----------------
    auto t_truth = Clock::now();
    std::vector<size_t> dk(Qt), d1(Qt);
    const std::string truth_path = prefix + "_truth.bin";
    FILE* tf = reuse ? std::fopen(truth_path.c_str(), "rb") : nullptr;
    if (tf) {
        bool ok = std::fread(dk.data(), sizeof(size_t), Qt, tf) == Qt && std::fread(d1.data(), sizeof(size_t), Qt, tf) == Qt;
        std::fclose(tf);
        if (!ok) { std::fprintf(stderr, "bad truth file\n"); return 1; }
    } else {
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        unsigned T = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned t = 0; t < T; ++t)
            pool.emplace_back([&] {
                for (size_t q; (q = next.fetch_add(1)) < Qt;) {
                    rapidfuzz::CachedLevenshtein<char> sc(queries[q].begin(), queries[q].end());
                    TopK top;
                    for (size_t i = 0; i < N; ++i) {
                        auto v = corpus.get(i);
                        size_t d = sc.distance(v.begin(), v.end(), top.cutoff);
                        if (d <= top.cutoff) top.offer(d, static_cast<uint32_t>(i));
                    }
                    auto s = top.sorted();
                    d1[q] = s.front();
                    dk[q] = s.back();
                }
            });
        for (auto& th : pool) th.join();
        FILE* w = std::fopen(truth_path.c_str(), "wb");
        std::fwrite(dk.data(), sizeof(size_t), Qt, w);
        std::fwrite(d1.data(), sizeof(size_t), Qt, w);
        std::fclose(w);
    }
    std::fprintf(stderr, "truth for %zu queries: %.1fs\n", Qt, secs(t_truth));

    FILE* out = std::fopen((prefix + tag + "_queries.csv").c_str(), "w");
    std::fprintf(out, "query,method,nprobe,us,candidates,hits,nearest\n");
    auto record = [&](size_t q, const char* method, size_t nprobe, double t, size_t cand, std::vector<size_t> res) {
        size_t hits = 0;
        for (size_t d : res) hits += (d <= dk[q]);
        std::fprintf(out, "%zu,%s,%zu,%.1f,%zu,%zu,%d\n", q, method, nprobe, t, cand, hits,
                     (!res.empty() && res.front() == d1[q]) ? 1 : 0);
    };

    // ---------------- single-thread timings ----------------
    if (cooldown > 0) std::this_thread::sleep_for(std::chrono::seconds(cooldown));
    std::vector<size_t> dp_rows(1024);
    // Drift check: the same 2,000 plain-DP comparisons before and after the timed part.
    auto calib = [&] {
        auto t0 = Clock::now();
        size_t sum = 0;
        for (size_t i = 0; i < 2000; ++i) sum += dp_distance(queries[0], corpus.get(i * (N / 2000)), dp_rows);
        return us(t0) / 2000.0 + (sum == 0);
    };
    for (auto t0 = Clock::now(); secs(t0) < 2.0;) calib();  // wake the core up after the idle time
    const double calib_before = calib();
    // Two-stage pipeline.
    FP qstore(1);
    std::vector<float> cs(C);
    std::vector<uint32_t> order(C);
    auto two_stage = [&](size_t q, size_t nprobe, bool dp, size_t* cand_out) {
        const std::string& qs = queries[q];
        qstore.encode(qs, 0);
        std::fill(cs.begin(), cs.end(), 0.0f);
        for (size_t f = 0; f < D; ++f) {
            const float qv = qstore.feature_column(f)[0];
            const float* __restrict__ col = &centT[f * C];
            float* __restrict__ o = cs.data();
            for (size_t c = 0; c < C; ++c) {
                float diff = qv - col[c];
                o[c] += diff * diff;
            }
        }
        std::iota(order.begin(), order.end(), 0u);
        size_t np = std::min(nprobe, C);
        std::partial_sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(np), order.end(),
                          [&](uint32_t a, uint32_t b) { return cs[a] < cs[b]; });
        TopK top;
        size_t cand = 0;
        if (dp) {
            std::string_view qv = qs;
            for (size_t p = 0; p < np; ++p)
                for (uint32_t m = list_start[order[p]]; m < list_start[order[p] + 1]; ++m, ++cand)
                    top.offer(dp_distance(qv, corpus.get(members[m]), dp_rows), members[m]);
        } else {
            rapidfuzz::CachedLevenshtein<char> sc(qs.begin(), qs.end());
            for (size_t p = 0; p < np; ++p)
                for (uint32_t m = list_start[order[p]]; m < list_start[order[p] + 1]; ++m, ++cand) {
                    auto v = corpus.get(members[m]);
                    size_t d = sc.distance(v.begin(), v.end(), top.cutoff);
                    if (d <= top.cutoff) top.offer(d, members[m]);
                }
        }
        *cand_out = cand;
        return top.sorted();
    };
    size_t cand = 0;
    for (size_t q = 0; q < std::min<size_t>(Qt, 20); ++q) two_stage(q, 4, false, &cand);  // warm-up
    for (size_t nprobe : {1, 2, 4, 8, 16, 32, 64}) {
        if (nprobe > C) break;
        for (size_t q = 0; q < Qt; ++q) {
            auto t0 = Clock::now();
            auto res = two_stage(q, nprobe, false, &cand);
            record(q, "cluster_bitparallel", nprobe, us(t0), cand, res);
        }
        if (nprobe <= 8)
            for (size_t q = 0; q < std::min<size_t>(Qt, 60); ++q) {
                auto t0 = Clock::now();
                auto res = two_stage(q, nprobe, true, &cand);
                record(q, "cluster_dp", nprobe, us(t0), cand, res);
            }
    }
    // Brute force, bit-parallel with a running cutoff (exact).
    for (size_t q = 0; q < Qs; ++q) {
        auto t0 = Clock::now();
        rapidfuzz::CachedLevenshtein<char> sc(queries[q].begin(), queries[q].end());
        TopK top;
        for (size_t i = 0; i < N; ++i) {
            auto v = corpus.get(i);
            size_t d = sc.distance(v.begin(), v.end(), top.cutoff);
            if (d <= top.cutoff) top.offer(d, static_cast<uint32_t>(i));
        }
        auto res = top.sorted();
        record(q, "brute_bitparallel", 0, us(t0), N, res);
    }
    std::fprintf(stderr, "brute bit-parallel done\n");
    // Brute force, plain DP.
    for (size_t q = 0; q < Qn; ++q) {
        auto t0 = Clock::now();
        TopK top;
        std::string_view qv = queries[q];
        for (size_t i = 0; i < N; ++i) top.offer(dp_distance(qv, corpus.get(i), dp_rows), static_cast<uint32_t>(i));
        auto res = top.sorted();
        record(q, "brute_dp", 0, us(t0), N, res);
        std::fprintf(stderr, "brute dp query %zu done\n", q);
    }

    const double calib_after = calib();
    std::fprintf(stderr, "plain DP us/comparison before %.2f after %.2f\n", calib_before, calib_after);
    std::fclose(out);

    // ---------------- how well does the fingerprint track the edit distance? ----------------
    FILE* pf = std::fopen((prefix + tag + "_pairs.csv").c_str(), "w");
    std::fprintf(pf, "query,kind,lev,fdist\n");
    FP pair(2);
    for (size_t q = 0; q < std::min<size_t>(Qt, 100); ++q) {
        const std::string& qs = queries[q];
        two_stage(q, 8, false, &cand);  // fills `order`
        rapidfuzz::CachedLevenshtein<char> sc(qs.begin(), qs.end());
        pair.encode(qs, 0);
        std::vector<uint32_t> ids;
        for (size_t p = 0; p < std::min<size_t>(8, C); ++p)
            for (uint32_t m = list_start[order[p]]; m < list_start[order[p] + 1]; ++m) ids.push_back(members[m]);
        size_t near = ids.size(), step = std::max<size_t>(1, near / 1500);
        std::vector<std::pair<uint32_t, int>> picks;
        for (size_t i = 0; i < near; i += step) picks.emplace_back(ids[i], 0);
        for (int i = 0; i < 1000; ++i) picks.emplace_back(static_cast<uint32_t>(rng() % N), 1);
        for (auto [id, kind] : picks) {
            auto v = corpus.get(id);
            pair.encode(v, 1);
            std::fprintf(pf, "%zu,%s,%zu,%.6g\n", q, kind ? "random" : "probed", sc.distance(v.begin(), v.end()),
                         static_cast<double>(pair.compare(0, 1)));
        }
    }
    std::fclose(pf);

    FILE* mf = std::fopen((prefix + tag + "_meta.json").c_str(), "w");
    std::fprintf(mf,
                 "{\"n\": %zu, \"corpus_bytes\": %zu, \"clusters\": %zu, \"features\": %zu, \"kmeans_sample\": %zu, "
                 "\"kmeans_iterations\": %d, \"build_seconds\": %.2f, \"kmeans_seconds\": %.2f, "
                 "\"index_bytes\": %zu, \"max_list\": %zu, \"empty_lists\": %zu, \"threads_build\": %u, "
                 "\"queries_truth\": %zu, \"queries_brute_bitparallel\": %zu, \"queries_brute_dp\": %zu, "
                 "\"dp_us_before\": %.3f, \"dp_us_after\": %.3f}\n",
                 N, corpus.bytes, C, D, S, ITER, t_total_build, t_kmeans,
                 C * D * sizeof(float) + N * sizeof(uint32_t) + (C + 1) * sizeof(uint32_t), max_list, empty_lists,
                 std::thread::hardware_concurrency(), Qt, Qs, Qn, calib_before, calib_after);
    std::fclose(mf);
    return 0;
}
