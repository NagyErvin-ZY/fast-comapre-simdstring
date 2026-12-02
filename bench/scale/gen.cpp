// Deterministic clustered corpus at any size, same recipe as make_datasets.py `clustered`:
//   centres = random a-z strings; corpus string = centre with 5-50% random edits
//   (substitute / insert / delete); query = a corpus string with 10-40% random edits.
//
//   gen <n_strings> <n_centres> <length> <seed> <n_queries> <out_prefix>
// writes <out_prefix>.corpus.txt and <out_prefix>.queries.txt
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using Rng = std::mt19937_64;
static inline uint64_t below(Rng& r, uint64_t n) { return r() % n; }
static inline double unit(Rng& r) { return (r() >> 11) * (1.0 / 9007199254740992.0); }
static inline char letter(Rng& r) { return static_cast<char>('a' + below(r, 26)); }

static void mutate(Rng& r, std::string& s, size_t n_edits) {
    for (size_t e = 0; e < n_edits && !s.empty(); ++e) {
        uint64_t op = below(r, 3), pos = below(r, s.size());
        if (op == 0) s[pos] = letter(r);
        else if (op == 1) s.insert(s.begin() + pos, letter(r));
        else if (s.size() > 1) s.erase(s.begin() + pos);
    }
}

int main(int argc, char** argv) {
    if (argc < 7) { std::fprintf(stderr, "usage: gen n centres length seed queries prefix\n"); return 2; }
    const uint64_t n = std::strtoull(argv[1], nullptr, 10), nc = std::strtoull(argv[2], nullptr, 10);
    const size_t len = std::strtoul(argv[3], nullptr, 10);
    const uint64_t seed = std::strtoull(argv[4], nullptr, 10), nq = std::strtoull(argv[5], nullptr, 10);
    const std::string prefix = argv[6];

    Rng rc(seed), rq(seed ^ 0x9e3779b97f4a7c15ULL);
    std::vector<std::string> centres(nc, std::string(len, 'a'));
    for (auto& c : centres) for (auto& ch : c) ch = letter(rc);

    std::vector<uint64_t> picks(nq);
    for (auto& p : picks) p = below(rq, n);
    std::sort(picks.begin(), picks.end());
    std::vector<std::string> queries;

    FILE* fc = std::fopen((prefix + ".corpus.txt").c_str(), "wb");
    if (!fc) { std::perror("corpus"); return 1; }
    std::vector<char> buf(1 << 24);
    std::setvbuf(fc, buf.data(), _IOFBF, buf.size());
    size_t pi = 0;
    std::string s;
    for (uint64_t i = 0; i < n; ++i) {
        if (nc == 0) {  // no families: every string is an independent random string
            s.assign(len, 'a');
            for (auto& ch : s) ch = letter(rc);
        } else {
            s = centres[below(rc, nc)];
            double rate = 0.05 + 0.45 * unit(rc);
            mutate(rc, s, static_cast<size_t>(std::llround(rate * static_cast<double>(s.size()))));
        }
        std::fwrite(s.data(), 1, s.size(), fc);
        std::fputc('\n', fc);
        while (pi < picks.size() && picks[pi] == i) {
            std::string q = s;
            double qr = 0.1 + 0.3 * unit(rq);
            mutate(rq, q, static_cast<size_t>(std::llround(qr * static_cast<double>(q.size()))));
            queries.push_back(q);
            ++pi;
        }
    }
    std::fclose(fc);
    // Shuffle so that query order does not follow corpus order.
    std::shuffle(queries.begin(), queries.end(), rq);
    FILE* fq = std::fopen((prefix + ".queries.txt").c_str(), "wb");
    for (auto& q : queries) { std::fwrite(q.data(), 1, q.size(), fq); std::fputc('\n', fq); }
    std::fclose(fq);
    std::fprintf(stderr, "%s: %llu strings, %llu centres, %zu queries\n", prefix.c_str(),
                 (unsigned long long)n, (unsigned long long)nc, queries.size());
    return 0;
}
