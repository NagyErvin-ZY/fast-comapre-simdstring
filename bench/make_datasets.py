#!/usr/bin/env python3
"""Build benchmark corpora and queries. Deterministic. One string per line, UTF-8.

Each dataset has <name>.corpus.txt and <name>.queries.txt in bench/data/.
Queries are corpus strings with random character edits (substitute, insert, delete),
except where the dataset note says otherwise.
"""
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
AZ = "abcdefghijklmnopqrstuvwxyz"
HU = AZ + "áéíóöőúüű"
N_QUERIES = 1000


def rand_str(rng, n, alphabet):
    return "".join(rng.choice(alphabet) for _ in range(n))


def mutate(rng, s, n_edits, alphabet):
    s = list(s)
    for _ in range(n_edits):
        if not s:
            break
        op = rng.randrange(3)
        pos = rng.randrange(len(s))
        if op == 0:
            s[pos] = rng.choice(alphabet)
        elif op == 1:
            s.insert(pos, rng.choice(alphabet))
        elif len(s) > 1:
            del s[pos]
    return "".join(s)


def mutate_rate(rng, s, rate, alphabet):
    return mutate(rng, s, round(rate * len(s)), alphabet)


def write(name, corpus, queries):
    (DATA / f"{name}.corpus.txt").write_text("\n".join(corpus) + "\n", encoding="utf-8")
    (DATA / f"{name}.queries.txt").write_text("\n".join(queries) + "\n", encoding="utf-8")
    lens = sorted(len(c.encode()) for c in corpus)
    print(f"{name}: N={len(corpus)} Q={len(queries)} bytes median={lens[len(lens)//2]} min={lens[0]} max={lens[-1]}")


def clustered(name, n, length, centres, seed, alphabet=AZ):
    """The original article's generator: few random centres, corpus = mutated centres (5-50%),
    query = mutated corpus string (10-40%)."""
    rng = random.Random(seed)
    cs = [rand_str(rng, length, alphabet) for _ in range(centres)]
    corpus = [mutate_rate(rng, rng.choice(cs), rng.uniform(0.05, 0.5), alphabet) for _ in range(n)]
    queries = [mutate_rate(rng, rng.choice(corpus), rng.uniform(0.1, 0.4), alphabet) for _ in range(N_QUERIES)]
    write(name, corpus, queries)


def uniform(name, n, length, seed, alphabet=AZ):
    """No cluster structure. Every corpus string is independent. The query is a corpus string
    with 10-40% edits, so exactly one true neighbour is planted; the rest are chance."""
    rng = random.Random(seed)
    corpus = [rand_str(rng, length, alphabet) for _ in range(n)]
    queries = [mutate_rate(rng, rng.choice(corpus), rng.uniform(0.1, 0.4), alphabet) for _ in range(N_QUERIES)]
    write(name, corpus, queries)


def words(name, source_words, n, seed, alphabet):
    """Real vocabulary. Query = a corpus word with 1 or 2 typos."""
    rng = random.Random(seed)
    pool = sorted(set(source_words))
    corpus = rng.sample(pool, n)
    queries = [mutate(rng, rng.choice(corpus), rng.choice((1, 2)), alphabet) for _ in range(N_QUERIES)]
    write(name, corpus, queries)


def main():
    DATA.mkdir(exist_ok=True)
    n = 10_000
    # 1. Reproduction of the article's setup.
    for length in (20, 100, 500):
        clustered(f"clustered50_len{length}", n, length, 50, seed=42 + length)
    # 2. Same generator, 10x more and smaller families (about 20 strings each).
    clustered("clustered500_len100", n, 100, 500, seed=7)
    # 3. No clusters at all.
    uniform("uniform_len100", n, 100, seed=11)
    # 4. Small alphabet.
    clustered("dna500_len100", n, 100, 500, seed=13, alphabet="acgt")
    # 5. Real words.
    en = [w.strip().lower() for w in open("/usr/share/dict/words", encoding="utf-8")]
    en = [w for w in en if 4 <= len(w) <= 24 and all(c in AZ for c in w)]
    words("english_words", en, n, seed=17, alphabet=AZ)
    hu_path = DATA / "hu.dic"
    if hu_path.exists():
        hu = [line.split("/")[0].strip().lower() for line in open(hu_path, encoding="utf-8")][1:]
        hu = [w for w in hu if 4 <= len(w) <= 24 and all(c in HU for c in w)]
        accented = sum(any(c not in AZ for c in w) for w in hu) / len(hu)
        print(f"hungarian pool: {len(hu)} words, {accented:.0%} contain an accented letter")
        words("hungarian_words", hu, n, seed=19, alphabet=HU)
    # 6. Scale check for the article's headline row.
    if "--large" in sys.argv:
        clustered("clustered50_len100_100k", 100_000, 100, 50, seed=142)


if __name__ == "__main__":
    main()
