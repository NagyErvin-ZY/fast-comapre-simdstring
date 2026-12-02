#!/bin/sh
# Two-stage pipeline at 1 MB, 10 MB, 100 MB and 1 GB, then a control with no families.
# Needs bench/setup.sh first (rapidfuzz-cpp). macOS only: pipeline.cpp uses Accelerate for k-means.
# The full run takes about one hour and writes about 1.2 GB under data/.
#
#   sh bench/scale/run_scale.sh
#   ../.venv/bin/python plots_scale.py      (summary and charts, from bench/scale)
set -e
cd "$(dirname "$0")"
FLAGS="-std=c++17 -O3 -mcpu=native -pthread"
clang++ $FLAGS gen.cpp -o gen
clang++ $FLAGS -DACCELERATE_NEW_LAPACK -I../../include -I../third_party/rapidfuzz-cpp pipeline.cpp -framework Accelerate -o pipeline
mkdir -p data out

# gen <strings> <families> <length> <seed> <queries> <prefix>     (500 strings in a family; 0 = no families)
[ -f data/c10k.corpus.txt ]  || ./gen 10000 20 100 7 300 data/c10k
[ -f data/c100k.corpus.txt ] || ./gen 100000 200 100 7 300 data/c100k
[ -f data/c1m.corpus.txt ]   || ./gen 1000000 2000 100 7 300 data/c1m
[ -f data/c10m.corpus.txt ]  || ./gen 10000000 20000 100 7 300 data/c10m
[ -f data/u1m.corpus.txt ]   || ./gen 1000000 0 100 9 300 data/u1m

# pipeline <corpus> <queries> <clusters> <out_prefix> <Q truth> <Q brute bit-parallel> <Q brute DP> <fresh|reuse> <idle s> [tag]
# The timed part starts after an idle period, and the meta file records a drift check (plain-DP time
# per comparison before and after). The first pass builds and saves the index and the ground truth.
./pipeline data/c10k.corpus.txt  data/c10k.queries.txt  40    out/c10k  300 100 20 fresh 20
./pipeline data/c100k.corpus.txt data/c100k.queries.txt 400   out/c100k 300 100 10 fresh 30
./pipeline data/c1m.corpus.txt   data/c1m.queries.txt   4000  out/c1m   300 30 5   fresh 90
./pipeline data/c10m.corpus.txt  data/c10m.queries.txt  40000 out/c10m  300 10 3   fresh 240

# Two timing-only repeats on the saved indexes. plots_scale.py reports the best of the three runs.
sleep 60
for tag in _r2 _r3; do
  ./pipeline data/c10k.corpus.txt  data/c10k.queries.txt  40    out/c10k  300 100 20 reuse 15 $tag
  ./pipeline data/c100k.corpus.txt data/c100k.queries.txt 400   out/c100k 300 100 10 reuse 20 $tag
  ./pipeline data/c1m.corpus.txt   data/c1m.queries.txt   4000  out/c1m   300 30 5   reuse 30 $tag
  ./pipeline data/c10m.corpus.txt  data/c10m.queries.txt  40000 out/c10m  300 10 1   reuse 60 $tag
done

# Control: 1 million independent strings. There is no cluster for the first stage to locate.
./pipeline data/u1m.corpus.txt data/u1m.queries.txt 4000 out/u1m 300 10 0 fresh 30
echo ALL_DONE
