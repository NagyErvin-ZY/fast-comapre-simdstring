#!/bin/sh
# Runs every benchmark. Quality first (multi-threaded ground truth), then timing (one at a time, single-threaded).
# Needs bench/setup.sh first. Then: .venv/bin/python analyze.py && .venv/bin/python plots.py
set -e
cd "$(dirname "$0")"
mkdir -p out
clang++ -std=c++17 -O3 -mcpu=native -pthread -I../include -Ithird_party/rapidfuzz-cpp bench.cpp -o out/bench
SETS="clustered50_len20 clustered50_len100 clustered50_len500 clustered500_len100 uniform_len100 dna500_len100 english_words hungarian_words"
for d in $SETS; do
  for k in 10 50; do ./out/bench quality data/$d.corpus.txt data/$d.queries.txt $k out/quality_${d}_k$k.csv; done
done
./out/bench quality data/clustered50_len100_100k.corpus.txt data/clustered50_len100_100k.queries.txt 10 out/quality_clustered50_len100_100k_k10.csv
for d in $SETS; do
  nq=100; [ "$d" = clustered50_len500 ] && nq=20
  ./out/bench timing data/$d.corpus.txt data/$d.queries.txt 10 $nq out/timing_${d}_k10.csv
done
./out/bench timing data/clustered50_len100_100k.corpus.txt data/clustered50_len100_100k.queries.txt 10 20 out/timing_clustered50_len100_100k_k10.csv
echo ALL_DONE
