#!/bin/sh
# One-time setup for the benchmark harness. Run from anywhere: sh bench/setup.sh
set -e
cd "$(dirname "$0")"

# Exact baseline: rapidfuzz-cpp, header-only, pinned.
if [ ! -d third_party/rapidfuzz-cpp ]; then
  mkdir -p third_party
  git clone https://github.com/rapidfuzz/rapidfuzz-cpp third_party/rapidfuzz-cpp
  git -C third_party/rapidfuzz-cpp checkout 194bcb34134a96e831e7eda2d6400e50c4390e46
fi

# Hungarian word list for the hungarian_words dataset (wooorm/dictionaries).
mkdir -p data
[ -f data/hu.dic ] || curl -sL -o data/hu.dic https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/hu/index.dic

# Datasets for run_all.sh (deterministic; --large adds the 100K set).
python3 make_datasets.py --large

# Python packages for analyze.py and the plot scripts.
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
echo "setup done"
