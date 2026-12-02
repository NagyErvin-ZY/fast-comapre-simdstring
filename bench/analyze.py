#!/usr/bin/env python3
"""Turn bench/out/*.csv into summary tables (out/summary.json and printed Markdown)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
PCTS = [0.01, 0.02, 0.05, 0.10, 0.20]
RNG = np.random.default_rng(0)


def ranks(col):
    return np.array([[int(x) for x in s.split()] for s in col])


def ci(values, n_boot=2000):
    """Mean and 95% bootstrap interval over queries."""
    values = np.asarray(values, dtype=float)
    idx = RNG.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def quality(path):
    df = pd.read_csv(path)
    name = path.stem.replace("quality_", "")
    rows = []
    for ext, g in df.groupby("extractor"):
        n, k = int(g.n.iloc[0]), int(g.k.iloc[0])
        strict, tie = ranks(g.strict_ranks), ranks(g.tie_ranks)
        row = {"dataset": name, "extractor": ext, "n": n, "k": k, "queries": len(g),
               "median_d1": float(g.d1.median()), "median_dk": float(g.dk.median()),
               "median_tie_size": float(g.tie_size.median())}
        for p in PCTS:
            P = max(k, int(np.ceil(p * n)))
            tie_rec = (tie < P).mean(axis=1)
            row[f"tie_{p}"] = ci(tie_rec)
            row[f"strict_{p}"] = ci((strict < P).mean(axis=1))
            row[f"full_{p}"] = float((tie_rec == 1).mean())
            row[f"top1_{p}"] = float((strict[:, 0] < P).mean())
        # Smallest candidate share that reaches a mean tie-aware recall target.
        worst = np.sort(tie, axis=1)
        for target in (0.95, 0.99):
            grid = np.unique(np.concatenate([np.arange(k, 200), np.geomspace(200, n, 400).astype(int)]))
            ok = [P for P in grid if (worst < P).mean() >= target]
            row[f"pct_for_{target}"] = (ok[0] / n) if ok else None
        rows.append(row)
    return rows


def timing(path):
    if path.stat().st_size < 100:   # still being written
        return []
    df = pd.read_csv(path)
    name = path.stem.replace("timing_", "")
    naive = df[df.method == "naive_brute"].us.to_numpy()
    strong = df[df.method == "strong_exact"].us.to_numpy()
    rows = [{"dataset": name, "method": "naive_brute", "median_us": float(np.median(naive)), "queries": len(naive)},
            {"dataset": name, "method": "strong_exact", "median_us": float(np.median(strong)),
             "speedup_vs_naive": float(naive.sum() / strong.sum())}]
    for (method, ext, pct), g in df[df.method.isin(["lib", "filter_strong"])].groupby(["method", "extractor", "pct"]):
        us = g.us.to_numpy()
        rows.append({"dataset": name, "method": method, "extractor": ext, "pct": float(pct),
                     "median_us": float(np.median(us)),
                     "speedup_vs_naive": float(naive.sum() / us.sum()),
                     "speedup_vs_strong": float(strong.sum() / us.sum()),
                     "recall_tie": float(g.recall_tie.mean())})
    return rows


def main():
    q = [r for p in sorted(OUT.glob("quality_*.csv")) for r in quality(p)]
    t = [r for p in sorted(OUT.glob("timing_*.csv")) for r in timing(p)]
    (OUT / "summary.json").write_text(json.dumps({"quality": q, "timing": t}, indent=1))

    print("## Recall at a 5% filter, K=10 (tie-aware mean [95% CI] | index-based | full top-K | nearest found)")
    for r in q:
        if r["k"] != 10:
            continue
        m, lo, hi = r["tie_0.05"]
        print(f"{r['dataset']:28s} {r['extractor']:10s} {m:6.1%} [{lo:.1%},{hi:.1%}] | {r['strict_0.05'][0]:6.1%} | "
              f"{r['full_0.05']:6.1%} | {r['top1_0.05']:6.1%} | ties {r['median_tie_size']:.0f} | "
              f"need {r['pct_for_0.95']} / {r['pct_for_0.99']}")
    print("\n## Timing, K=10, single thread (median us | x naive | x strong | recall)")
    for r in t:
        if r["method"] in ("naive_brute", "strong_exact"):
            print(f"{r['dataset']:28s} {r['method']:14s} {r['median_us']:12.0f} {r.get('speedup_vs_naive', 1):8.1f}x")
        elif r["pct"] == 0.05:
            print(f"{r['dataset']:28s} {r['method']:14s} {r['extractor']:10s} {r['median_us']:10.0f} "
                  f"{r['speedup_vs_naive']:7.1f}x {r['speedup_vs_strong']:6.2f}x {r['recall_tie']:6.1%}")


if __name__ == "__main__":
    main()
