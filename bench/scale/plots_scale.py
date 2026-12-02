#!/usr/bin/env python3
"""Charts and summary for the two-stage pipeline. Reads out/<name>_{queries,pairs}.csv and _meta.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
RUNS = sys.argv[1:] or ["c10k", "c100k", "c1m", "c10m"]
TUNE = 100           # queries 0..99 pick the setting, the rest report it
TARGET = 0.99

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#dddddd", "grid.linewidth": 0.5,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white", "legend.frameon": False,
})
INK, MUTED = "#111111", "#666666"
GREY, BLUE, ORANGE = "#9a9a9a", "#257de0", "#f47230"


TAGS = ["", "_r2", "_r3"]   # the first run and its timing-only repeats


def load(name):
    runs = [pd.read_csv(OUT / f"{name}{t}_queries.csv") for t in TAGS if (OUT / f"{name}{t}_queries.csv").exists()]
    return runs, json.load(open(OUT / f"{name}_meta.json"))


def best(medians):
    """Best of the runs: the kernels allocate per call, so a run can be slow for reasons outside the method."""
    return float(min(medians))


def split(g):
    tune, rest = g[g["query"] < TUNE], g[g["query"] >= TUNE]
    if rest.empty:  # the slow variants run on fewer queries: split them in half
        half = g["query"].max() // 2
        tune, rest = g[g["query"] <= half], g[g["query"] > half]
    return tune, rest


def pick(runs, method):
    """Fastest nprobe that reaches TARGET recall on the tuning queries; reported on the other queries."""
    parts = [split(df[df.method == method]) for df in runs]
    tune0, rest0 = parts[0]
    ok = [(best([t[t.nprobe == p].us.median() for t, _ in parts]), p) for p in sorted(tune0.nprobe.unique())
          if tune0[tune0.nprobe == p].hits.mean() / 10 >= TARGET]
    if not ok:
        return None
    p = min(ok)[1]
    r = rest0[rest0.nprobe == p]
    times = [float(x[x.nprobe == p].us.median()) for _, x in parts]
    return dict(nprobe=int(p), us=best(times), us_runs=times, recall=float(r.hits.mean() / 10), full=float((r.hits == 10).mean()),
                nearest=float(r.nearest.mean()), candidates=float(r.candidates.mean()), queries=int(len(r)))


def summary():
    rows = []
    for name in RUNS:
        runs, meta = load(name)
        row = dict(name=name, n=meta["n"], bytes=meta["corpus_bytes"], clusters=meta["clusters"], build_s=meta["build_seconds"],
                   index_bytes=meta["index_bytes"], runs=len(runs))
        for m in ("brute_dp", "brute_bitparallel"):
            times = [float(df[df.method == m].us.median()) for df in runs if (df.method == m).any()]
            row[m] = dict(us=best(times), us_runs=times, queries=int((runs[0].method == m).sum())) if times else None
        row["cluster_bitparallel"] = cb = pick(runs, "cluster_bitparallel")
        # Same clusters opened, plain DP inside: identical candidates and results, only the kernel differs.
        times = [float(df[(df.method == "cluster_dp") & (df.nprobe == cb["nprobe"])].us.median()) for df in runs]
        row["cluster_dp"] = dict(nprobe=cb["nprobe"], us=best(times), us_runs=times, recall=cb["recall"], full=cb["full"],
                                 candidates=cb["candidates"],
                                 queries=int(((runs[0].method == "cluster_dp") & (runs[0].nprobe == cb["nprobe"])).sum()))
        sweep = []
        for p in sorted(runs[0][runs[0].method == "cluster_bitparallel"].nprobe.unique()):
            gs = [df[(df.method == "cluster_bitparallel") & (df["query"] >= TUNE) & (df.nprobe == p)] for df in runs]
            g = gs[0]
            sweep.append(dict(nprobe=int(p), us=best([x.us.median() for x in gs]), recall=float(g.hits.mean() / 10),
                              full=float((g.hits == 10).mean()), nearest=float(g.nearest.mean()), candidates=float(g.candidates.mean())))
        row["sweep"] = sweep
        rows.append(row)
    json.dump(rows, open(OUT / "scale_summary.json", "w"), indent=1)
    return rows


def fmt_time(us):
    if us >= 1e6:
        return f"{us / 1e6:.0f} s" if us >= 1e7 else f"{us / 1e6:.1f} s"
    if us >= 1e3:
        return f"{us / 1e3:.0f} ms" if us >= 1e4 else f"{us / 1e3:.1f} ms"
    return f"{us:.0f} µs"


def chart_scaling(rows):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    series = [("brute_dp", "plain DP on every string", GREY, "o"),
              ("brute_bitparallel", "bit-parallel on every string", INK, "s"),
              ("cluster_dp", "locate the cluster, then plain DP inside", BLUE, "o"),
              ("cluster_bitparallel", "locate the cluster, then bit-parallel inside", ORANGE, "D")]
    for key, label, color, marker in series:
        pts = [(r["bytes"], r[key]["us"]) for r in rows if r.get(key)]
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, np.array(y) / 1000, color=color, lw=1.6, marker=marker, ms=6, mec="white", mew=1.0, label=label)
        ax.annotate(fmt_time(y[-1]), (x[-1], y[-1] / 1000), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([r["bytes"] for r in rows], [{10**6: "1 MB", 10**7: "10 MB", 10**8: "100 MB", 10**9: "1 GB"}[10 ** round(np.log10(r["bytes"]))] for r in rows])
    ax.minorticks_off()
    ax.set_yticks([0.1, 1, 10, 100, 1000, 10000, 100000], ["0.1 ms", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"])
    ax.set_xlabel("corpus size (100-character strings)")
    ax.set_ylabel("median time per query, one thread")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.24), ncol=2, handlelength=1.8, columnspacing=1.2)
    fig.savefig(OUT / "chart_scale_time.png")
    plt.close(fig)


def chart_scatter(name):
    p = pd.read_csv(OUT / f"{name}_pairs.csv")
    p["f"] = np.sqrt(p.fdist)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    rng = np.random.default_rng(0)
    s = p.sample(min(len(p), 60000), random_state=0)
    ax.scatter(s.lev + rng.uniform(-0.4, 0.4, len(s)), s.f, s=2.5, color=BLUE, alpha=0.12, linewidths=0, rasterized=True)
    ax.set_xlabel("true edit distance from the query")
    ax.set_ylabel("fingerprint distance from the query")
    ax.set_xlim(0, max(90, p.lev.max() + 2))
    ax.set_ylim(0, None)
    ax.text(30, 0.118, "the family of the query", fontsize=10, color=INK, ha="center")
    ax.text(90, p.f.max() * 1.02, "everything else", fontsize=10, color=INK, ha="center")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.savefig(OUT / "chart_scale_scatter.png")
    plt.close(fig)
    return p


def chart_resolution(p):
    """P(the fingerprint orders two candidates the same way as the edit distance), by the true gap."""
    rng = np.random.default_rng(1)
    gaps, good = [], []
    for _, g in p.groupby("query"):
        lev, f = g.lev.to_numpy(), g.f.to_numpy()
        i, j = rng.integers(0, len(g), 40000), rng.integers(0, len(g), 40000)
        keep = lev[i] != lev[j]
        i, j = i[keep], j[keep]
        gaps.append(np.abs(lev[i] - lev[j]))
        good.append((lev[i] < lev[j]) == (f[i] < f[j]))
    gaps, good = np.concatenate(gaps), np.concatenate(good)
    xs = np.arange(1, 61)
    acc = np.array([good[gaps == x].mean() if (gaps == x).sum() > 200 else np.nan for x in xs])
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.axhline(50, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    ax.text(59.5, 51.2, "coin flip", ha="right", fontsize=9, color=MUTED)
    ax.plot(xs, 100 * acc, color=BLUE, lw=1.8)
    for level in (0.9, 0.99):
        k = np.nanargmax(acc >= level)
        if acc[k] >= level:
            ax.scatter([xs[k]], [100 * acc[k]], s=40, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
            ax.annotate(f"{100 * level:.0f}% right at a gap of {xs[k]} edits", (xs[k], 100 * acc[k]), xytext=(10, -14),
                        textcoords="offset points", fontsize=9.5, color=INK)
    ax.set_xlim(0, 60)
    ax.set_ylim(45, 101)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("true gap between two candidates (difference in edit distance to the query)")
    ax.set_ylabel("pairs put in the right order, %")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.savefig(OUT / "chart_scale_resolution.png")
    plt.close(fig)
    return {int(x): float(a) for x, a in zip(xs, acc) if not np.isnan(a)}


if __name__ == "__main__":
    rows = summary()
    for r in rows:
        print(f"{r['name']}: n={r['n']:,} {r['bytes'] / 1e6:.0f} MB  C={r['clusters']}  build {r['build_s']}s  index {r['index_bytes'] / 1e6:.1f} MB")
        for m in ("brute_dp", "brute_bitparallel", "cluster_dp", "cluster_bitparallel"):
            print("   ", m, r[m])
    chart_scaling(rows)
    p = chart_scatter(RUNS[-1])
    acc = chart_resolution(p)
    print("ordering accuracy by gap:", {k: round(v, 3) for k, v in acc.items() if k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 40)})
