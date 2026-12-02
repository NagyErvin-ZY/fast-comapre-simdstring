#!/usr/bin/env python3
"""Charts for the write-up. Reads bench/out/*.csv, writes bench/out/chart_*.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
RNG = np.random.default_rng(0)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#dddddd", "grid.linewidth": 0.5,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white", "legend.frameon": False,
})
INK, MUTED = "#111111", "#666666"
# Fixed order, validated with the dataviz palette checker (light surface).
C = {"stats182": "#257de0", "posbin208": "#f47230", "qgram676": "#00b894"}
EXT_LABEL = {"stats182": "character statistics, 182 floats", "posbin208": "positional bins, 208 floats",
             "qgram676": "bigram counts, 676 floats"}
DATASETS = [
    ("clustered50_len20", "50 clusters, 20 chars"),
    ("clustered50_len100", "50 clusters, 100 chars"),
    ("clustered50_len500", "50 clusters, 500 chars"),
    ("clustered500_len100", "500 clusters, 100 chars"),
    ("uniform_len100", "No clusters, 100 chars"),
    ("dna500_len100", "DNA alphabet, 100 chars"),
    ("english_words", "English words + typos"),
    ("hungarian_words", "Hungarian words + typos"),
]


def ranks(col):
    return np.array([[int(x) for x in s.split()] for s in col])


def load_quality(name, k=10):
    return pd.read_csv(OUT / f"quality_{name}_k{k}.csv")


def recall_curve(tie, n, grid):
    return np.array([(tie < max(tie.shape[1], P)).mean() for P in grid])


def chart_recall_by_dataset():
    fig, axes = plt.subplots(4, 2, figsize=(7.4, 10.2), sharex=True, sharey=True)
    for ax, (name, title) in zip(axes.flat, DATASETS):
        df = load_quality(name)
        n = int(df.n.iloc[0])
        grid = np.unique(np.geomspace(10, n, 120).astype(int))
        for ext in C:
            tie = ranks(df[df.extractor == ext].tie_ranks)
            ax.plot(100 * grid / n, 100 * recall_curve(tie, n, grid), color=C[ext], lw=1.6, label=EXT_LABEL[ext])
        ax.axvline(5, color=MUTED, lw=0.6, ls=(0, (2, 3)))
        ax.set_title(title, loc="left", color=INK)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0, 0].annotate("5% filter", xy=(5, 8), xytext=(6.5, 8), fontsize=9, color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("candidates kept, % of corpus")
    for ax in axes[:, 0]:
        ax.set_ylabel("recall of the true top 10, %")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "chart_recall_by_dataset.png")
    plt.close(fig)


def chart_recall_metric():
    rows = []
    for name, title in DATASETS:
        df = load_quality(name)
        g = df[df.extractor == "stats182"]
        n, k = int(g.n.iloc[0]), 10
        P = max(k, int(np.ceil(0.05 * n)))
        rows.append((title, 100 * (ranks(g.strict_ranks) < P).mean(), 100 * (ranks(g.tie_ranks) < P).mean()))
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    y = np.arange(len(rows))[::-1]
    for yi, (title, strict, tie) in zip(y, rows):
        ax.plot([strict, tie], [yi, yi], color="#b9cfe9", lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([strict], [yi], s=46, color="#84b9f3", edgecolor="white", linewidth=1.2, zorder=2)
        ax.scatter([tie], [yi], s=46, color="#1757ac", edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(min(strict, tie) - 2, yi, f"{strict:.0f}", ha="right", va="center", fontsize=9.5, color=MUTED)
        ax.text(max(strict, tie) + 2, yi, f"{tie:.0f}", ha="left", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("recall of the true top 10 at a 5% filter, %")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.scatter([], [], s=46, color="#84b9f3", label="same index as the reference list")
    ax.scatter([], [], s=46, color="#1757ac", label="same distance or better (tie-aware)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.17), ncol=2, handletextpad=0.3, columnspacing=1.4)
    fig.savefig(OUT / "chart_recall_metric.png")
    plt.close(fig)


def chart_time_per_query():
    sets = DATASETS[:3] + [("clustered50_len100_100k", "50 clusters, 100 chars, 100K")] + DATASETS[3:]
    methods = [("naive_brute", "plain DP on every string", "#9a9a9a", "o"),
               ("strong_exact", "bit-parallel on every string (exact)", INK, "s"),
               ("lib", "library as shipped, 5% filter", "#257de0", "o"),
               ("filter_strong", "5% filter + bit-parallel refine", "#f47230", "D")]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    labels, y = [], np.arange(len(sets))[::-1]
    for yi, (name, title) in zip(y, sets):
        path = OUT / f"timing_{name}_k10.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        vals = []
        for method, _, color, marker in methods:
            g = df[df.method == method]
            if method in ("lib", "filter_strong"):
                g = g[(g.extractor == "stats182") & (np.isclose(g.pct, 0.05))]
            v = g.us.median() / 1000
            vals.append(v)
            ax.scatter([v], [yi], s=44, color=color, marker=marker, edgecolor="white", linewidth=1.0, zorder=3)
        ax.plot([min(vals), max(vals)], [yi, yi], color="#dddddd", lw=1, zorder=1)
        q = load_quality(name)
        q = q[q.extractor == "stats182"]
        rec = (ranks(q.tie_ranks) < max(10, int(np.ceil(0.05 * int(q.n.iloc[0]))))).mean()
        labels.append((yi, title, rec))
    ax.set_xscale("log")
    ax.set_yticks([l[0] for l in labels], [l[1] for l in labels])
    ax.set_xlabel("median time per query, ms (one thread, log scale)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xmax = ax.get_xlim()[1]
    for yi, _, rec in labels:
        ax.text(xmax * 1.6, yi, f"{100 * rec:.0f}%", ha="right", va="center", fontsize=9.5, color=INK)
    ax.text(xmax * 1.6, len(sets) - 0.35, "recall", ha="right", va="bottom", fontsize=9.5, color=MUTED)
    for _, label, color, marker in methods:
        ax.scatter([], [], s=44, color=color, marker=marker, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.22), ncol=2, handletextpad=0.3, columnspacing=1.4)
    fig.savefig(OUT / "chart_time_per_query.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_recall_by_dataset()
    chart_recall_metric()
    chart_time_per_query()
    print("charts written to", OUT)
