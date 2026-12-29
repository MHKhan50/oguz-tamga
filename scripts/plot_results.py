"""Figures from results/summary.csv and results/pairs.csv (no model runs needed).

    python scripts/plot_results.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"
# each method with its better confidence signal, as in the README's open-set table
BEST = [("word_raw", "margin"), ("char_raw", "margin"), ("char_folded", "margin"), ("e5_small", "top1"), ("labse", "margin")]
LANG = {"tur": "Turkish", "azj": "Azerbaijani", "uzn": "Uzbek", "kaz": "Kazakh", "kir": "Kyrgyz"}


def read(name):
    with open(ROOT / "results" / name, newline="") as fh:
        return list(csv.DictReader(fh))


def open_set():
    s = {(r["method"], r["confidence"]): r for r in read("summary.csv") if r["pairs"] == "all"}
    names = [m for m, _ in BEST]
    get = lambda k: np.array([float(s[b][k]) for b in BEST])                                   # noqa: E731
    true_e, wrong_e, abst = get("answered_with_true_evidence"), get("answered_with_wrong_evidence"), get("abstained_when_evidence_existed")
    no_ans = get("answered_when_no_evidence")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(names))[::-1]
    a.barh(y, true_e, color=GREEN, label="answered with the true evidence")
    a.barh(y, wrong_e, left=true_e, color=RED, label="answered with wrong evidence")
    a.barh(y, abst, left=true_e + wrong_e, color=YELLOW, label="said nothing found")
    a.set_yticks(y, names); a.set_xlim(0, 1); a.set_title("Evidence exists", fontsize=10)
    a.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3)
    b.barh(y, 1 - no_ans, color=GREEN, label="said nothing found")
    b.barh(y, no_ans, left=1 - no_ans, color=RED, label="answered anyway")
    b.set_yticks(y, []); b.set_xlim(0, 1); b.set_title("No evidence exists", fontsize=10)
    b.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False); ax.set_xlabel("share of queries (mean of 5 seeds)")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "open_set_outcomes.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def pairs():
    rows = [r for r in read("pairs.csv") if r["confidence"] == "top1" and r["seed"] == "11"]
    langs = ["tur", "azj", "uzn", "kaz", "kir"]                                          # Latin first, then Cyrillic
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4))
    for ax, m in zip(axes, ("char_folded", "e5_small")):
        g = np.full((5, 5), np.nan)
        for r in rows:
            if r["method"] == m:
                g[langs.index(r["source"]), langs.index(r["target"])] = float(r["recall_at_1"])
        im = ax.imshow(g, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                if not np.isnan(g[i, j]):
                    ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if g[i, j] > 0.6 else "black")
        ax.set_xticks(range(5), [LANG[l] for l in langs], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(5), [LANG[l] for l in langs] if m == "char_folded" else [], fontsize=8)
        ax.axhline(2.5, color=RED, lw=1); ax.axvline(2.5, color=RED, lw=1)
        ax.set_title(m, fontsize=10); ax.set_xlabel("evidence language")
        if m == "char_folded":
            ax.set_ylabel("query language")
    fig.colorbar(im, ax=axes, fraction=0.025, label="Recall@1")
    fig.savefig(ROOT / "figures" / "recall_by_pair.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    open_set()
    pairs()
