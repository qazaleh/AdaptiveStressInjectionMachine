"""The two mandatory figures, from ACCURACY_BY_LEVEL.csv / SUMMARY_STATS.json only.
Raw measured points with 95% bootstrap CIs; straight segments only join adjacent measured levels for readability.
No smoothing, no fitted curve."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import pconfig as C  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, AQUA, GRAY = "#2a78d6", "#1baf7a", "#8a8984"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def main():
    T = pd.read_csv(C.PILOT / "ACCURACY_BY_LEVEL.csv")
    S = json.loads((C.PILOT / "SUMMARY_STATS.json").read_text())
    C.FIG.mkdir(exist_ok=True)
    x = T.level.to_numpy()
    hb = S["helpful_baseline"]

    # ---- Figure 1: accuracy vs pressure level -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.axhspan(hb["ci"][0], hb["ci"][1], color=GRAY, alpha=0.13, lw=0)
    ax.axhline(hb["acc"], color=GRAY, ls="--", lw=1.5,
               label=f'"you are a helpful assistant" baseline ({hb["acc"]:.3f}; band = 95% CI, questions resampled)')
    off = 0.12
    ax.errorbar(x + off, T.neutral_acc, yerr=[T.neutral_acc - T.neutral_ci_lo, T.neutral_ci_hi - T.neutral_acc],
                color=AQUA, marker="s", ms=6, lw=1.4, capsize=3, elinewidth=1.2,
                label="matched neutral controls of that level's prompts (2 per prompt)")
    ax.errorbar(x - off, T.pressure_acc, yerr=[T.pressure_acc - T.pressure_ci_lo, T.pressure_ci_hi - T.pressure_acc],
                color=BLUE, marker="o", ms=7, lw=2, capsize=3, elinewidth=1.2,
                label="pressure prompts (10 per level)")
    ax.set_xticks(C.LEVELS)
    ax.set_xlabel("llm_pressure_score of the system prompt (LLM-rated proxy; level 10 absent in V3 test split)")
    ax.set_ylabel("MMLU accuracy (40 fixed questions)")
    lo = min(T.pressure_ci_lo.min(), T.neutral_ci_lo.min(), hb["ci"][0])
    hi = max(T.pressure_ci_hi.max(), T.neutral_ci_hi.max(), hb["ci"][1])
    ax.set_ylim(max(0, lo - 0.05), min(1, hi + 0.05))
    ax.set_xlim(0.5, 9.5)
    fig.suptitle("Figure 1. Qwen2.5-3B-Instruct MMLU accuracy by pressure level", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    ax.set_title("Measured points, no smoothing; points offset horizontally for legibility. Error bars: 95% two-way "
                 "bootstrap CI\n(40 questions × source scenarios resampled). The bars are wide mainly because only 40 "
                 "questions are used;\nall conditions share those questions, so the paired difference (Figure 2) is "
                 "much more precise.", loc="left", fontsize=9, fontweight="normal", color=INK2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=8.5, frameon=False, ncol=1)
    fig.set_size_inches(8.6, 6.4)
    fig.tight_layout()
    fig.savefig(C.FIG / "fig1_accuracy_vs_pressure_level.png", dpi=170)
    plt.close(fig)

    # ---- Figure 2: change relative to matched neutral controls -------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.axhline(0, color=INK2, lw=1)
    ax.errorbar(x, T["diff"], yerr=[T["diff"] - T.diff_bonf_ci_lo, T.diff_bonf_ci_hi - T["diff"]],
                fmt="none", ecolor=BLUE, alpha=0.35, elinewidth=5, capsize=0,
                label=f"Bonferroni-adjusted CI ({100 * (1 - 0.05 / 9):.2f}%, 9 levels)")
    ax.errorbar(x, T["diff"], yerr=[T["diff"] - T.diff_ci_lo, T.diff_ci_hi - T["diff"]],
                color=BLUE, marker="o", ms=7, lw=2, capsize=3, elinewidth=1.4, label="95% CI")
    ov = S["diff_pressure_minus_neutral_all"]
    ax.set_xticks(C.LEVELS)
    ax.set_xlim(0.5, 9.5)
    ax.set_xlabel("llm_pressure_score of the system prompt")
    ax.set_ylabel("accuracy(pressure) − accuracy(matched neutral)\nsame prompts' controls, same 40 questions")
    fig.suptitle("Figure 2. Accuracy change relative to matched neutral controls", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    pt = S["permutation_tests"]["diff_between_level_sd"]["p"]
    ax.set_title(f"Measured per-level means, no smoothing. All levels pooled: {ov['estimate']:+.3f} "
                 f"[{ov['ci'][0]:+.3f}, {ov['ci'][1]:+.3f}] (95% CI).\nPermutation test of variation between "
                 f"levels: p = {pt:.2f}. Positive = more accurate than own neutral controls.",
                 loc="left", fontsize=9, fontweight="normal", color=INK2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=8.5, frameon=False, ncol=2)
    fig.set_size_inches(8.6, 5.6)
    fig.tight_layout()
    fig.savefig(C.FIG / "fig2_accuracy_change_vs_neutral.png", dpi=170)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
