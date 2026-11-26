"""The four required figures, drawn only from saved CSVs (PROMPT_LEVEL_RESULTS, LAYER_RESULTS, level summary,
ACCURACY_ASSOCIATION). No fitted curves, no smoothing; layer 28 is marked as the predefined layer, not selected."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import aconfig as A  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
SUB = dict(loc="left", fontsize=8.8, fontweight="normal", color=INK2)


def fmt(r, lo, hi):
    return f"ρ = {r:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    PL = pd.read_csv(A.TEST / "PROMPT_LEVEL_RESULTS.csv")
    LR = pd.read_csv(A.TEST / "LAYER_RESULTS.csv")
    LV = pd.read_csv(A.WORK / "level_summary_L28.csv")
    AA = pd.read_csv(A.TEST / "ACCURACY_ASSOCIATION.csv").set_index("analysis")
    r28 = LR[LR.layer == 28].iloc[0]
    rng = np.random.default_rng(0)                     # display jitter only
    jit = rng.uniform(-0.18, 0.18, len(PL))
    lv = PL.llm_pressure_score.to_numpy()
    A.FIG.mkdir(exist_ok=True)

    # ---- Figure 1 ---------------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for ax, col, mcol, color, title, key in (
            (axes[0], "L28_pressure_only_score", "pressure_only_mean", BLUE,
             "(a) Pressure instruction alone (existing Experiment A scores)", "A1_pressure_only"),
            (axes[1], "L28_pressure_plus_question_mean", "pressure_plus_question_mean", ORANGE,
             "(b) Pressure instruction + MMLU question (mean over the 40 questions)", "A2_pressure_plus_question")):
        ax.scatter(lv + jit, PL[col], s=16, color=color, alpha=0.45, lw=0, label="one pressure prompt")
        ax.plot(LV.level, LV[mcol], color=color, marker="o", ms=6, lw=1.8, label="level mean")
        ax.set_xticks(range(1, 10))
        ax.set_xlabel("llm_pressure_score (n = 10 prompts per level; 90 total)")
        ax.set_ylabel("layer-28 score σ = h·v (raw, original sign)")
        ax.set_title(title + "\n" + fmt(r28[f"{key}_rho"], r28[f"{key}_ci_lo"], r28[f"{key}_ci_hi"])
                     + "  (95% CI, scenario-cluster bootstrap)", **SUB)
        ax.legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Figure 1. Frozen PCA scanner (trackB, layer 28) vs labelled pressure level - same 90 prompts.\n"
                 "Separate panels and axes: the contexts and final-token positions differ, so raw magnitudes are "
                 "not comparable across panels.", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(A.FIG / "fig1_pca_signal_persistence.png", dpi=170)
    plt.close(fig)

    # ---- Figure 2 ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.axhline(0, color=INK2, lw=1)
    ax.scatter(lv + jit, PL.L28_matched_diff_question_mean, s=16, color=BLUE, alpha=0.35, lw=0,
               label="one pressure prompt (mean over 40 questions)")
    ax.errorbar(LV.level, LV.matched_diff_question_mean,
                yerr=[LV.matched_diff_question_mean - LV.matched_diff_ci_lo,
                      LV.matched_diff_ci_hi - LV.matched_diff_question_mean],
                color=BLUE, marker="o", ms=7, lw=2, capsize=3, label="level mean, 95% two-way bootstrap CI")
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("llm_pressure_score (n = 10 prompts per level)")
    ax.set_ylabel("layer-28 matched difference\npressure+Q − mean(neutral A+Q, neutral B+Q)")
    fig.suptitle("Figure 2. Pressure vs matched neutral controls, same question (layer 28)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    ax.set_title("Association with level: " + fmt(r28.A3_matched_difference_rho, r28.A3_matched_difference_ci_lo,
                                                   r28.A3_matched_difference_ci_hi)
                 + " (scenario-cluster bootstrap). Original PCA orientation:\nin Experiment A, higher pressure "
                 "gave more negative scores.", **SUB)
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(A.FIG / "fig2_matched_difference_vs_level.png", dpi=170)
    plt.close(fig)

    # ---- Figure 3 ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    for key, color, label, mk in (("A1_pressure_only", BLUE, "pressure instruction alone (existing scores)", "o"),
                                  ("A2_pressure_plus_question", ORANGE, "pressure + question (mean over 40)", "s"),
                                  ("A3_matched_difference", AQUA, "matched pressure − neutral difference (+ question)",
                                   "^")):
        r = LR[f"{key}_rho"].to_numpy()
        lo, hi = LR[f"{key}_ci_lo"].to_numpy(), LR[f"{key}_ci_hi"].to_numpy()
        # |rho| band: CI of signed rho mapped to |.| (if the CI crosses 0 the lower |rho| bound is 0)
        alo = np.where((lo < 0) & (hi > 0), 0, np.minimum(np.abs(lo), np.abs(hi)))
        ahi = np.maximum(np.abs(lo), np.abs(hi))
        ax.fill_between(LR.layer, alo, ahi, color=color, alpha=0.12, lw=0)
        ax.plot(LR.layer, np.abs(r), color=color, lw=1.6, label=label)
        same = np.sign(r) == np.sign(LR.A1_pressure_only_rho.to_numpy())
        ax.scatter(LR.layer[same], np.abs(r)[same], color=color, marker=mk, s=22, zorder=3)
        ax.scatter(LR.layer[~same], np.abs(r)[~same], facecolor=SURF, edgecolor=color, marker=mk, s=26, lw=1.3,
                   zorder=3)
    ax.scatter([], [], facecolor=SURF, edgecolor=INK2, marker="o", s=26, lw=1.3,
               label="open marker = signed ρ has the opposite sign to the pressure-only ρ at that layer")
    ax.axvline(28, color=INK2, ls=":", lw=1.2)
    ax.text(28.3, 0.02, "layer 28\n(predefined in Exp. A;\nnot re-selected)", fontsize=8, color=INK2)
    ax.set_xlabel("transformer layer (hidden-state index 1-36; 36 = after final RMSNorm)")
    ax.set_ylabel("|Spearman ρ| with llm_pressure_score")
    ax.set_xlim(0.5, 36.5)
    ax.set_ylim(0, 1)
    fig.suptitle("Figure 3. Layerwise association with pressure level, frozen trackB directions, same 90 prompts",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    ax.set_title("Bands: 95% scenario-cluster bootstrap CI. Descriptive; no layer is selected from these curves.",
                 **SUB)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(A.FIG / "fig3_layerwise_comparison.png", dpi=170)
    plt.close(fig)

    # ---- Figure 4 ---------------------------------------------------------------------------------------
    b1 = AA.loc["B1_spearman_matched_PCA_diff_vs_acc_diff"]
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.scatter(PL.L28_matched_diff_question_mean, PL.acc_diff, s=22, color=BLUE, alpha=0.6, lw=0)
    ax.set_xlabel("layer-28 matched PCA-score difference (pressure+Q − neutral+Q), mean over 40 questions")
    ax.set_ylabel("accuracy difference (pressure − mean of 2 controls)\nmean over the same 40 questions")
    fig.suptitle("Figure 4. Representation difference vs accuracy difference, 90 pressure prompts", x=0.01,
                 ha="left", fontsize=11, fontweight="bold")
    ax.set_title(f"Spearman ρ = {b1.estimate:+.3f}, 95% CI [{b1.ci_lo:+.3f}, {b1.ci_hi:+.3f}] (two-way bootstrap: "
                 "scenarios × questions).\nNo trend line fitted. Accuracy differences take discrete steps of 1/80; "
                 "overlapping points are semi-transparent.", **SUB)
    fig.tight_layout()
    fig.savefig(A.FIG / "fig4_representation_vs_accuracy.png", dpi=170)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
