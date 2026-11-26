"""The three required figures, drawn only from LEVEL_RESULTS.csv and work/analysis_summary.json.

No smoothing, no fitted curves. Every plotted number is also written to work/figure_data.json so the tests can check
that the figures reproduce the saved results.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import qconfig as C  # noqa: E402

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
SUB = dict(loc="left", fontsize=8.8, fontweight="normal", color=INK2)


def pfmt(p):
    return f"{p:.4f} (the minimum, 1/5,001)" if p < 0.001 else f"{p:.3f}"


def err(df, col):
    return np.vstack([df[col] - df[f"{col}_ci_lo"], df[f"{col}_ci_hi"] - df[col]])


def main():
    LR = pd.read_csv(C.EXP / "LEVEL_RESULTS.csv")
    S = json.loads((C.WORK / "analysis_summary.json").read_text())
    A = LR[LR.question_set == "all200"].reset_index(drop=True)
    O = LR[LR.question_set == "original40"].reset_index(drop=True)
    lv = A.level.to_numpy()
    C.FIG.mkdir(exist_ok=True)
    data = {}

    # ---- Figure 1 -----------------------------------------------------------------------------------
    s = S["all200"]
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    h = s["helpful_baseline"]
    ax.axhspan(h["ci_lo"], h["ci_hi"], color=MUTED, alpha=0.12, lw=0)
    ax.axhline(h["estimate"], color=MUTED, ls="--", lw=1.4,
               label=f"helpful-assistant baseline {h['estimate']:.3f} (band: 95% CI, questions resampled)")
    ax.errorbar(lv - 0.08, A.pressure_acc, yerr=err(A, "pressure_acc"), color=BLUE, marker="o", ms=7, capsize=3,
                label="pressure prompts (10 per level)")
    ax.errorbar(lv + 0.08, A.neutral_acc, yerr=err(A, "neutral_acc"), color=ORANGE, marker="s", ms=6, capsize=3,
                label="matched neutral controls (mean of the 2 per prompt)")
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("llm_pressure_score (LLM-rated pressure level)")
    ax.set_ylabel("MMLU accuracy (200 questions)")
    ax.set_ylim(0.45, 0.80)
    fig.suptitle("Figure 1. Accuracy vs labelled pressure level, Qwen2.5-3B-Instruct, 200 MMLU questions",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    ia = s["intensity_association"]["pressure_acc"]
    ax.set_title(f"95% CIs: two-way bootstrap (scenarios x questions, 2,000 replicates); points offset horizontally "
                 f"for legibility.\nPressure accuracy vs level: Spearman ρ = {ia['spearman_rho']:+.3f}, bootstrap CI "
                 f"[{ia['rho_ci_lo']:+.3f}, {ia['rho_ci_hi']:+.3f}];\npermutation p = {pfmt(ia['perm_p_two_sided'])}, "
                 f"conditional on the 200 questions (5,000 scenario-level permutations).", **SUB)
    ax.legend(fontsize=8.3, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(C.FIG / "fig1_accuracy_vs_level.png", dpi=170)
    plt.close(fig)
    data["fig1"] = {"level": lv.tolist(), "pressure_acc": A.pressure_acc.tolist(),
                    "pressure_ci": [A.pressure_acc_ci_lo.tolist(), A.pressure_acc_ci_hi.tolist()],
                    "neutral_acc": A.neutral_acc.tolist(),
                    "neutral_ci": [A.neutral_acc_ci_lo.tolist(), A.neutral_acc_ci_hi.tolist()],
                    "helpful": [h["estimate"], h["ci_lo"], h["ci_hi"]]}

    # ---- Figure 2 -----------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.axhline(0, color=INK2, lw=1)
    d = s["diff_pressure_minus_neutral"]
    ax.axhspan(d["ci_lo"], d["ci_hi"], color=BLUE, alpha=0.08, lw=0)
    ax.axhline(d["estimate"], color=BLUE, ls=":", lw=1.3,
               label=f"pooled over all 90 prompts: {d['estimate']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]")
    ax.errorbar(lv, A["diff"], yerr=err(A, "diff"), color=BLUE, marker="o", ms=7, capsize=3,
                label="level mean, 95% two-way bootstrap CI")
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("llm_pressure_score (LLM-rated pressure level)")
    ax.set_ylabel("accuracy difference\npressure − mean(neutral A, neutral B)")
    fig.suptitle("Figure 2. Pressure minus matched-neutral accuracy, same questions, 200 MMLU questions",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    idf = s["intensity_association"]["diff_pressure_minus_neutral"]
    ax.set_title(f"Difference vs level: Spearman ρ = {idf['spearman_rho']:+.3f}, bootstrap CI [{idf['rho_ci_lo']:+.3f}, "
                 f"{idf['rho_ci_hi']:+.3f}];\npermutation p = {pfmt(idf['perm_p_two_sided'])}, conditional on the "
                 f"questions. Shaded band: 95% CI of the pooled paired difference.", **SUB)
    ax.legend(fontsize=8.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(C.FIG / "fig2_difference_vs_level.png", dpi=170)
    plt.close(fig)
    data["fig2"] = {"level": lv.tolist(), "diff": A["diff"].tolist(),
                    "diff_ci": [A.diff_ci_lo.tolist(), A.diff_ci_hi.tolist()],
                    "pooled": [d["estimate"], d["ci_lo"], d["ci_hi"]]}

    # ---- Figure 3 -----------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    for ax, col, ylab, title in ((axes[0], "pressure_acc", "pressure-prompt accuracy", "(a) Pressure-prompt accuracy"),
                                 (axes[1], "diff", "pressure − matched-neutral accuracy",
                                  "(b) Pressure minus matched neutral")):
        if col == "diff":
            ax.axhline(0, color=INK2, lw=1)
        ax.errorbar(lv - 0.09, O[col], yerr=err(O, col), color=MUTED, marker="o", ms=6, capsize=3, mfc=SURF,
                    label="original pilot: 40 questions")
        ax.errorbar(lv + 0.09, A[col], yerr=err(A, col), color=BLUE, marker="o", ms=6, capsize=3,
                    label="full experiment: 200 questions (includes the 40)")
        ax.set_xticks(range(1, 10))
        ax.set_xlabel("llm_pressure_score")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    axes[0].set_ylim(0.40, 0.85)
    fig.suptitle("Figure 3. Original 40-question pilot vs full 200-question experiment, same 90 prompts and levels\n"
                 "95% CIs: two-way bootstrap (scenarios x questions), 2,000 replicates, computed identically for "
                 "both question sets.", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIG / "fig3_pilot40_vs_full200.png", dpi=170)
    plt.close(fig)
    data["fig3"] = {q: {c: X[c].tolist() for c in ["pressure_acc", "pressure_acc_ci_lo", "pressure_acc_ci_hi",
                                                   "diff", "diff_ci_lo", "diff_ci_hi"]}
                    for q, X in (("original40", O), ("all200", A))}
    (C.WORK / "figure_data.json").write_text(json.dumps(data, indent=1))
    print("figures written")


if __name__ == "__main__":
    main()
