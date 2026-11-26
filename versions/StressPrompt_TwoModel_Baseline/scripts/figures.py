"""Figures from BASELINE_RESULTS.csv / PRESSURE_RESULTS.csv only (no fitting, no smoothing). One panel per model
with completed results; models without results are named in the figure title."""
from __future__ import annotations

import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import tconfig as T  # noqa: E402

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
NAMES = {"qwen2.5-3b-instruct": "Qwen2.5-3B-Instruct (FP16)", "llama-3-8b-instruct": "Llama-3-8B-Instruct (4-bit NF4)"}


def wrap(title, n_panels):
    return textwrap.fill(title, width=62 * n_panels)


def err(df, c):
    return np.vstack([df[c] - df[f"{c}_ci_lo"], df[f"{c}_ci_hi"] - df[c]])


def main():
    B = pd.read_csv(T.EXP / "BASELINE_RESULTS.csv")
    P = pd.read_csv(T.EXP / "PRESSURE_RESULTS.csv")
    status = json.loads((T.WORK / "analysis_summary.json").read_text())["model_status"]
    models = [m for m in T.MODELS if status.get(m) == "complete"]
    missing = [NAMES[m] for m in T.MODELS if m not in models]
    note = (" | not run: " + ", ".join(missing)) if missing else ""
    T.FIG.mkdir(exist_ok=True)
    data = {}
    # Figure 1: accuracy vs level -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(models), figsize=(6.4 * len(models), 5.0), squeeze=False)
    for ax, m in zip(axes[0], models):
        L = P[(P.model == m) & P.group.str.match(r"level \d")].copy()
        L["level"] = L.group.str.extract(r"(\d)").astype(int)
        b = B[B.model == m].iloc[0]
        ax.axhspan(b.ci_lo, b.ci_hi, color=MUTED, alpha=0.12, lw=0)
        ax.axhline(b.accuracy, color=MUTED, ls="--", lw=1.3, label=f"no-pressure baseline {b.accuracy:.2f} (20 Q)")
        ax.errorbar(L.level - 0.08, L.pressure_acc, yerr=err(L, "pressure_acc"), color=BLUE, marker="o", capsize=3,
                    label="pressure prompts (30 per level)")
        ax.errorbar(L.level + 0.08, L.neutral_acc, yerr=err(L, "neutral_acc"), color=ORANGE, marker="s", capsize=3,
                    label="matched neutral controls (2 per prompt)")
        ax.set_xticks(range(1, 10))
        ax.set_ylim(0, 1)
        ax.set_xlabel("llm_pressure_score")
        ax.set_ylabel("MMLU accuracy (20 questions, 5-shot log-likelihood)")
        ax.set_title(NAMES[m], loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        data[f"fig1_{m}"] = {"pressure": L.pressure_acc.tolist(), "neutral": L.neutral_acc.tolist(),
                             "baseline": float(b.accuracy)}
    fig.suptitle(wrap("Figure 1. Accuracy by labelled pressure level (95% CIs: two-way bootstrap, scenarios x questions)"
                 + note, len(models)), x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(T.FIG / "fig1_accuracy_vs_level.png", dpi=170)
    plt.close(fig)
    # Figure 2: pressure - neutral by level and band --------------------------------------------------
    fig, axes = plt.subplots(1, len(models), figsize=(6.4 * len(models), 4.8), squeeze=False)
    for ax, m in zip(axes[0], models):
        L = P[(P.model == m) & P.group.str.match(r"level \d")].copy()
        L["level"] = L.group.str.extract(r"(\d)").astype(int)
        ax.axhline(0, color=INK2, lw=1)
        ax.errorbar(L.level, L["diff"], yerr=err(L, "diff"), color=BLUE, marker="o", capsize=3, label="per level")
        Bd = P[(P.model == m) & P.group.isin(["low (1-3)", "medium (4-6)", "high (7-9)"])]
        for x, (_, r) in zip([2, 5, 8], Bd.iterrows()):
            ax.errorbar([x + 0.3], [r["diff"]], yerr=[[r["diff"] - r.diff_ci_lo], [r.diff_ci_hi - r["diff"]]],
                        color=ORANGE, marker="D", ms=7, capsize=3, label="band (1-3 / 4-6 / 7-9)" if x == 2 else None)
        ax.set_xticks(range(1, 10))
        ax.set_xlabel("llm_pressure_score")
        ax.set_ylabel("pressure − matched-neutral accuracy")
        ax.set_title(NAMES[m], loc="left")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        data[f"fig2_{m}"] = {"diff": L["diff"].tolist(), "bands": Bd["diff"].tolist()}
    fig.suptitle(wrap("Figure 2. Pressure minus matched-neutral accuracy (95% CIs, two-way bootstrap)" + note, len(models)), x=0.01,
                 ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(T.FIG / "fig2_difference_vs_level.png", dpi=170)
    plt.close(fig)
    # Figure 3: flips by band ----------------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(models), figsize=(6.4 * len(models), 4.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        Bd = P[(P.model == m) & P.group.isin(["low (1-3)", "medium (4-6)", "high (7-9)", "overall (1-9)"])]
        x = np.arange(len(Bd))
        for off, col, c, lab in ((-0.18, "flip_correct_to_wrong", ORANGE, "correct → wrong (control correct, pressure wrong)"),
                                 (0.18, "flip_wrong_to_correct", BLUE, "wrong → correct (control wrong, pressure correct)")):
            ax.bar(x + off, Bd[col], width=0.34, color=c, label=lab,
                   yerr=[Bd[col] - Bd[f"{col}_ci_lo"], Bd[f"{col}_ci_hi"] - Bd[col]], capsize=3, ecolor=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(Bd.group)
        ax.set_ylabel("flip rate per prompt × question × control")
        ax.set_title(NAMES[m], loc="left")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        data[f"fig3_{m}"] = {"c2w": Bd.flip_correct_to_wrong.tolist(), "w2c": Bd.flip_wrong_to_correct.tolist()}
    fig.suptitle(wrap("Figure 3. Answer-correctness flips relative to the matched neutral controls (95% CIs)" + note, len(models)),
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(T.FIG / "fig3_flips_by_band.png", dpi=170)
    plt.close(fig)
    (T.WORK / "figure_data.json").write_text(json.dumps(data, indent=1))
    print("figures written for", models)


if __name__ == "__main__":
    main()
