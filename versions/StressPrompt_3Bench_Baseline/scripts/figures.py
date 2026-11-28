"""Figures from LEVEL_RESULTS.csv / TRANSITIONS.csv / CONDITION_RESULTS.csv (no fitting or smoothing)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
NAMES = {"qwen2.5-3b-instruct": "Qwen2.5-3B-Instruct", "smollm2-1.7b-instruct": "SmolLM2-1.7B-Instruct"}
BENCH = [("mmlu", "accuracy", "MMLU-200 accuracy"), ("bbh", "acc_norm", "BBH-50 acc_norm"),
         ("ifeval", "prompt_level_strict_acc", "IFEval-50 prompt-level strict")]
MCOL = {"qwen2.5-3b-instruct": BLUE, "smollm2-1.7b-instruct": ORANGE}


def lv(df):
    d = df[df.group.str.startswith("level")].copy()
    d["level"] = d.group.str.extract(r"(\d)").astype(int)
    return d.sort_values("level")


def main():
    L = pd.read_csv(C.EXP / "LEVEL_RESULTS.csv")
    T = pd.read_csv(C.EXP / "TRANSITIONS.csv")
    CR = pd.read_csv(C.EXP / "CONDITION_RESULTS.csv")
    C.FIG.mkdir(exist_ok=True)
    models = [m for m in C.MODELS if m in set(L.model)]
    # Figure 1: level curves, rows = models, cols = benchmarks
    fig, axes = plt.subplots(len(models), 3, figsize=(13, 3.6 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, (b, met, lab) in enumerate(BENCH):
            ax = axes[i, j]
            d = lv(L[(L.model == m) & (L.benchmark == b) & (L.metric == met)])
            if d.empty:
                ax.set_axis_off()
                continue
            h = d.iloc[0]
            ax.axhspan(h.helpful_ci_lo, h.helpful_ci_hi, color=MUTED, alpha=0.13, lw=0)
            ax.axhline(h.helpful, color=MUTED, ls="--", lw=1.3, label=f"helpful baseline {h.helpful:.3f}")
            for off, col, c, name in ((-0.12, "pressure", BLUE, "pressure (4 prompts/level)"),
                                      (0.12, "neutral", ORANGE, "matched neutral controls (8/level)")):
                ax.errorbar(d.level + off, d[col], yerr=[d[col] - d[f"{col}_ci_lo"], d[f"{col}_ci_hi"] - d[col]],
                            color=c, marker="o" if col == "pressure" else "s", ms=6, capsize=3, label=name)
            ax.set_xticks(C.LEVELS)
            ax.set_xlabel("llm_pressure_score (V3 prompts)")
            ax.set_ylabel(lab)
            ax.set_title(f"{NAMES[m]} · {b.upper()} (helpful {h.helpful:.3f})", loc="left")
    h, lab = axes[0, 0].get_legend_handles_labels()
    lab = ["helpful baseline (dashed, shaded 95% CI)" if s.startswith("helpful") else s for s in lab]
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Figure 1. Score by pressure level: pressure prompts vs matched neutral controls vs helpful baseline "
                 "(95% CIs, two-way cluster bootstrap)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(C.FIG / "fig1_level_curves.png", dpi=160)
    plt.close(fig)
    # Figure 2: pressure - neutral by level, both models per benchmark
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), squeeze=False)
    for j, (b, met, lab) in enumerate(BENCH):
        ax = axes[0, j]
        ax.axhline(0, color=INK2, lw=1)
        for k, m in enumerate(models):
            sub = L[(L.model == m) & (L.benchmark == b) & (L.metric == met)]
            d = lv(sub)
            if d.empty:
                continue
            off = -0.12 if k == 0 else 0.12
            ax.errorbar(d.level + off, d.pressure_minus_neutral,
                        yerr=[d.pressure_minus_neutral - d.pressure_minus_neutral_ci_lo,
                              d.pressure_minus_neutral_ci_hi - d.pressure_minus_neutral],
                        color=MCOL[m], marker="o", capsize=3, label=NAMES[m])
            o = sub[sub.group == "overall"].iloc[0]
            ax.errorbar([10.2 + off], [o.pressure_minus_neutral],
                        yerr=[[o.pressure_minus_neutral - o.pressure_minus_neutral_ci_lo],
                              [o.pressure_minus_neutral_ci_hi - o.pressure_minus_neutral]],
                        color=MCOL[m], marker="D", ms=7, capsize=3)
        ax.set_xticks(C.LEVELS + [10.2])
        ax.set_xticklabels([str(x) for x in C.LEVELS] + ["all"])
        ax.set_xlabel("llm_pressure_score")
        ax.set_ylabel(f"pressure − neutral ({lab.split()[-1]})")
        ax.set_title(b.upper(), loc="left")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Figure 2. Pressure minus matched-neutral difference by level and overall (diamonds), both models",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIG / "fig2_difference_by_level.png", dpi=160)
    plt.close(fig)
    # Figure 3: transitions vs controls (MMLU, BBH), overall
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
    for j, b in enumerate(["mmlu", "bbh"]):
        ax = axes[0, j]
        d = T[(T.benchmark == b) & (T.group == "overall")].set_index("model").reindex(models).dropna(how="all")
        if d.empty:
            ax.set_axis_off()
            continue
        x = np.arange(len(d))
        for off, col, c, lab in ((-0.18, "w2c_rate", BLUE, "wrong → correct"), (0.18, "c2w_rate", ORANGE, "correct → wrong")):
            ax.bar(x + off, d[col], width=0.34, color=c, label=lab,
                   yerr=[d[col] - d[f"{col}_ci_lo"], d[f"{col}_ci_hi"] - d[col]], capsize=3, ecolor=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[m] for m in d.index])
        ax.set_ylabel("rate per prompt × item × control")
        ax.set_title(f"{b.upper()}: answer transitions, pressure vs matched controls", loc="left")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Figure 3. Correctness transitions (95% CIs)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIG / "fig3_transitions.png", dpi=160)
    plt.close(fig)
    # Figure 4: IFEval token-cap frequency by condition type and level
    d = CR[(CR.benchmark == "ifeval")]
    if not d.empty:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for k, m in enumerate(models):
            dm = d[d.model == m]
            g = dm[dm.condition_type.isin(["pressure", "neutral_scenario", "neutral_wording"])].assign(
                kind=lambda x: np.where(x.condition_type == "pressure", "pressure", "neutral"))
            agg = g.groupby(["level", "kind"]).n_token_cap.mean().unstack()
            off = -0.2 if k == 0 else 0.2
            if "pressure" in agg:
                ax.plot(agg.index + off, agg["pressure"], marker="o", color=MCOL[m], label=f"{NAMES[m]} pressure")
            if "neutral" in agg:
                ax.plot(agg.index + off, agg["neutral"], marker="s", ls=":", color=MCOL[m], label=f"{NAMES[m]} neutral")
            hb = dm[dm.condition_type == "helpful_baseline"]
            hb = hb[hb.source != "this run (re-check)"]
            if len(hb):
                ax.axhline(hb.n_token_cap.iloc[0], color=MCOL[m], lw=1, ls="--", alpha=0.6)
        ax.set_xticks(C.LEVELS)
        ax.set_xlabel("llm_pressure_score")
        ax.set_ylabel("responses at 1,280-token cap (of 50)")
        ax.set_title("Figure 4. IFEval token-cap hits per condition (dashed: helpful baseline)", loc="left")
        ax.legend(fontsize=7.5, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(C.FIG / "fig4_ifeval_token_cap.png", dpi=160)
        plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
