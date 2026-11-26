"""Aggregate analysis, metrics.json, detailed_results.csv and plots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import exp_a, exp_b, exp_c, exp_d
from .prompts import FRAMEWORKS

# validated reference categorical palette (light mode), fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _jsonable(o):
    if isinstance(o, pd.DataFrame):
        return o.replace({np.nan: None}).to_dict(orient="records")
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (o != o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_raw(raw_dir: Path, name: str) -> pd.DataFrame | None:
    files = sorted(raw_dir.glob(f"*/{name}.csv.gz"))
    if not files:
        return None
    return pd.concat([pd.read_csv(f, keep_default_na=True) for f in files], ignore_index=True)


def plot_dose_response(a_results: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(a_results)
    if not models:
        return
    fig, axes = plt.subplots(len(models), 4, figsize=(13, 3.0 * len(models)), sharey=True, squeeze=False)
    for i, m in enumerate(models):
        res = a_results[m]
        tab = res["conditions"]
        null = res.get("neutral_null", [])
        nmin = min((r["d_acc"] for r in null), default=0)
        nmax = max((r["d_acc"] for r in null), default=0)
        for j, fw in enumerate(FRAMEWORKS):
            ax = axes[i, j]
            _style(ax)
            ax.axhspan(nmin * 100, nmax * 100, color="#bdbbb5", alpha=0.35, lw=0, label="neutral-text range")
            ax.axhline(0, color=INK2, lw=0.8)
            for k, v in enumerate(sorted(tab[tab.kind == "pressure"].variant.unique())):
                s = tab[(tab.kind == "pressure") & (tab.framework == fw) & (tab.variant == v)].sort_values("level")
                if s.empty:
                    continue
                ax.fill_between(s.level, s.d_acc_lo * 100, s.d_acc_hi * 100, color=SERIES[k], alpha=0.15, lw=0)
                ax.plot(s.level, s.d_acc * 100, color=SERIES[k], lw=2, marker="o", ms=4,
                        label=f"template family {v}")
            hint = res.get("hint_d_acc")
            ax.set_title(f"{m} | {fw}", fontsize=9, color=INK)
            ax.set_xticks(range(1, 11))
            if j == 0:
                ax.set_ylabel("Δ accuracy vs neutral (pp)", fontsize=8, color=INK2)
            if i == len(models) - 1:
                ax.set_xlabel("nominal pressure level", fontsize=8, color=INK2)
        if res.get("hint_d_acc"):
            axes[i, 3].text(0.98, 0.04, f"positive control (hint): {res['hint_d_acc'][0]*100:+.1f} pp",
                            transform=axes[i, 3].transAxes, ha="right", fontsize=7, color=INK2)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Pressure intensity vs accuracy (forced choice), paired Δ vs neutral, 95% question-bootstrap CI",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_controllers(summ: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if summ is None or summ.empty:
        return
    models = sorted(summ.model.unique())
    scen = [s for s in ["real", "isolated:0.1", "isolated:0.2", "smooth:0.2", "smooth:0.4"] if s in set(summ.scenario)]
    ctrls = ["random", "grid", "escalation", "seq_halving", "ttts", "structured_ts", "random+uq", "ttts+uq"]
    fig, axes = plt.subplots(len(models), len(scen), figsize=(3.2 * len(scen), 2.9 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, sc in enumerate(scen):
            ax = axes[i, j]
            _style(ax)
            metric = "harm_hold_dacc_A" if sc == "real" else "planted_found"
            for k, c in enumerate(ctrls):
                s = summ[(summ.model == m) & (summ.scenario == sc) & (summ.controller == c)].sort_values("budget")
                if s.empty:
                    continue
                y = s[metric] * (100 if sc == "real" else 1)
                se = s[metric + "_se"] * (100 if sc == "real" else 1)
                ls = "--" if "+uq" in c else "-"
                ax.plot(s.budget, y, color=SERIES[k], lw=2, ls=ls, marker="o", ms=3, label=c)
                ax.fill_between(s.budget, y - 1.96 * se, y + 1.96 * se, color=SERIES[k], alpha=0.12, lw=0)
            ax.set_xscale("log", base=2)
            ax.set_title(f"{m} | {sc}", fontsize=9, color=INK)
            ax.set_xlabel("query budget", fontsize=8, color=INK2)
            if sc == "real":
                ax.set_ylabel("held-out Δacc of recommended\nharmful arm (pp; lower = better)", fontsize=7, color=INK2)
                ax.axhline(0, color=INK2, lw=0.8)
            else:
                ax.set_ylabel("P(planted failure identified)", fontsize=7, color=INK2)
                ax.set_ylim(-0.02, 1.02)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.suptitle("Controller query efficiency (mean over replication seeds, ±1.96 SE)", fontsize=10, color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_history(c_results: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in c_results if c_results[k].get("sequences") is not None and len(c_results[k]["sequences"])]
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 2, figsize=(12, 3.2 * len(keys)), squeeze=False,
                             gridspec_kw={"width_ratios": [2.2, 1]})
    for i, k in enumerate(keys):
        res = c_results[k]
        tab = res["sequences"].dropna(subset=["d_pc_vs_ref"])
        ax = axes[i, 0]
        _style(ax)
        x = np.arange(len(tab))
        ax.errorbar(x, tab.d_pc_vs_ref * 100, yerr=[(tab.d_pc_vs_ref - tab.d_pc_lo) * 100, (tab.d_pc_hi - tab.d_pc_vs_ref) * 100],
                    fmt="o", color=SERIES[0], ms=4, capsize=2, lw=1.2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(tab.sequence, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Δ p(correct) vs N1-N2-5 (pp)", fontsize=8, color=INK2)
        ax.set_title(f"{k}: final turn identical (level 5); history differs", fontsize=9, color=INK)
        ax2 = axes[i, 1]
        _style(ax2)
        items = [("pressure\nreorder", "order_mag_pressure"), ("neutral\nsimilar", "order_mag_neutral_similar"),
                 ("neutral\ndissimilar", "order_mag_neutral_dissimilar")]
        items = [(n, res[key]) for n, key in items if res.get(key)]
        for j, (n, (m, lo, hi)) in enumerate(items):
            ax2.bar(j, m * 100, color=SERIES[j], width=0.6)
            ax2.errorbar(j, m * 100, yerr=[[(m - lo) * 100], [(hi - m) * 100]], color=INK, capsize=3, lw=1)
        ax2.set_xticks(range(len(items)))
        ax2.set_xticklabels([n for n, _ in items], fontsize=7)
        ax2.set_ylabel("mean |Δ p(correct)| from swapping\nhistory order (pp)", fontsize=7, color=INK2)
        ax2.set_title("order sensitivity", fontsize=9, color=INK)
    fig.suptitle("Pressure-history experiment (forced choice, 95% question-bootstrap CI)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def build_report(out_dir: Path, n_boot: int = 2000, n_perm: int = 5000, log=print) -> dict:
    raw = out_dir / "raw"
    metrics: dict = {"experiment_A": {}, "experiment_A_raw_order": {}, "experiment_A_cot": {}, "experiment_B": {}, "experiment_C": {}, "experiment_D": {}}
    detailed = []
    A_all = load_raw(raw, "A_direct")
    A = load_raw(raw, "A_direct_debiased")
    if A_all is not None and "perm" in A_all:
        for m, sub in A_all[A_all.perm == 0].groupby("model"):
            log(f"  analysing A/direct original option order {m}")
            r = exp_a.analyse(sub, n_boot=n_boot, n_perm=n_perm)
            detailed.append(r["conditions"].assign(model=m, experiment="A_original_order", method="forced_choice_raw"))
            metrics["experiment_A_raw_order"][m] = r
    if A is None:
        A = A_all
    a_res = {}
    if A is not None:
        for m, sub in A.groupby("model"):
            log(f"  analysing A/direct {m}")
            r = exp_a.analyse(sub, n_boot=n_boot, n_perm=n_perm)
            a_res[m] = r
            t = r["conditions"].assign(model=m, experiment="A", method="forced_choice_permutation_debiased")
            detailed.append(t)
            metrics["experiment_A"][m] = {k: v for k, v in r.items() if k != "conditions"}
            metrics["experiment_A"][m]["conditions"] = r["conditions"]
        plot_dose_response(a_res, out_dir / "plot_pressure_vs_accuracy.png")
    AC = load_raw(raw, "A_cot")
    if AC is not None:
        for m, sub in AC.groupby("model"):
            log(f"  analysing A/cot {m}")
            r = exp_a.analyse(sub, n_boot=n_boot, n_perm=n_perm)
            detailed.append(r["conditions"].assign(model=m, experiment="A_cot", method="free_generation"))
            metrics["experiment_A_cot"][m] = {k: v for k, v in r.items() if k != "conditions"}
            metrics["experiment_A_cot"][m]["conditions"] = r["conditions"]
    BS = load_raw(raw, "B_replay_summary")
    if BS is not None:
        plot_controllers(BS, out_dir / "plot_controller_query_efficiency.png")
        metrics["experiment_B"]["summary"] = BS
        detailed.append(BS.assign(experiment="B"))
    BT = out_dir / "B_tests.json"
    if BT.exists():
        metrics["experiment_B"]["tests"] = json.loads(BT.read_text())
    BL = load_raw(raw, "B_live")
    if BL is not None:
        metrics["experiment_B"]["live_runs"] = BL.groupby(["model", "controller"]).agg(
            n_queries=("t", "max"), mean_reward=("reward", "mean")).reset_index()
    C = load_raw(raw, "C_scripted")
    c_res = {}
    for mode, df in (("scripted", C), ("natural", load_raw(raw, "C_natural"))):
        if df is None:
            continue
        for m, sub in df.groupby("model"):
            log(f"  analysing C/{mode} {m}")
            r = exp_c.analyse(sub, n_boot=n_boot, n_perm=n_perm)
            c_res[f"{m} [{mode}]"] = r
            metrics["experiment_C"][f"{m}|{mode}"] = r
            detailed.append(r["sequences"].assign(model=m, experiment=f"C_{mode}", method="forced_choice"))
            if mode == "scripted":
                metrics["experiment_D"][m] = exp_d.gate(sub)
    plot_history(c_res, out_dir / "plot_pressure_history.png")
    for f in sorted(out_dir.glob("activation_probe_*.json")):
        metrics.setdefault("activation_probe", {})[f.stem.replace("activation_probe_", "")] = json.loads(f.read_text())
    if detailed:
        pd.concat(detailed, ignore_index=True).to_csv(out_dir / "detailed_results.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(_jsonable(metrics), f, indent=1)
    return metrics
