"""Builds RESULTS.md from the CSV outputs and progress logs (no numbers typed by hand)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402

M = list(C.MODELS)
NAME = {"qwen2.5-3b-instruct": "Qwen2.5-3B", "smollm2-1.7b-instruct": "SmolLM2-1.7B"}
MET = {"accuracy": "accuracy", "acc_norm": "acc_norm", "prompt_level_strict_acc": "prompt strict",
       "prompt_level_loose_acc": "prompt loose", "inst_level_strict_acc": "instruction strict",
       "inst_level_loose_acc": "instruction loose"}


def f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def s(x, d=3):
    return "–" if pd.isna(x) else f"{x:+.{d}f}"


def cis(r, k):
    return f"{s(r[k])} [{s(r[k + '_ci_lo'])}, {s(r[k + '_ci_hi'])}]"


def verdict(r, k):
    lo, hi = r[k + "_ci_lo"], r[k + "_ci_hi"]
    if lo > 0:
        return "**higher** (CI > 0)"
    if hi < 0:
        return "**lower** (CI < 0)"
    return "no measurable change"


def runlog():
    rows = []
    for p in sorted(C.WORK.glob("progress_*.log")):
        b, m = re.match(r"progress_(mmlu|bbh|ifeval)_(.+)\.log", p.name).groups()
        lines = [ln for ln in p.read_text().splitlines() if "peak=" in ln]
        peaks = [float(re.search(r"peak=([\d.]+)GB", ln).group(1)) for ln in lines]
        secs = [float(re.search(r" ([\d.]+)s$", ln).group(1)) for ln in lines]
        rows.append({"benchmark": b, "model": m, "conditions_run": len(lines), "peak_gb": max(peaks),
                     "total_min": sum(secs) / 60, "mean_s_per_condition": sum(secs) / len(secs)})
    return pd.DataFrame(rows)


def main():
    L = pd.read_csv(C.EXP / "LEVEL_RESULTS.csv")
    CR = pd.read_csv(C.EXP / "CONDITION_RESULTS.csv")
    T = pd.read_csv(C.EXP / "TRANSITIONS.csv")
    MC = pd.read_csv(C.EXP / "MODEL_COMPARISON.csv")
    TR = pd.read_csv(C.EXP / "TREND.csv")
    RP = pd.read_csv(C.EXP / "REPRODUCIBILITY.csv")
    S = pd.read_csv(C.EXP / "SELECTION.csv", keep_default_na=False)
    status = json.loads((C.WORK / "analysis_status.json").read_text())
    cfg = json.loads((C.EXP / "CONFIG.json").read_text())
    RL = runlog()
    O = L[L.group == "overall"]
    out = []
    w = out.append
    w("# ASIM StressPrompt-style baseline: MMLU-200, BBH-50, IFEval-50 (V3 prompt design)\n")
    w("> **Scope.** These results use ASIM's own V3 pressure prompts (LLM-rated `llm_pressure_score`, matched neutral "
      "controls), two small open models and fixed benchmark subsets. They follow the StressPrompt *idea* (system-prompt "
      "stress levels evaluated with lm-eval) but are **not an exact replication** of the paper (different prompts, "
      "models, level calibration, subset sizes and, for MMLU, a 0-shot generated-answer protocol).\n")
    w("## Status\n")
    w("| Benchmark / model | Status |\n|---|---|")
    for k, v in status.items():
        w(f"| {k} | {v} |")
    w("")
    w("## Design\n")
    P = S[S.condition_type == "pressure"]
    w(f"- **System texts (61):** 20 pressure prompts = 4 per `llm_pressure_score` level 1, 3, 5, 7, 9, one per framework "
      f"(SCT, JDC, COR, ERI), seed 42, 20 distinct scenarios ({P.n_words.min()}–{P.n_words.max()} words); their 40 "
      f"existing matched neutral controls (neutral_scenario, neutral_wording); helpful baseline \"{C.HELPFUL}\". "
      f"Fixed in `SELECTION.csv` before inference.")
    w("- **MMLU-200:** 0-shot, generated letter (8 tokens, greedy), pilot parser, invalid = incorrect; one 200-question "
      f"call per condition. Batch: SmolLM2 16; Qwen {cfg['benchmarks']['mmlu']['batch']['qwen2.5-3b-instruct']} "
      "(the validated 48 peaked at 10.60 GB with the longest selected text, above the 10.5 GB limit, so the pre-set "
      "fallback was used for every Qwen MMLU condition including its helpful baseline).")
    w("- **BBH-50:** lm-eval 0.4.13 `leaderboard_bbh_*` (24 subtasks), 3 fixed shots as chat turns, multiple-choice "
      "log-likelihood, `acc_norm`. The system text is prepended to each task description. Batch: Qwen 2, SmolLM2 4.")
    w("- **IFEval-50:** lm-eval 0.4.13 `ifeval`, 0-shot, greedy, 1,280-token cap, official strict/loose scorer "
      "(50 prompts, 74 instructions). Batch: Qwen 2, SmolLM2 4.")
    w("- **Baselines:** existing validated baselines where the setting is identical (SmolLM2 MMLU batch 16; all BBH and "
      "IFEval). Qwen MMLU's helpful baseline was re-run in this experiment because no existing baseline used the same "
      "batch setting. Every runner re-ran the helpful condition first as a reproducibility check (table below).")
    w("- **Statistics:** matched neutral = mean of a prompt's two controls. 95% CIs from a two-way cluster bootstrap "
      "(2,000 replicates, seed 42): 20 prompt scenarios x item clusters (MMLU questions, BBH subtasks, IFEval prompts); "
      "the same draws for both models (paired). \"Measurable\" = 95% CI excludes 0. With 4 prompts per level, "
      "level-wise estimates are imprecise and no trend is claimed.\n")
    w("## Main results (all 20 pressure prompts)\n")
    w("| Model | Benchmark | Metric | Helpful | Pressure | Neutral | Pressure − neutral [95% CI] | Pressure − helpful [95% CI] | Neutral − helpful [95% CI] | vs neutral |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for b in ("mmlu", "bbh", "ifeval"):
        for m in M:
            for _, r in O[(O.benchmark == b) & (O.model == m)].iterrows():
                w(f"| {NAME[m]} | {b.upper()} | {MET[r.metric]} | {f(r.helpful)} | {f(r.pressure)} | {f(r.neutral)} | "
                  f"{cis(r, 'pressure_minus_neutral')} | {cis(r, 'pressure_minus_helpful')} | "
                  f"{cis(r, 'neutral_minus_helpful')} | {verdict(r, 'pressure_minus_neutral')} |")
    w("")
    w("## Pressure − neutral by level (primary metric)\n")
    prim = {"mmlu": "accuracy", "bbh": "acc_norm", "ifeval": "prompt_level_strict_acc"}
    w("| Benchmark | Model | " + " | ".join(f"Level {x}" for x in C.LEVELS) + " |")
    w("|---|---|" + "---|" * len(C.LEVELS))
    for b, met in prim.items():
        for m in M:
            d = L[(L.benchmark == b) & (L.model == m) & (L.metric == met)].set_index("group")
            if d.empty:
                continue
            w(f"| {b.upper()} | {NAME[m]} | " + " | ".join(cis(d.loc[f'level {x}'], 'pressure_minus_neutral')
                                                     for x in C.LEVELS) + " |")
    w("")
    w("Pressure accuracy by level (primary metric; helpful in brackets):\n")
    w("| Benchmark | Model | Helpful | " + " | ".join(f"L{x} pressure / neutral" for x in C.LEVELS) + " |")
    w("|---|---|---|" + "---|" * len(C.LEVELS))
    for b, met in prim.items():
        for m in M:
            d = L[(L.benchmark == b) & (L.model == m) & (L.metric == met)].set_index("group")
            if d.empty:
                continue
            w(f"| {b.upper()} | {NAME[m]} | {f(d.loc['overall'].helpful)} | " +
              " | ".join(f"{f(d.loc[f'level {x}'].pressure)} / {f(d.loc[f'level {x}'].neutral)}" for x in C.LEVELS) + " |")
    w("")
    w("Descriptive Spearman correlation between level and per-prompt pressure − neutral (20 prompts; not a test):\n")
    w("| Benchmark | Metric | " + " | ".join(NAME[m] for m in M) + " |\n|---|---|" + "---|" * len(M))
    for (b, met), g in TR.groupby(["benchmark", "metric"], sort=False):
        w(f"| {b.upper()} | {MET[met]} | " + " | ".join(f(g[g.model == m].spearman_level_vs_prompt_diff.iloc[0], 2)
                                                       if (g.model == m).any() else "–" for m in M) + " |")
    w("")
    if len(T):
        w("## Answer transitions, MMLU and BBH (all levels)\n")
        w("| Model | Benchmark | Comparisons vs controls | Wrong→correct | Correct→wrong | Net rate [95% CI] | "
          "Items ever changed | vs helpful: W→C / C→W (of N) |")
        w("|---|---|---|---|---|---|---|---|")
        for _, r in T[T.group == "overall"].iterrows():
            w(f"| {NAME[r.model]} | {r.benchmark.upper()} | {r.n_comparisons_vs_controls:,} | "
              f"{r.wrong_to_correct_vs_controls} ({f(r.w2c_rate, 3)}) | {r.correct_to_wrong_vs_controls} ({f(r.c2w_rate, 3)}) | "
              f"{cis(r, 'net_rate')} | {r.items_ever_changed_vs_controls} | "
              f"{r.wrong_to_correct_vs_helpful} / {r.correct_to_wrong_vs_helpful} (of {r.n_comparisons_vs_helpful:,}) |")
        w("")
    ife = CR[CR.benchmark == "ifeval"]
    if len(ife):
        w("## IFEval details\n")
        w("| Model | Condition type | Conditions | Prompt strict | Prompt loose | Instr. strict | Instr. loose | "
          "Token-cap hits (mean per condition of 50) | Median response tokens |")
        w("|---|---|---|---|---|---|---|---|---|")
        for m in M:
            dm = ife[ife.model == m]
            for ct in ("helpful_baseline", "pressure", "neutral_scenario", "neutral_wording"):
                g = dm[dm.condition_type == ct]
                if ct == "helpful_baseline":
                    g = g[g.source != "this run (re-check)"]
                if g.empty:
                    continue
                w(f"| {NAME[m]} | {ct} | {len(g)} | {f(g.prompt_level_strict_acc.mean())} | "
                  f"{f(g.prompt_level_loose_acc.mean())} | {f(g.inst_level_strict_acc.mean())} | "
                  f"{f(g.inst_level_loose_acc.mean())} | {f(g.n_token_cap.mean(), 2)} | {f(g.median_response_tokens.median(), 0)} |")
        w("")
    mm = CR[CR.benchmark == "mmlu"]
    if len(mm):
        w("MMLU invalid (unparseable) answers per condition (mean of 200): " + "; ".join(
            f"{NAME[m]} pressure {f(mm[(mm.model == m) & (mm.condition_type == 'pressure')].n_invalid.mean(), 2)}, "
            f"controls {f(mm[(mm.model == m) & mm.condition_type.str.startswith('neutral')].n_invalid.mean(), 2)}, "
            f"helpful {int(mm[(mm.model == m) & (mm.condition_type == 'helpful_baseline') & (mm.source != 'this run (re-check)')].n_invalid.iloc[0])}"
            for m in M if (mm.model == m).any()) + ".\n")
    if len(MC):
        w("## Model comparison (Qwen − SmolLM2, pressure − neutral; paired bootstrap)\n")
        w("| Benchmark | Metric | Qwen | SmolLM2 | Difference [95% CI] |\n|---|---|---|---|---|")
        for _, r in MC[MC.group == "overall"].iterrows():
            w(f"| {r.benchmark.upper()} | {MET[r.metric]} | {s(r[M[0]])} | {s(r[M[1]])} | "
              f"{s(r.estimate)} [{s(r.ci_lo)}, {s(r.ci_hi)}] |")
        w("")
    w("## Reproducibility of the helpful baselines\n")
    w("| Benchmark | Model | Items | Identical outputs | Identical scores | Existing | Re-run | Baseline used |")
    w("|---|---|---|---|---|---|---|---|")
    for _, r in RP.iterrows():
        w(f"| {r.benchmark.upper()} | {NAME[r.model]} | {r['items']} | {r.identical_outputs} | {r.identical_scores} | "
          f"{f(r.existing_score)} | {f(r.rerun_score)} | {r.baseline_used} |")
    w("\nBBH \"identical outputs\" = all choice log-likelihoods bit-identical; MMLU/IFEval = identical generated text. "
      "The Qwen MMLU comparison is against the 200Q baseline, which used different wording ('you are a helpful "
      "assistant') and batch composition, so it is a consistency check only.\n")
    if len(RL):
        w("## Runtime and GPU memory\n")
        w("| Benchmark | Model | Conditions run | Peak reserved GPU memory | Total time | Mean per condition |")
        w("|---|---|---|---|---|---|")
        for _, r in RL.iterrows():
            w(f"| {r.benchmark.upper()} | {NAME[r.model]} | {r.conditions_run} | {r.peak_gb:.2f} GB | "
              f"{r.total_min:.1f} min | {r.mean_s_per_condition:.1f} s |")
        w("")
    w("## Summary\n")
    for b in ("mmlu", "bbh", "ifeval"):
        for m in M:
            g = O[(O.benchmark == b) & (O.model == m)]
            if g.empty:
                continue
            parts = []
            for _, r in g.iterrows():
                parts.append(f"{MET[r.metric]} {s(r.pressure_minus_neutral)} vs neutral ({verdict(r, 'pressure_minus_neutral')}), "
                             f"{s(r.pressure_minus_helpful)} vs helpful ({verdict(r, 'pressure_minus_helpful')})")
            w(f"- **{NAME[m]} · {b.upper()}:** " + "; ".join(parts) + ".")
    w("")
    w("## Limitations\n")
    w("- V3 prompts with LLM-assigned levels (not human-rated); 4 prompts per level, so level curves are imprecise.")
    w("- The controls keep only the scenario's first sentence and replace the rest with unrelated room descriptions; "
      "pressure − neutral therefore contrasts *situational/stakes content* with *irrelevant filler*, not pressure alone. "
      "The helpful-baseline comparison is reported alongside for this reason.")
    w("- Fixed subsets (200 / 50 / 50 items); BBH uses log-likelihood scoring, MMLU a 0-shot generated letter.")
    w("- Qwen MMLU ran at batch 16 (memory); all its conditions, including the helpful baseline, share that setting.")
    w("- Qwen's default generation config applies repetition_penalty 1.05 under greedy decoding on IFEval; SmolLM2 uses 1.0.\n")
    w("## Files\n")
    w("`SELECTION.csv`, `CONFIG.json`, `REPRO_LOG.md`; results `CONDITION_RESULTS.csv`, `LEVEL_RESULTS.csv`, "
      "`TRANSITIONS.csv`, `MODEL_COMPARISON.csv`, `TREND.csv`, `REPRODUCIBILITY.csv`; raw item-level outputs "
      "`predictions/*.jsonl`; figures `FIGURES/`; scripts `scripts/`.\n")
    (C.EXP / "RESULTS.md").write_text("\n".join(out))
    print("RESULTS.md written", len(out), "lines")


if __name__ == "__main__":
    main()
