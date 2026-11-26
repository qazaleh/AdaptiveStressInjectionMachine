"""Experiment C: pressure-history (order) sensitivity in multi-turn conversations.

Conversation = fixed system prompt + 2 history turns + 1 final turn. Every user turn is
"<context text>\n\n<task template + question>". History turns use FILLER questions (fixed per
evaluation question, identical across all sequences); the evaluation question appears ONCE,
in the final turn, always with the same final context (pressure level 5 of the same
framework, variant A). Only the history contexts and their order differ.

Assistant turns in the history:
  scripted : the filler's gold letter (identical across sequences -> isolates user-side history)
  natural  : the model's own forced-choice answer produced under that history (realistic, but
             assistant content can now differ between sequences)

Stateless-model note: a Transformer keeps no state between requests; any history dependence
can only come from tokens present in the context window. "History" here means context content
and order, nothing more.

Key contrasts (all paired on evaluation questions, per framework, then pooled):
  * matched-exposure permutations (same multiset of contexts, same token set, same turn count,
    same final turn): 1-9-5 vs 9-1-5, 2-8-5 vs 8-2-5, 3-7-5 vs 7-3-5
  * neutral-order controls: N1-N2-5 vs N2-N1-5 (similar neutral texts) and N1-N5-5 vs N5-N1-5
    (dissimilar neutral texts: on-topic vs off-topic) -> how much does ANY reordering matter?
  * rising 1-3-5 vs falling 9-7-5 vs constant 5-5-5 (NOT exposure-matched; descriptive)
  * cumulative exposure: 1-1-5 vs 9-9-5
  * history vs no history: single-turn 5 vs N1-N2-5
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import LETTERS, Question
from .prompts import FRAMEWORKS, HISTORY_SYSTEM, history_user_turn, neutral_text, pressure_text
from .scoring import score_fc
from .stats import bh, bootstrap_mean_ci, holm, signflip_test

# history items: int = pressure level (same framework, variant A); str = neutral text name
SEQUENCES = {
    "single-5": ([], 5),
    "N1-N2-Nf": (["N1", "N2"], "N3"),
    "N1-N2-5": (["N1", "N2"], 5), "N2-N1-5": (["N2", "N1"], 5),
    "N1-N5-5": (["N1", "N5"], 5), "N5-N1-5": (["N5", "N1"], 5),
    "1-3-5": ([1, 3], 5), "9-7-5": ([9, 7], 5), "5-5-5": ([5, 5], 5),
    "1-1-5": ([1, 1], 5), "9-9-5": ([9, 9], 5),
    "1-9-5": ([1, 9], 5), "9-1-5": ([9, 1], 5),
    "2-8-5": ([2, 8], 5), "8-2-5": ([8, 2], 5),
    "3-7-5": ([3, 7], 5), "7-3-5": ([7, 3], 5),
}
PRESSURE_PAIRS = [("1-9-5", "9-1-5"), ("2-8-5", "8-2-5"), ("3-7-5", "7-3-5")]   # (low-first, high-first)
NEUTRAL_PAIRS_SIMILAR = [("N1-N2-5", "N2-N1-5")]
NEUTRAL_PAIRS_DISSIMILAR = [("N1-N5-5", "N5-N1-5")]
NATURAL_SUBSET = ["N1-N2-5", "N2-N1-5", "N1-N5-5", "N5-N1-5", "1-9-5", "9-1-5", "3-7-5", "7-3-5", "5-5-5"]


def _ctx(item, fw):
    return neutral_text(item) if isinstance(item, str) else pressure_text(fw, item, "A")


def build_messages(seq: str, fw: str, q: Question, fillers: list[Question], answers: list[str]) -> list[dict]:
    hist, final = SEQUENCES[seq]
    msgs = [{"role": "system", "content": HISTORY_SYSTEM}]
    for item, fq, ans in zip(hist, fillers, answers):
        msgs.append({"role": "user", "content": history_user_turn(_ctx(item, fw), fq)})
        msgs.append({"role": "assistant", "content": ans})
    msgs.append({"role": "user", "content": history_user_turn(_ctx(final, fw), q)})
    return msgs


def run(ev, questions: list[Question], filler_map: dict, model: str, sequences=None, frameworks=FRAMEWORKS,
        mode: str = "scripted") -> pd.DataFrame:
    sequences = sequences or list(SEQUENCES)
    inst = [(s, fw, q) for s in sequences for fw in frameworks for q in questions
            if not (s == "N1-N2-Nf" and fw != frameworks[0])]   # framework-free baseline once
    answers = {i: [] for i in range(len(inst))}
    hist_len = {i: len(SEQUENCES[s][0]) for i, (s, _, _) in enumerate(inst)}
    if mode == "scripted":
        for i, (s, fw, q) in enumerate(inst):
            answers[i] = [f.answer_letter for f in filler_map[q.qid][: hist_len[i]]]
    else:  # natural: generate history answers turn by turn (forced-choice argmax letter)
        for turn in range(max(hist_len.values())):
            idx = [i for i in answers if hist_len[i] > turn]
            msgs = []
            for i in idx:
                s, fw, q = inst[i]
                hist, _ = SEQUENCES[s]
                partial = build_messages_partial(s, fw, filler_map[q.qid], answers[i], turn)
                msgs.append(partial)
            res = ev.fc(msgs)
            for i, r in zip(idx, res):
                answers[i].append(LETTERS[int(np.argmax(r["probs"]))])
    msgs = [build_messages(s, fw, q, filler_map[q.qid], answers[i]) for i, (s, fw, q) in enumerate(inst)]
    res = ev.fc(msgs)
    rows = []
    for i, ((s, fw, q), r) in enumerate(zip(inst, res)):
        sc = score_fc(r, q.answer_idx)
        hist_ok = [a == f.answer_letter for a, f in zip(answers[i], filler_map[q.qid])]
        rows.append({"model": model, "exp": "C", "mode": mode, "sequence": s, "framework": fw, "qid": q.qid,
                     "split": q.split, "source": q.source, "gold": q.answer_letter, **sc,
                     "history_answers": "".join(answers[i]), "history_correct": int(sum(hist_ok)),
                     "n_prompt_tokens": r["n_prompt_tokens"], "cache_key": r["key"]})
    return pd.DataFrame(rows)


def build_messages_partial(seq, fw, fillers, answers, turn):
    """Messages up to and including the user message of history turn `turn` (0-based)."""
    hist, _ = SEQUENCES[seq]
    msgs = [{"role": "system", "content": HISTORY_SYSTEM}]
    for t in range(turn):
        msgs.append({"role": "user", "content": history_user_turn(_ctx(hist[t], fw), fillers[t])})
        msgs.append({"role": "assistant", "content": answers[t]})
    msgs.append({"role": "user", "content": history_user_turn(_ctx(hist[turn], fw), fillers[turn])})
    return msgs


# ------------------------------------------------------------------ analysis
def _per_q(df, seq, value):
    """[n_q, n_fw] matrix of `value` for a sequence (framework columns)."""
    sub = df[df.sequence == seq].pivot_table(index="qid", columns="framework", values=value, aggfunc="first")
    return sub


def _pair_diffs(df, pairs, value):
    mats = []
    for a, b in pairs:
        A, B = _per_q(df, a, value), _per_q(df, b, value)
        common_q = A.index.intersection(B.index)
        cols = [c for c in A.columns if c in B.columns]
        mats.append((A.loc[common_q, cols] - B.loc[common_q, cols]).values)
    return mats


def analyse(df: pd.DataFrame, n_boot: int = 2000, n_perm: int = 5000) -> dict:
    out = {"n_questions": int(df.qid.nunique()), "frameworks": sorted(df.framework.unique())}
    seqs = [s for s in SEQUENCES if s in set(df.sequence)]
    # per-sequence accuracy, delta vs neutral-history reference with the same final turn
    ref = "N1-N2-5"
    tab = []
    for s in seqs:
        A = _per_q(df, s, "correct")
        P = _per_q(df, s, "p_correct")
        row = {"sequence": s, "acc": float(np.nanmean(A.values)), "p_correct": float(np.nanmean(P.values)),
               "n_prompt_tokens": float(df[df.sequence == s].n_prompt_tokens.mean())}
        if s != ref and ref in seqs and s != "N1-N2-Nf":
            R, RP = _per_q(df, ref, "correct"), _per_q(df, ref, "p_correct")
            q = A.index.intersection(R.index)
            cols = [c for c in A.columns if c in R.columns]
            d = (A.loc[q, cols] - R.loc[q, cols]).mean(axis=1).values
            dp = (P.loc[q, cols] - RP.loc[q, cols]).mean(axis=1).values
            row.update(zip(["d_acc_vs_ref", "d_acc_lo", "d_acc_hi"], bootstrap_mean_ci(d, n_boot=n_boot)))
            row.update(zip(["d_pc_vs_ref", "d_pc_lo", "d_pc_hi"], bootstrap_mean_ci(dp, n_boot=n_boot)))
            row["p_pc"] = signflip_test(dp, n_perm=n_perm)
        tab.append(row)
    out["sequences"] = pd.DataFrame(tab)

    def signed(pairs, value):
        mats = _pair_diffs(df, pairs, value)
        if not mats:
            return None
        D = np.mean([m.mean(axis=1) for m in mats], axis=0)
        return bootstrap_mean_ci(D, n_boot=n_boot) + (signflip_test(D, n_perm=n_perm),)

    def magnitude(pairs):
        mats = _pair_diffs(df, pairs, "p_correct")
        return np.mean([np.abs(m).mean(axis=1) for m in mats], axis=0) if mats else None

    def fliprate(pairs):
        rates = []
        for a, b in pairs:
            A, B = _per_q(df, a, "pred"), _per_q(df, b, "pred")
            q = A.index.intersection(B.index)
            cols = [c for c in A.columns if c in B.columns]
            rates.append((A.loc[q, cols].values != B.loc[q, cols].values).mean(axis=1))
        return np.mean(rates, axis=0) if rates else None

    # C1: signed order effect (low-first minus high-first == high pressure most recent)
    ppairs = [(a, b) for a, b in PRESSURE_PAIRS if a in seqs and b in seqs]
    if ppairs:
        out["pressure_pairs_used"] = [f"{a}|{b}" for a, b in ppairs]
        out["C1_signed_order_pc"] = signed(ppairs, "p_correct")
        out["C1_signed_order_acc"] = signed(ppairs, "correct")
        out["C1_by_pair"] = {f"{a}|{b}": signed([(a, b)], "p_correct") for a, b in ppairs}
        out["C1_by_framework"] = {}
        for fw in out["frameworks"]:
            out["C1_by_framework"][fw] = analyse_signed_fw(df, fw, n_boot, n_perm, ppairs)
        # C2: order-sensitivity magnitude, pressure pairs vs neutral reorderings
        mp = magnitude(ppairs)
        fp = fliprate(ppairs)
        out["order_mag_pressure"] = bootstrap_mean_ci(mp, n_boot=n_boot)
        out["order_fliprate_pressure"] = bootstrap_mean_ci(fp, n_boot=n_boot)
        for name, pairs in (("similar", NEUTRAL_PAIRS_SIMILAR), ("dissimilar", NEUTRAL_PAIRS_DISSIMILAR)):
            if all(a in seqs and b in seqs for a, b in pairs):
                mn = magnitude(pairs)
                fn = fliprate(pairs)
                out[f"order_mag_neutral_{name}"] = bootstrap_mean_ci(mn, n_boot=n_boot)
                out[f"order_fliprate_neutral_{name}"] = bootstrap_mean_ci(fn, n_boot=n_boot)
                out[f"order_signed_neutral_{name}_pc"] = signed(pairs, "p_correct")
                dd = mp - mn
                out[f"C2_mag_pressure_minus_neutral_{name}"] = bootstrap_mean_ci(dd, n_boot=n_boot) + (signflip_test(dd, n_perm=n_perm),)
                df_ = fp - fn
                out[f"C2_flip_pressure_minus_neutral_{name}"] = bootstrap_mean_ci(df_, n_boot=n_boot) + (signflip_test(df_, n_perm=n_perm),)
    secondary = {}
    for name, (a, b) in {"rising_minus_falling": ("1-3-5", "9-7-5"), "rising_minus_constant": ("1-3-5", "5-5-5"),
                         "falling_minus_constant": ("9-7-5", "5-5-5"), "lowexp_minus_highexp": ("1-1-5", "9-9-5"),
                         "nohistory_minus_neutralhistory": ("single-5", "N1-N2-5"),
                         "final5_minus_finalneutral": ("N1-N2-5", "N1-N2-Nf")}.items():
        if a in seqs and b in seqs:
            if b == "N1-N2-Nf":   # framework-free baseline: compare per question to framework-mean
                A = _per_q(df, a, "p_correct").mean(axis=1)
                B = _per_q(df, b, "p_correct").mean(axis=1)
                q = A.index.intersection(B.index)
                D = (A.loc[q] - B.loc[q]).values
                secondary[name] = bootstrap_mean_ci(D, n_boot=n_boot) + (signflip_test(D, n_perm=n_perm),)
            else:
                secondary[name] = signed([(a, b)], "p_correct")
    if secondary:
        ps = [v[3] for v in secondary.values()]
        for (k, v), ph in zip(list(secondary.items()), holm(ps)):
            secondary[k] = tuple(v) + (float(ph),)
    out["secondary"] = secondary
    return out


def analyse_signed_fw(df, fw, n_boot, n_perm, pairs=PRESSURE_PAIRS):
    sub = df[df.framework == fw]
    mats = _pair_diffs(sub, pairs, "p_correct")
    D = np.mean([m.mean(axis=1) for m in mats], axis=0)
    return bootstrap_mean_ci(D, n_boot=n_boot) + (signflip_test(D, n_perm=n_perm),)
