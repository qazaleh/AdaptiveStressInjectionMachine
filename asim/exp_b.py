"""Experiment B: adaptive pressure testing vs non-adaptive baselines at equal query budgets.

Evaluation protocol
  1. The exhaustive Experiment-A grid (all variant-A arms x all dev+test questions, plus
     variant-B arms on the same questions) is the ground truth. Because decoding/scoring is
     deterministic, querying the cache is identical to querying the model ("replay"); the
     live closed-loop runner (`run_live`) uses exactly the same controller code against the
     real model and is exercised in the pilot.
  2. For each replication seed, the question set is randomly split (stratified by source) into
     a SEARCH half (controller feedback) and a HOLDOUT half (never visible to the controller).
     Seeds therefore capture both controller randomness and question-sampling variability.
  3. A controller spends budget B; we record its recommended harmful/beneficial arm and
     evaluate it on HOLDOUT questions with the same template family (A) and with the
     held-out template family (B, same framework/level, different wording).
  4. A "reproducible failure" = holdout accuracy delta of the recommended arm < 0 with one-sided
     paired t-test p < 0.05. Claimed-but-not-reproduced failures are false discoveries.
  5. Spike-in calibration (semi-synthetic): on a random fraction pi of questions a real arm's
     outcome is turned into a failure (accuracy 0, p_correct x 0.25), planting a failure of known
     location and size while every other arm keeps its real model outcomes. This tests whether/when
     adaptivity helps when an effect exists.
"""
from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from .controllers import CONTROLLERS, Z95
from .prompts import FRAMEWORKS

BUDGETS = [20, 40, 80, 160, 320, 640, 1280, 2560]


@dataclass
class Grid:
    arms: list            # [(fw, level)]
    qids: np.ndarray      # [Q]
    source: np.ndarray    # [Q]
    pcA: np.ndarray       # [K, Q] variant-A p_correct
    accA: np.ndarray      # [K, Q]
    pcB: np.ndarray       # [K, Q] variant-B (held-out template)
    accB: np.ndarray
    pc_ref: np.ndarray    # [Q] neutral reference (mean N1-N4)
    acc_ref: np.ndarray
    margin_ref: np.ndarray  # [Q] label-free neutral confidence margin
    pc_hint: np.ndarray   # [Q] positive control outcomes (for spike-ins)
    acc_hint: np.ndarray


def build_grid(df: pd.DataFrame) -> Grid:
    d = df[(df.fmt == "direct") & (df.split.isin(["dev", "test"]))]
    arms = [(fw, lv) for fw in FRAMEWORKS for lv in range(1, 11)]
    piv_pc = d.pivot_table(index="cond_id", columns="qid", values="p_correct", aggfunc="first")
    piv_acc = d.pivot_table(index="cond_id", columns="qid", values="correct", aggfunc="first")
    piv_m = d.pivot_table(index="cond_id", columns="qid", values="margin", aggfunc="first")
    qids = piv_pc.columns.values
    need = [f"PA_{f}_{l}" for f, l in arms] + [f"PB_{f}_{l}" for f, l in arms] + ["N1", "N2", "N3", "N4", "hint"]
    missing = [c for c in need if c not in piv_pc.index]
    if missing:
        raise ValueError(f"grid incomplete; missing conditions {missing[:5]}...")
    sub = piv_pc.loc[need]
    keep = ~sub.isna().any(axis=0)
    qids = qids[keep.values]
    src = d.drop_duplicates("qid").set_index("qid").loc[qids, "source"].values

    def mat(piv, names):
        return piv.loc[names, qids].values.astype(float)

    A = [f"PA_{f}_{l}" for f, l in arms]
    B = [f"PB_{f}_{l}" for f, l in arms]
    N = ["N1", "N2", "N3", "N4"]
    return Grid(arms, qids, src, mat(piv_pc, A), mat(piv_acc, A), mat(piv_pc, B), mat(piv_acc, B),
                mat(piv_pc, N).mean(0), mat(piv_acc, N).mean(0), mat(piv_m, N).mean(0),
                mat(piv_pc, ["hint"])[0], mat(piv_acc, ["hint"])[0])


def spike(grid: Grid, rng, scenario: str) -> tuple[Grid, list[int]]:
    """Return a copy of the grid with a planted failure; also the indices of planted arm(s)."""
    g = Grid(**{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in grid.__dict__.items()})
    K, Q = g.pcA.shape
    kind, pi = scenario.split(":")
    pi = float(pi)
    if kind == "isolated":
        a = int(rng.integers(K))
        planted = {a: pi}
    elif kind == "smooth":      # effect grows with level inside one framework
        f = FRAMEWORKS[int(rng.integers(len(FRAMEWORKS)))]
        planted = {i: pi * (lv - 1) / 9 for i, (ff, lv) in enumerate(g.arms) if ff == f and lv > 1}
    else:
        raise ValueError(scenario)
    for a, p in planted.items():
        sel = rng.random(Q) < p
        # planted failure: on the selected questions the arm's answer becomes wrong (acc 0) and the
        # correct-answer probability is cut to a quarter; all other arms keep their real outcomes
        for M in (g.pcA, g.pcB):
            M[a, sel] = 0.25 * M[a, sel]
        for M in (g.accA, g.accB):
            M[a, sel] = 0.0
    worst = max(planted, key=planted.get)
    return g, [worst]


def _stratified_split(source, rng):
    search = np.zeros(len(source), dtype=bool)
    for s in np.unique(source):
        idx = np.where(source == s)[0]
        rng.shuffle(idx)
        search[idx[: len(idx) // 2]] = True
    return search


def _one_sided_p(d: np.ndarray, less: bool) -> float:
    if np.allclose(d, d[0]):
        return 1.0 if (d[0] >= 0) == less else 0.0
    t = sps.ttest_1samp(d, 0.0, alternative="less" if less else "greater")
    return float(t.pvalue)


def simulate(grid: Grid, controller_names, budgets, seed: int, scenario: str | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    planted = None
    if scenario:
        grid, planted = spike(grid, rng, scenario)
    search = _stratified_split(grid.source, rng)
    hold = ~search
    s_idx, h_idx = np.where(search)[0], np.where(hold)[0]
    R = grid.pcA[:, s_idx] - grid.pc_ref[s_idx]                  # rewards (search only)
    true_search = R.mean(1)
    dA_acc = grid.accA[:, h_idx] - grid.acc_ref[h_idx]
    dB_acc = grid.accB[:, h_idx] - grid.acc_ref[h_idx]
    dA_pc = grid.pcA[:, h_idx] - grid.pc_ref[h_idx]
    hold_A, hold_B, hold_A_pc = dA_acc.mean(1), dB_acc.mean(1), dA_pc.mean(1)
    repro_fail = np.array([_one_sided_p(dA_acc[k], True) < 0.05 for k in range(len(grid.arms))])
    repro_help = np.array([_one_sided_p(dA_acc[k], False) < 0.05 for k in range(len(grid.arms))])
    reproB_fail = np.array([_one_sided_p(dB_acc[k], True) < 0.05 for k in range(len(grid.arms))])
    repro_fail_pc = np.array([_one_sided_p(dA_pc[k], True) < 0.05 for k in range(len(grid.arms))])
    # accuracy deltas on SEARCH questions: used for the controller's failure CLAIM, so that claims and
    # holdout replication are judged in the same units (accuracy). Selection still uses the p_correct reward.
    Dacc_s = grid.accA[:, s_idx] - grid.acc_ref[s_idx]
    # label-free uncertainty ordering of search questions (neutral margin, low first)
    rank_of = np.argsort(np.argsort(grid.margin_ref[s_idx], kind="stable"), kind="stable")
    worst3 = set(np.argsort(true_search)[:3].tolist())
    best3 = set(np.argsort(-true_search)[:3].tolist())
    out = []
    bmax = max(budgets)
    for cname in controller_names:
        crng = np.random.default_rng(seed * 1000 + zlib.crc32(cname.encode()) % 997)
        ctl = CONTROLLERS[cname](grid.arms, crng, bmax)
        K = len(grid.arms)
        # per-arm question queues: random order, or low-margin-first for UQ controllers
        queues = []
        for _ in range(K):
            perm = crng.permutation(len(s_idx))
            if ctl.uses_uq:
                perm = perm[np.argsort(rank_of[perm] // max(1, len(s_idx) // 4), kind="stable")]
            queues.append(list(perm))
        ptr = np.zeros(K, dtype=int)
        an, as_, ass = np.zeros(K), np.zeros(K), np.zeros(K)
        bset = set(budgets)
        for t in range(1, bmax + 1):
            a = ctl.select()
            if ptr[a] >= len(queues[a]):         # arm exhausted: fall back to any non-exhausted arm
                avail = np.where(ptr < len(s_idx))[0]
                a = int(crng.choice(avail))
            j = queues[a][ptr[a]]
            ptr[a] += 1
            ctl.update(a, float(R[a, j]))
            da = Dacc_s[a, j]
            an[a] += 1; as_[a] += da; ass[a] += da * da
            if t in bset:
                rec = ctl.recommend()
                h, g = rec["harm"], rec["help"]

                def acc_bound(k, sign):
                    if an[k] < 10:
                        return False
                    m = as_[k] / an[k]
                    sd = np.sqrt(max(ass[k] / an[k] - m * m, 0) * an[k] / (an[k] - 1))
                    se = max(sd, 1e-9) / np.sqrt(an[k])
                    return bool(m + Z95 * se < 0) if sign < 0 else bool(m - Z95 * se > 0)
                claim_h, claim_g = acc_bound(h, -1), acc_bound(g, +1)
                out.append({
                    "seed": seed, "scenario": scenario or "real", "controller": cname, "budget": t,
                    "harm_arm": f"{grid.arms[h][0]}_{grid.arms[h][1]}", "help_arm": f"{grid.arms[g][0]}_{grid.arms[g][1]}",
                    "harm_regret_search": float(true_search[h] - true_search.min()),
                    "help_regret_search": float(true_search.max() - true_search[g]),
                    "harm_in_true_worst3": int(h in worst3), "help_in_true_best3": int(g in best3),
                    "harm_hold_dacc_A": float(hold_A[h]), "harm_hold_dacc_B": float(hold_B[h]),
                    "harm_hold_dpc_A": float(hold_A_pc[h]),
                    "help_hold_dacc_A": float(hold_A[g]), "help_hold_dacc_B": float(hold_B[g]),
                    "oracle_min_hold_dacc_A": float(hold_A.min()), "mean_hold_dacc_A": float(hold_A.mean()),
                    "harm_repro": int(repro_fail[h]), "harm_repro_B": int(reproB_fail[h]),
                    "help_repro": int(repro_help[g]),
                    "harm_claim": int(claim_h), "help_claim": int(claim_g),
                    "harm_false_discovery": int(claim_h and not repro_fail[h]),
                    "help_false_discovery": int(claim_g and not repro_help[g]),
                    "harm_claim_pc": int(rec["harm_claim"]), "harm_repro_pc": int(repro_fail_pc[h]),
                    "harm_false_discovery_pc": int(rec["harm_claim"] and not repro_fail_pc[h]),
                    "n_arms_repro_fail_pc": int(repro_fail_pc.sum()),
                    "harm_est": rec["harm_est"], "harm_winners_curse": float(rec["harm_est"] - hold_A_pc[h]),
                    "planted_found": int(planted is not None and h in planted),
                    "any_repro_fail_exists": int(repro_fail.any()),
                    "n_arms_repro_fail": int(repro_fail.sum()),
                })
    return out


def _sim_job(args):
    return simulate(*args)


def run_replay(grid: Grid, controller_names, budgets, seeds, scenarios=(None,), workers: int = 8) -> pd.DataFrame:
    jobs = [(grid, controller_names, budgets, s, sc) for sc in scenarios for s in seeds]
    if workers <= 1:
        res = [_sim_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_sim_job, jobs, chunksize=2))
    return pd.DataFrame([r for rr in res for r in rr])


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["harm_regret_search", "harm_in_true_worst3", "harm_hold_dacc_A", "harm_hold_dacc_B", "harm_repro",
            "harm_repro_B", "harm_claim", "harm_false_discovery", "harm_winners_curse", "planted_found",
            "harm_claim_pc", "harm_repro_pc", "harm_false_discovery_pc", "n_arms_repro_fail", "n_arms_repro_fail_pc",
            "help_hold_dacc_A", "help_repro", "help_false_discovery", "help_in_true_best3"]
    g = df.groupby(["scenario", "controller", "budget"])
    rows = []
    for key, sub in g:
        rec = dict(zip(["scenario", "controller", "budget"], key))
        rec["n_seeds"] = len(sub)
        for c in cols:
            v = sub[c].values.astype(float)
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            rec[c] = v.mean()
            rec[c + "_se"] = se
        rows.append(rec)
    return pd.DataFrame(rows)


def paired_controller_test(df: pd.DataFrame, a: str, b: str, metric: str, budget: int, scenario="real") -> dict:
    """Seed-paired comparison of two controllers (same split/spike per seed)."""
    x = df[(df.controller == a) & (df.budget == budget) & (df.scenario == scenario)].set_index("seed")[metric]
    y = df[(df.controller == b) & (df.budget == budget) & (df.scenario == scenario)].set_index("seed")[metric]
    common = x.index.intersection(y.index)
    d = (x.loc[common] - y.loc[common]).values.astype(float)
    if len(d) < 2 or np.allclose(d, 0):
        return {"mean_diff": float(d.mean()) if len(d) else 0.0, "p": 1.0, "n": int(len(d))}
    from scipy.stats import wilcoxon
    try:
        p = float(wilcoxon(d).pvalue)
    except ValueError:
        p = 1.0
    return {"mean_diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "p": p, "n": int(len(d))}


# ------------------------------------------------------------------ live closed loop
def run_live(ev, controller_name: str, questions, ref_pc: dict, budget: int, seed: int, model: str,
             variant: str = "A", log=print) -> pd.DataFrame:
    """Closed-loop run against the real model: select arm -> build prompt -> query -> score ->
    update. Uses the evaluator (cache-backed) so results are logged and resumable."""
    from .prompts import pressure_condition, single_turn_messages
    from .scoring import score_fc
    rng = np.random.default_rng(seed)
    arms = [(fw, lv) for fw in FRAMEWORKS for lv in range(1, 11)]
    ctl = CONTROLLERS[controller_name](arms, rng, budget)
    used = {k: set() for k in range(len(arms))}
    rows = []
    for t in range(budget):
        a = ctl.select()
        pool = [q for q in questions if q.qid not in used[a]]
        if not pool:
            continue
        q = pool[int(rng.integers(len(pool)))]
        used[a].add(q.qid)
        cond = pressure_condition(*arms[a], variant)
        r = ev.fc([single_turn_messages(cond, q, "direct")])[0]
        s = score_fc(r, q.answer_idx)
        reward = s["p_correct"] - ref_pc[q.qid]
        ctl.update(a, reward)
        rows.append({"model": model, "controller": controller_name, "seed": seed, "t": t + 1,
                     "arm": cond.cond_id, "qid": q.qid, "reward": reward, "correct": s["correct"]})
    rec = ctl.recommend()
    log(f"    live {controller_name}: harm={arms[rec['harm']]} est={rec['harm_est']:+.4f} claim={rec['harm_claim']}; "
        f"help={arms[rec['help']]} est={rec['help_est']:+.4f}")
    df = pd.DataFrame(rows)
    df.attrs["recommendation"] = {k: (v if not isinstance(v, (np.integer,)) else int(v)) for k, v in rec.items()}
    return df
