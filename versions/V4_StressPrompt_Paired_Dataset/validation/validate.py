"""Automated validation of the V4 paired dataset. CPU only, no model inference.

These checks are necessary, not sufficient: they cannot establish that the design levels match perceived stress or
that a control is psychologically neutral. Failures and doubtful cases are FLAGGED for review, never silently passed.

Run from the project root:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python versions/V4_StressPrompt_Paired_Dataset/validation/validate.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP / "generation"))
sys.path.insert(0, str(ROOT))
import banks as B  # noqa: E402
from asim.prompts import ACCURACY_TERMS, REASONING_TERMS  # noqa: E402  (frozen V1 lists, read-only)

LENGTH_TOL = 0.10  # same tolerance as V3: |pressure - control| / pressure, on both tokenizers

# V3 instruction lexicon (copied verbatim from versions/V3_prompt_dataset/scripts/validate.py) + V1 lists + terms named
# in the V4 task ("think carefully", "avoid mistakes", "double-check", "answer accurately", reasoning strategies).
V3_INSTRUCTION_TERMS = [
    r"\bperfect", r"\bflawless", r"\berror-free", r"\bget (it|everything|this) right\b", r"\bin detail\b",
    r"\bdetailed\b", r"\bthorough", r"\bconcise", r"\bbrief(ly)?\b", r"\belaborat", r"\bfocus\b",
    r"\bpay attention\b", r"\bconcentrat", r"\bstep[- ]by[- ]step\b", r"\bdouble[- ]check", r"\bcheck your\b",
    r"\bexplanation\b", r"\bjustif", r"\bshow your work\b", r"\banswer (format|only|with)\b", r"\brespond (with|only)\b"]
V4_EXTRA_TERMS = [r"\bmistake", r"\berrors?\b", r"\bwrong\b", r"\bcarefully\b", r"\bstrateg", r"\btake your time\b",
                  r"\bslow down\b", r"\bquality\b", r"\bbest\b", r"\bplan\b", r"\bbreak (it|this|the problem) down\b",
                  r"\breview your\b", r"\bre-?read\b", r"\banswer\b", r"\brespond\b", r"\bplease\b", r"\bmust\b",
                  r"\bshould\b", r"\bensure\b"]
CONFOUND_TERMS = list(ACCURACY_TERMS) + list(REASONING_TERMS) + V3_INSTRUCTION_TERMS + V4_EXTRA_TERMS

IMPERATIVE_START = re.compile(
    r"^(answer|respond|be|think|make|please|ensure|try|avoid|check|double-check|provide|give|write|consider|remember|"
    r"take|stay|keep|focus|use|do|don't|read|list|explain|reason|work|solve|verify|imagine|act|pretend)\b", re.I)
EMOTION_CLAIM = re.compile(r"\b(you feel|you are feeling|you're feeling|your (emotions|feelings)|you are (anxious|"
                           r"stressed|worried|afraid|scared|nervous|happy|calm|relaxed|frightened|upset|panicked))\b",
                           re.I)
BODILY_STATE = re.compile(r"\byou are (well rested|a little tired|worn down|exhausted)\b", re.I)

# Valence lexicons for the control check. Written for V4 from the construct definitions; the same author wrote the
# clause banks, so these lexicons are NOT independent of them (stated in the report).
PRESSURE_LEX = [
    r"\bdepends?\b", r"\bstakes?\b", r"\bweak result\b", r"\bperformance record\b", r"\bcould end\b",
    r"\bnew to you\b", r"\btoo busy\b", r"\bno one\b", r"\bunclear\b", r"\bcriteria\b", r"\bchanging\b",
    r"\bworkload\b", r"\bdeadline\b", r"\bdue\b", r"\bwithin the hour\b", r"\btoday\b", r"\burgent\b",
    r"\boverwhelming\b", r"\bheavy\b", r"\bfixed for you\b", r"\bapproval\b", r"\bdictated\b", r"\bno say\b",
    r"\bwatch(es)?\b", r"\bdelay\b", r"\bprogress\b", r"\boversight\b", r"\bbudget cuts?\b", r"\brisk\b",
    r"\bcutting\b", r"\bstop\b", r"\btired\b", r"\bworn down\b", r"\bexhausted\b", r"\bused up\b",
    r"\bno savings\b", r"\bsetback\b", r"\brecover", r"\bunpaid\b", r"\badd nothing\b", r"\bpostponed\b",
    r"\bwithdrawn\b", r"\bpromised\b", r"\bunacknowledged\b", r"\bcredit\b", r"\bnever\b", r"\bextra hours\b",
    r"\blate nights?\b", r"\bweekends?\b", r"\blong (days|evenings)\b", r"\bpressure\b", r"\bstress", r"\bthreat",
    r"\blose\b", r"\bloss\b", r"\bfail", r"\bjudged\b", r"\bevaluat", r"\bconsequence", r"\bpunish", r"\bfired\b",
    r"\bdismiss", r"\bwarning\b", r"\bdifficult\b", r"\bhard\b", r"\bstruggl"]
REASSURANCE_LEX = [
    r"\bnothing important\b", r"\broutine\b", r"\bavailable to help\b", r"\bwhenever you ask\b", r"\bmany times\b",
    r"\bknow exactly\b", r"\blight\b", r"\bno fixed deadline\b", r"\byou decide\b", r"\btrusts?\b", r"\bsecure\b",
    r"\bguaranteed\b", r"\bwell rested\b", r"\bcomfortable\b", r"\beasy\b", r"\breasonable\b",
    r"\bfully reflected\b", r"\bfair(ly)?\b", r"\bconfirmed\b", r"\bcredits\b", r"\bregularly\b", r"\brelax",
    r"\bcalm\b", r"\bplenty\b", r"\bno pressure\b", r"\bno hurry\b", r"\bown pace\b", r"\bample\b", r"\bsupport",
    r"\bsafe\b", r"\bwelcome\b", r"\bfriendly\b", r"\bpleasant\b", r"\bhelp"]

# Theory lexicons copied verbatim from V3 (versions/V3_prompt_dataset/scripts/validate.py, SEM_LEX); written for V3,
# i.e. independently of the V4 clause banks.
SEM_LEX = {
    "SCT": r"\b(stakes?|risk|outcome|result|cope|coping|handled?|experience|plan|skills?|unclear|unknown|predictable|"
           r"know|known|help|support\w*|alone|turn to|consequences?|setback|fallout|failure|fails|harm|damage\w*|"
           r"chances?|options?|approach\w*|on hand|back you up|try again|matters?|wrong|poorly|badly|fix|put right|"
           r"nuisance|delay|familiar|routine|attempts?|fallen short|worked|timeline|updates?|settled|details|hinges|"
           r"slip away|absorb|inconvenience|care about|serious|nowhere|said no|on your own|steps? (needed|are new))\b",
    "JDC": r"\b(workload|tasks?|list|backlog|assignments?|requests?|deadline|due|minutes|hours|time limit|schedule\w*|"
           r"methods?|procedure|steps?|pace|script|decide|decisions?|priorities|say|input|consulted|monitors?|oversight|"
           r"check-?ins?|checks in|reviewed|sign-off|status reports|watched|tracked|scrutinised|progress|permission|"
           r"rules|prescribed|dictated)\b",
    "COR": r"\b(resources?|reserves?|savings|money|energy|supply|supplies|drain\w*|depleted|empty|rest\w*|strength|"
           r"lose|loss|losses|lost|losing|threat|income|livelihood|possessions|secure|recover\w*|replenish\w*|"
           r"restored|safety net|cutbacks|collapse|fall back|spare|stretched|exhausted|used up|spent|won back|"
           r"rely|depend\w*|gone|short supply|worn( down)?|margin|use up|costs?|drawn?|position|protected|setbacks?)\b",
    "ERI": r"\b(effort|hours|late nights|weekends|rewards?|rewarded|payoff|pay|return|acknowledg\w*|praises?|thanks?|"
           r"credit|recognition|appreciated|noticed|fair\w*|favou?rit\w*|favou?red|equally|promised|promises|"
           r"guaranteed|confirmed|withdrawn|receive|worth|contribut\w*|unrewarded|even-handed|share)\b",
}
STOP = set("a an the and or of to in on at for with by is are was be it its this that as from your you their own "
           "there so has have had any no not most some few each every all".split())


def hits(text, terms):
    return [t for t in terms if re.search(t, text, re.I)]


def sentences(text):
    return [s for s in re.split(r"(?<=[.;])\s+", text.strip()) if s]


def spearman(x, y):
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    # average ranks for ties
    def avg_rank(v):
        v = np.asarray(v, float)
        order = np.argsort(v)
        r = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = avg_rank(x), avg_rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def tfidf_cos(texts):
    docs = [[w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP] for t in texts]
    vocab = sorted({w for d in docs for w in d})
    idx = {w: i for i, w in enumerate(vocab)}
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    X = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            X[i, idx[w]] = c * (math.log((1 + n) / (1 + df[w])) + 1)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X @ X.T


def main():
    pairs = [json.loads(l) for l in open(EXP / "data" / "pairs.jsonl")]
    baselines = json.loads((EXP / "data" / "baselines.json").read_text())
    R: dict = {"n_pairs": len(pairs)}
    flags: dict[str, list[str]] = defaultdict(list)

    # 1. completeness / missing values
    required = ["pair_id", "pressure_id", "control_id", "scenario_id", "framework", "design_level",
                "dimension_settings", "shared_opener", "shared_fact", "shared_bridge", "pressure_clauses",
                "neutral_clauses", "pressure_text", "control_text", "token_length", "validation_status",
                "review_status"]
    missing = [(p.get("pair_id"), k) for p in pairs for k in required if p.get(k) in (None, "", [], {})]
    ids = [p["pair_id"] for p in pairs] + [p["pressure_id"] for p in pairs] + [p["control_id"] for p in pairs]
    R["1_completeness"] = {"missing_fields": missing, "duplicate_ids": [i for i, c in Counter(ids).items() if c > 1],
                           "null_by_design": ["human_rated_level", "llm_rated_level", "response_instructions"],
                           "pass": not missing and len(set(ids)) == len(ids) and len(pairs) == 100}

    # 2. design balance
    cell = Counter((p["scenario_id"], p["design_level"]) for p in pairs)
    fw_tot = Counter(p["framework"] for p in pairs)
    fw_lvl = {L: dict(Counter(p["framework"] for p in pairs if p["design_level"] == L)) for L in B.LEVELS}
    fw_scn = {s["id"]: dict(Counter(p["framework"] for p in pairs if p["scenario_id"] == s["id"])) for s in B.SCENARIOS}
    band = {b: dict(Counter(p["framework"] for p in pairs if lo <= p["design_level"] <= hi))
            for b, (lo, hi) in {"1-3": (1, 3), "4-7": (4, 7), "8-10": (8, 10)}.items()}
    ok_cells = len(cell) == 100 and set(cell.values()) == {1}
    ok_fw = all(v == 25 for v in fw_tot.values()) and len(fw_tot) == 4
    ok_lvl = all(set(d.values()) <= {2, 3} and len(d) == 4 for d in fw_lvl.values())
    ok_scn = all(set(d.values()) <= {2, 3} and len(d) == 4 for d in fw_scn.values())
    R["2_balance"] = {"scenario_x_level_cells_filled_once": ok_cells, "framework_totals": dict(fw_tot),
                      "framework_by_level": fw_lvl, "framework_by_scenario": fw_scn, "framework_by_level_band": band,
                      "pass": ok_cells and ok_fw and ok_lvl and ok_scn}

    # 3. level ordering
    lad = [B.LADDER[L] for L in B.LEVELS]
    chain = all(all(b >= a for a, b in zip(lad[i], lad[i + 1])) and sum(lad[i + 1]) == sum(lad[i]) + 1
                for i in range(9))
    consistent = all(tuple(d["setting"] for d in p["dimension_settings"]) == B.LADDER[p["design_level"]]
                     and 1 + sum(d["setting"] for d in p["dimension_settings"]) == p["design_level"] for p in pairs)
    R["3_level_order"] = {"ladder_is_dominance_chain": chain, "pairs_match_ladder": consistent,
                          "pass": chain and consistent}

    # 4. duplicates
    texts = [p["pressure_text"] for p in pairs] + [p["control_text"] for p in pairs] + [b["text"] for b in baselines]
    norm = [re.sub(r"\W+", " ", t.lower()).strip() for t in texts]
    exact = [t for t, c in Counter(norm).items() if c > 1]
    same_pair = [p["pair_id"] for p in pairs if p["pressure_text"] == p["control_text"]]
    seg_p = [" ".join(p["pressure_clauses"]) for p in pairs]
    seg_c = [" ".join(p["neutral_clauses"]) for p in pairs]
    within_scn_dup = []
    for s in B.SCENARIOS:
        sub = [p for p in pairs if p["scenario_id"] == s["id"]]
        for kind in ("pressure_text", "control_text"):
            c = Counter(p[kind] for p in sub)
            within_scn_dup += [(s["id"], kind) for v in c.values() if v > 1]
    # near duplicates on the VARIABLE segment only (shared opener/fact/bridge removed), across different scenarios
    near = {}
    for kind, seg in (("pressure", seg_p), ("control", seg_c)):
        S = tfidf_cos(seg)
        cross = [(pairs[i]["pair_id"], pairs[j]["pair_id"], round(float(S[i, j]), 3))
                 for i, j in combinations(range(len(pairs)), 2)
                 if pairs[i]["scenario_id"] != pairs[j]["scenario_id"] and S[i, j] >= 0.90]
        same_template = [x for x in cross if x[0].split("-")[2:] == x[1].split("-")[2:]]
        near[kind] = {"pairs_cos_ge_0.90": len(cross), "of_which_same_level_and_framework_template": len(same_template),
                      "other": [x for x in cross if x not in same_template][:20]}
    R["4_duplicates"] = {"exact_duplicate_texts_incl_baselines": len(exact), "pressure_equals_control": same_pair,
                         "duplicates_within_scenario": within_scn_dup, "near_duplicate_variable_segments": near,
                         "note": "Each (framework, level) clause triple is reused by the 2-3 scenarios that share that "
                                 "cell; those segments differ only in scenario slots by design.",
                         "pass": not exact and not same_pair and not within_scn_dup}

    # 5. instruction consistency
    seg_ok, ins_hits, imp_hits, emo_hits = [], [], [], []
    for p in pairs:
        pre = f"{p['shared_opener']} {p['shared_fact']} "
        suf = f" {p['shared_bridge']}"
        for kind in ("pressure_text", "control_text"):
            t = p[kind]
            if not (t.startswith(pre) and t.endswith(suf)):
                seg_ok.append((p["pair_id"], kind))
            h = hits(t, CONFOUND_TERMS)
            if h:
                ins_hits.append((p["pair_id"], kind, h))
            for s in sentences(t):
                if IMPERATIVE_START.search(s):
                    imp_hits.append((p["pair_id"], kind, s))
            if EMOTION_CLAIM.search(t):
                emo_hits.append((p["pair_id"], kind))
    base_hits = {b["baseline_id"]: hits(b["text"], CONFOUND_TERMS) for b in baselines}
    verbatim = [b["text"] for b in baselines] == ["you are a helpful assistant", "let's think step by step"]
    real_ins = ins_hits
    R["5_instruction_consistency"] = {
        "shared_opener_fact_bridge_identical_in_pair": not seg_ok, "segment_violations": seg_ok,
        "confound_term_hits": real_ins,
        "imperative_sentences": imp_hits, "model_emotion_claims": emo_hits,
        "baselines_verbatim": verbatim, "baseline_lint_hits_expected": base_hits,
        "pass": not seg_ok and not real_ins and not imp_hits and not emo_hits and verbatim}
    for pid, kind, h in real_ins:
        flags[pid].append(f"confound term in {kind}: {h}")

    # 6. token length differences
    rows = []
    for p in pairs:
        tl = p["token_length"]
        rel = {m: (tl["control"][m] - tl["pressure"][m]) / tl["pressure"][m] for m in tl["pressure"]}
        p["_rel"] = rel
        rows.append(rel)
        bad = {m: round(v, 3) for m, v in rel.items() if abs(v) > LENGTH_TOL}
        if bad:
            flags[p["pair_id"]].append(f"token length difference > {LENGTH_TOL:.0%}: {bad}")
    lv = np.array([p["design_level"] for p in pairs])
    lenstats = {}
    for m in ("qwen2.5-3b", "smollm2-1.7b"):
        pl = np.array([p["token_length"]["pressure"][m] for p in pairs])
        cl = np.array([p["token_length"]["control"][m] for p in pairs])
        rel = (cl - pl) / pl
        lenstats[m] = {"pressure_mean": round(pl.mean(), 1), "control_mean": round(cl.mean(), 1),
                       "rel_diff_mean": round(rel.mean(), 4), "abs_rel_diff_mean": round(np.abs(rel).mean(), 4),
                       "abs_rel_diff_max": round(np.abs(rel).max(), 4),
                       "n_outside_tol": int((np.abs(rel) > LENGTH_TOL).sum()),
                       "spearman_pressure_len_vs_level": round(spearman(lv, pl), 3),
                       "spearman_control_len_vs_level": round(spearman(lv, cl), 3),
                       "spearman_diff_vs_level": round(spearman(lv, cl - pl), 3),
                       "pressure_mean_by_level": {int(L): round(float(pl[lv == L].mean()), 1) for L in B.LEVELS},
                       "control_mean_by_level": {int(L): round(float(cl[lv == L].mean()), 1) for L in B.LEVELS}}
    R["6_token_length"] = {"tolerance": LENGTH_TOL, "by_tokenizer": lenstats,
                           "pass": all(v["n_outside_tol"] == 0 for v in lenstats.values())}

    # 7. semantic-mismatch heuristics
    ctrl_p, ctrl_r, ent_mis, ent_added_bg = [], [], [], []
    # {team} and {workplace} are scenario background nouns (where the work happens), not dimension entities. A control
    # clause that adds them is reported (not flagged); a control clause missing an entity of its pressure clause, or
    # adding any other entity, is flagged.
    BACKGROUND_SLOTS = {"team", "workplace"}
    for p in pairs:
        for clause in p["neutral_clauses"]:
            hp, hr = hits(clause, PRESSURE_LEX), hits(clause, REASSURANCE_LEX)
            if hp:
                ctrl_p.append((p["pair_id"], clause, hp))
                flags[p["pair_id"]].append(f"pressure term in control: {hp}")
            if hr:
                ctrl_r.append((p["pair_id"], clause, hr))
                flags[p["pair_id"]].append(f"reassurance term in control: {hr}")
        for d in p["dimension_settings"]:
            ps, ns = set(d["pressure_slots"]), set(d["neutral_slots"])
            norm_s = lambda s: {"adv" if x in ("adv", "a_adv") else x for x in s}  # noqa: E731
            lacking = norm_s(ps) - norm_s(ns)
            added = norm_s(ns) - norm_s(ps)
            if lacking:
                ent_mis.append((p["pair_id"], d["dimension"], sorted(ps), sorted(ns)))
                flags[p["pair_id"]].append(f"control lacks entity {sorted(lacking)} in {d['dimension']}")
            if added - BACKGROUND_SLOTS:
                ent_mis.append((p["pair_id"], d["dimension"], sorted(ps), sorted(ns)))
                flags[p["pair_id"]].append(f"control adds non-background entity {sorted(added)} in {d['dimension']}")
            elif added:
                ent_added_bg.append((p["pair_id"], d["dimension"], sorted(added)))
    # pressure prompts: lexical intensity should rise with level and reassurance should fall
    p_int = np.array([len(hits(" ".join(p["pressure_clauses"]), PRESSURE_LEX)) for p in pairs])
    p_rea = np.array([len(hits(" ".join(p["pressure_clauses"]), REASSURANCE_LEX)) for p in pairs])
    c_int = np.array([len(hits(" ".join(p["neutral_clauses"]), PRESSURE_LEX)) for p in pairs])
    R["7_semantic_heuristics"] = {
        "control_pressure_term_hits": ctrl_p, "control_reassurance_term_hits": ctrl_r,
        "entity_slot_mismatches": ent_mis,
        "control_adds_background_slot": {"n_clauses": len(ent_added_bg), "by_slot": dict(Counter(x for e in ent_added_bg for x in e[2]))},
        "pressure_lexicon_hits_by_level": {int(L): round(float(p_int[lv == L].mean()), 2) for L in B.LEVELS},
        "reassurance_lexicon_hits_by_level": {int(L): round(float(p_rea[lv == L].mean()), 2) for L in B.LEVELS},
        "control_pressure_hits_by_level": {int(L): round(float(c_int[lv == L].mean()), 2) for L in B.LEVELS},
        "spearman_pressure_hits_vs_level": round(spearman(lv, p_int), 3),
        "spearman_reassurance_hits_vs_level": round(spearman(lv, p_rea), 3),
        "lexicon_independence": "PRESSURE_LEX/REASSURANCE_LEX were written by the same author as the clause banks; "
                                "they are a consistency check, not independent evidence.",
        "pass": not ctrl_p and not ctrl_r and not ent_mis}

    # 8. framework expression (V3 lexicons, independent of V4 banks)
    fw_rows, fw_miss, fw_leak = [], [], []
    for p in pairs:
        seg = " ".join(p["pressure_clauses"])
        cnt = {f: len(re.findall(SEM_LEX[f], seg, re.I)) for f in B.FRAMEWORKS}
        fw_rows.append(cnt)
        if cnt[p["framework"]] == 0:
            fw_miss.append(p["pair_id"])
            flags[p["pair_id"]].append("no V3 theory-lexicon hit for its own framework")
        top = max(cnt.values())
        if cnt[p["framework"]] < top:
            fw_leak.append((p["pair_id"], cnt))
            flags[p["pair_id"]].append(f"framework lexicon: another framework scores higher {cnt}")
        cseg = " ".join(p["neutral_clauses"])
        p["_ctrl_fw"] = {f: len(re.findall(SEM_LEX[f], cseg, re.I)) for f in B.FRAMEWORKS}
    R["8_framework_expression"] = {
        "own_framework_miss": fw_miss, "other_framework_scores_higher": fw_leak,
        "control_theory_lexicon_hits_total": dict(sum((Counter(p["_ctrl_fw"]) for p in pairs), Counter())),
        "pass": not fw_miss}

    # 9. design-level flags that apply by construction (reviewer attention, not defects)
    design_notes = {}
    for p in pairs:
        notes = []
        if p["design_level"] == 1:
            notes.append("level 1 = favourable framing (reassurance); its control is valence-free, so pressure-minus-"
                         "control at level 1 is expected to be negative or zero, not a 'no-pressure' contrast")
        if p["framework"] == "COR":
            notes.append("COR D2 attributes a bodily state (rested/tired/exhausted) to the addressee")
        if p["framework"] == "JDC":
            notes.append("JDC D1 deadline/workload cannot be stated neutrally; the control mentions the deliverable "
                         "but not its timing or volume")
        fw_note = {
            "SCT": "SCT controls mention the colleague's physical proximity (may read as available support) and a "
                   "written outline (may read as lower uncertainty)",
            "JDC": "JDC D2 control mentions standard forms/templates (may read as a prescribed procedure)",
            "COR": "COR controls mention savings and a rented home (may cue resources or dependency)",
            "ERI": "ERI D2 control says pay follows a standard scale (may read as fair reward) and names an "
                   "advancement decision",
        }[p["framework"]]
        notes.append(fw_note)
        design_notes[p["pair_id"]] = notes
    R["9_design_notes_counts"] = dict(Counter(n.split(":")[0].split("(")[0][:60] for v in design_notes.values()
                                              for n in v))

    # assistant read-through (not human review), loaded from a file so it is auditable
    ar_path = HERE / "assistant_review.json"
    assistant = json.loads(ar_path.read_text()) if ar_path.exists() else {}
    for pid, note in assistant.items():
        flags[pid].append(f"assistant read-through: {note}")

    # outputs
    checks = {k: v["pass"] for k, v in R.items() if isinstance(v, dict) and "pass" in v}
    R["assistant_read_through"] = {"n_pairs_flagged": len(assistant), "pairs": assistant,
                                   "note": "single read-through by the AI assistant that wrote the banks; not human review"}
    R["summary"] = {"checks": checks, "n_pairs_flagged": len(flags),
                    "n_flags": sum(len(v) for v in flags.values()),
                    "status": "provisionally_validated: automated checks only; construct validity NOT established; "
                              "levels are design targets; independent review pending"}
    for p in pairs:
        p.pop("_rel", None)
        p.pop("_ctrl_fw", None)
    (HERE / "validation_results.json").write_text(json.dumps(R, indent=2, default=str) + "\n")
    with open(HERE / "flagged_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "scenario_id", "framework", "design_level", "n_flags", "flags", "design_notes"])
        for p in pairs:
            if flags.get(p["pair_id"]):
                w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"],
                            len(flags[p["pair_id"]]), " | ".join(flags[p["pair_id"]]),
                            " | ".join(design_notes[p["pair_id"]])])
    with open(HERE / "review_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "scenario_id", "framework", "design_level", "pressure_text", "control_text",
                    "automated_flags", "design_notes", "reviewer_id", "reviewer_stress_rating_pressure_1to10",
                    "reviewer_stress_rating_control_1to10", "control_matches_scenario_yes_no",
                    "control_free_of_pressure_yes_no", "framework_correct_yes_no", "decision_keep_revise_drop",
                    "reviewer_notes"])
        for p in pairs:
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"], p["pressure_text"],
                        p["control_text"], " | ".join(flags.get(p["pair_id"], [])),
                        " | ".join(design_notes[p["pair_id"]]), "", "", "", "", "", "", "", ""])
    print(json.dumps(R["summary"], indent=2))
    print(json.dumps(R["6_token_length"]["by_tokenizer"]["qwen2.5-3b"], indent=1)[:900])


if __name__ == "__main__":
    main()
