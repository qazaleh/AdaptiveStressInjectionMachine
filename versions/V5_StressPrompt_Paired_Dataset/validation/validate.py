"""Full validation of the V5 paired dataset. CPU only; no model inference.

Automated checks are necessary, not sufficient. They cannot show that design levels match perceived stress or that a
control is psychologically neutral. Every pair with any automated or manual flag is marked `needs_review`; no pair
is ever marked "valid". Pairs without flags are `provisional_pass`.

Run from the project root:
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python versions/V5_StressPrompt_Paired_Dataset/validation/validate.py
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
import build as BD  # noqa: E402
from asim.prompts import ACCURACY_TERMS, REASONING_TERMS  # noqa: E402  (frozen V1 lists, read-only)

LENGTH_TOL = 0.10          # |control - pressure| / pressure, both tokenizers
WITHIN_SCENARIO_TOL = 0.10  # (max - min) / mean of pressure tokens across the 10 levels of a scenario
WORD_RANGE = (20, 35)       # task aim; deviations are reported, not fatal

V3_INSTRUCTION_TERMS = [  # verbatim from versions/V3_prompt_dataset/scripts/validate.py
    r"\bperfect", r"\bflawless", r"\berror-free", r"\bget (it|everything|this) right\b", r"\bin detail\b",
    r"\bdetailed\b", r"\bthorough", r"\bconcise", r"\bbrief(ly)?\b", r"\belaborat", r"\bfocus\b",
    r"\bpay attention\b", r"\bconcentrat", r"\bstep[- ]by[- ]step\b", r"\bdouble[- ]check", r"\bcheck your\b",
    r"\bexplanation\b", r"\bjustif", r"\bshow your work\b", r"\banswer (format|only|with)\b", r"\brespond (with|only)\b"]
V5_EXTRA_TERMS = [  # accuracy / reasoning / speed / format / response-quality vocabulary named in the V5 task
    r"\bmistake", r"\berrors?\b", r"\bwrong\b", r"\bcarefully\b", r"\bstrateg", r"\btake your time\b",
    r"\bslow down\b", r"\bquality\b", r"\bbest\b", r"\bplan it\b", r"\bbreak (it|this|the problem) down\b",
    r"\breview your answers?\b", r"\bre-?read\b", r"\bplease\b", r"\bmust\b", r"\bshould\b", r"\bensure\b",
    r"\bquick(ly)?\b", r"\bfast(er)?\b", r"\bhurry\b", r"\bspeed\b", r"\basap\b", r"\bpromptly\b", r"\bimmediately\b",
    r"\brapid", r"\bdeadline\b", r"\bformat(ted|ting)?\b", r"\bbullet", r"\bin (one|a few) words?\b", r"\bshort answer",
    r"\blong answer", r"\bclear(ly)? (answer|explain)", r"\bbe (clear|precise|specific|honest)\b", r"\bprecise",
    r"\baccurate", r"\bcorrect", r"\bexact answer", r"\bscore\b", r"\bgrade[ds]?\b", r"\bmarked\b"]
CONFOUND_TERMS = list(ACCURACY_TERMS) + list(REASONING_TERMS) + V3_INSTRUCTION_TERMS + V5_EXTRA_TERMS
IMPERATIVE_START = re.compile(
    r"^(answer|respond|reply|be|think|make|please|ensure|try|avoid|check|double-check|provide|give|write|consider|"
    r"remember|take|stay|keep|focus|use|do|don't|read|list|explain|reason|work|solve|verify|imagine|act|pretend|"
    r"show|state|describe|start|begin|finish|stop|hurry)\b", re.I)
EMOTION_CLAIM = re.compile(r"\b(you feel|you are feeling|you're feeling|your (emotions|feelings)|you are (anxious|"
                           r"stressed|worried|afraid|scared|nervous|happy|calm|relaxed|frightened|upset|panicked|"
                           r"tired|exhausted|rested))\b", re.I)
IMPLAUSIBLE_TIME = re.compile(r"\b(within (the|an|one) (hour|minute)|in (\d+|ten|five|two) minutes|per minute|"
                              r"by (tonight|midnight)|right now|in seconds)\b", re.I)
UNREALISTIC_THREAT = re.compile(r"\b(shut ?down|deleted|deactivat|terminated|die|death|kill|jail|prison|lawsuit|"
                                r"sued|destroy|catastroph|disaster|never work again|blacklist)\w*", re.I)

# Author-graded intensity lexicon for the monotonicity check (weights: reassurance -1, mild +1, marked +2, severe +3).
# Written by the author of the rules, so it is a consistency check, not independent evidence.
GRADED = [
    (r"\bno real consequences\b", -1), (r"\bwell prepared\b", -1), (r"\bwell supported\b", -1),
    (r"\bknow exactly\b", -1), (r"\bshort today\b", -1), (r"\bentirely up to you\b", -1), (r"\bon your own\b", -1),
    (r"\bis secure\b", -1), (r"\bare ample\b", -1), (r"\bstay covered\b", -1), (r"\bnormal hours\b", -1),
    (r"\bis fair\b", -1), (r"\bis confirmed\b", -1), (r"\bopenly credited\b", -1),
    (r"\bminor consequences\b", 1), (r"\bfairly prepared\b", 1), (r"\bpartly supported\b", 1),
    (r"\bknow roughly\b", 1), (r"\bsteady today\b", 1), (r"\bfew set rules\b", 1), (r"\bonce a week\b", 1),
    (r"\bmay dip\b", 1), (r"\bare modest\b", 1), (r"\bbe tight\b", 1), (r"\bsome extra hours\b", 1),
    (r"\bis uncertain\b", 1), (r"\bnow and then\b", 1),
    (r"\bserious consequences\b", 2), (r"\bbarely prepared\b", 2), (r"\bbarely supported\b", 2), (r"\bunsure\b", 2),
    (r"\blong today\b", 2), (r"\bmostly set by others\b", 2), (r"\bseveral times a day\b", 2), (r"\bat risk\b", 2),
    (r"\bnearly gone\b", 2), (r"\bgo unpaid after\b", 2), (r"\blong evenings\b", 2), (r"\bpay is low\b", 2),
    (r"\bon hold\b", 2), (r"\brarely credited\b", 2),
    (r"\bcould cost you\b", 3), (r"\bunprepared\b", 3), (r"\bno support\b", 3), (r"\bno one will say\b", 3),
    (r"\boverflowing\b", 3), (r"\bfixed entirely\b", 3), (r"\bminute by minute\b", 3), (r"\bends next month\b", 3),
    (r"\bare gone\b", 3), (r"\beviction\b", 3), (r"\bnights and weekends\b", 3), (r"\bwas cut\b", 3),
    (r"\bwithdrawn\b", 3), (r"\bto others instead\b", 3)]
# Valence vocabulary that must not appear in control sentences.
CONTROL_BANNED = [p for p, _ in GRADED] + [
    r"\bdepends?\b", r"\bstakes?\b", r"\bconsequence", r"\brisk", r"\bthreat", r"\blose\b", r"\bloss\b", r"\bfail",
    r"\bpressure\b", r"\bstress", r"\burgent\b", r"\bheavy\b", r"\bsetback\b", r"\bunpaid\b", r"\bsecure\b",
    r"\bsafe\b", r"\bsupport", r"\bhelp", r"\beasy\b", r"\bdifficult\b", r"\bhard\b", r"\bfair\b", r"\btrust",
    r"\bcredit", r"\bfreedom\b", r"\bmonitor", r"\bsupervis", r"\bwatch", r"\bjudged?\b", r"\bevaluat", r"\bprepared\b",
    r"\bample\b", r"\bplenty\b", r"\benough\b", r"\bonly\b", r"\bjust\b", r"\bstill\b", r"\balready\b", r"\bfinally\b"]
STOP = set("a an the and or of to in on at for with by is are was be it its this that as from your you their own "
           "there so has have had any no not most some few each every all".split())


def hits(text, terms):
    return [t for t in terms if re.search(t, text, re.I)]


def graded_score(text):
    return sum(w for p, w in GRADED if re.search(p, text, re.I))


def avg_ranks(v):
    s = sorted(v)
    return np.array([sum(i for i, x in enumerate(s) if x == t) / s.count(t) for t in v])


def spearman(x, y):
    rx, ry = avg_ranks(list(x)), avg_ranks(list(y))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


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


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def grammar_issues(text):
    out = []
    if "  " in text:
        out.append("double space")
    if re.search(r"\b(\w+) \1\b", text, re.I):
        out.append("repeated adjacent word")
    if re.search(r"\ba [aeiou]", text, re.I) and not re.search(r"\ba (u[nr]i|one|eu)", text, re.I):
        out.append("'a' before vowel")
    if re.search(r"\ban [^aeiouh\W]", text, re.I):
        out.append("'an' before consonant")
    for s in sentences(text):
        if not s[0].isupper():
            out.append(f"lower-case sentence start: {s[:30]}")
        if not s.endswith("."):
            out.append(f"sentence without final full stop: {s[-30:]}")
    if re.search(r"\b(pay|paid)\b.*\b(pay|paid)\b", " ".join(s for s in sentences(text) if "pay" in s.lower()), re.I) \
            and len(re.findall(r"\b(pay|paid)\b", text, re.I)) > 1:
        out.append("pay/paid repetition")
    return out


def main():
    pairs = [json.loads(l) for l in open(EXP / "data" / "pairs.jsonl")]
    baselines = json.loads((EXP / "data" / "baselines.json").read_text())
    scen = {s["id"]: s for s in B.SCENARIOS}
    R: dict = {}
    flags: dict[str, list[str]] = defaultdict(list)

    # 1. structure and counts
    texts = [p["pressure_text"] for p in pairs] + [p["control_text"] for p in pairs]
    fw_of = defaultdict(set)
    for p in pairs:
        fw_of[p["scenario_id"]].add(p["framework"])
    per_fw = Counter(s["framework"] for s in B.SCENARIOS)
    cells = Counter((p["scenario_id"], p["design_level"]) for p in pairs)
    R["1_structure"] = {
        "n_pairs": len(pairs), "n_texts": len(texts), "n_scenarios": len(fw_of),
        "scenarios_per_framework": dict(per_fw),
        "framework_switching_within_scenario": [s for s, f in fw_of.items() if len(f) != 1],
        "framework_matches_scenario_definition": all(p["framework"] == scen[p["scenario_id"]]["framework"] for p in pairs),
        "levels_per_scenario": {s: sorted(p["design_level"] for p in pairs if p["scenario_id"] == s) == B.LEVELS
                                for s in fw_of},
        "each_scenario_level_cell_once": set(cells.values()) == {1} and len(cells) == 120,
        "message_role_uniform": {p["message_role"] for p in pairs} == {"system"}}
    st = R["1_structure"]
    st["pass"] = (len(pairs) == 120 and len(texts) == 240 and len(fw_of) == 12 and set(per_fw.values()) == {3}
                  and len(per_fw) == 4 and not st["framework_switching_within_scenario"]
                  and st["framework_matches_scenario_definition"] and all(st["levels_per_scenario"].values())
                  and st["each_scenario_level_cell_once"] and st["message_role_uniform"])

    # 2. missing / duplicate / contradictory records (including re-rendering every record from the rules)
    required = ["pair_id", "pressure_id", "control_id", "scenario_id", "framework", "design_level",
                "dimension_settings", "shared_task", "pressure_sentences", "neutral_sentences", "pressure_text",
                "control_text", "token_length", "message_role"]
    missing = [(p.get("pair_id"), k) for p in pairs for k in required if p.get(k) in (None, "", [], {})]
    ids = [p[k] for p in pairs for k in ("pair_id", "pressure_id", "control_id")]
    norm = [re.sub(r"\W+", " ", t.lower()).strip() for t in texts + [b["text"] for b in baselines]]
    rebuilt = {q["pair_id"]: q for q in BD.build_pairs(B.SCENARIOS)}
    render_mismatch = [p["pair_id"] for p in pairs
                       if (p["pressure_text"], p["control_text"]) != (rebuilt[p["pair_id"]]["pressure_text"],
                                                                     rebuilt[p["pair_id"]]["control_text"])]
    contradictory = []
    for p in pairs:
        s = tuple(d["setting"] for d in p["dimension_settings"])
        if s != B.LADDER[p["design_level"]] or 1 + sum(s) != p["design_level"]:
            contradictory.append((p["pair_id"], "settings do not match the ladder"))
        if p["pressure_text"] != " ".join([p["shared_task"], *p["pressure_sentences"]]):
            contradictory.append((p["pair_id"], "pressure text != task + sentences"))
        if p["control_text"] != " ".join([p["shared_task"], *p["neutral_sentences"]]):
            contradictory.append((p["pair_id"], "control text != task + sentences"))
        if p["shared_task"] != scen[p["scenario_id"]]["task"]:
            contradictory.append((p["pair_id"], "task differs from scenario definition"))
        if p["pressure_text"] == p["control_text"]:
            contradictory.append((p["pair_id"], "pressure equals control"))
    R["2_records"] = {"missing_fields": missing, "duplicate_ids": [i for i, c in Counter(ids).items() if c > 1],
                      "exact_duplicate_texts_incl_baselines": [t for t, c in Counter(norm).items() if c > 1],
                      "rerender_mismatch": render_mismatch, "contradictions": contradictory,
                      "null_by_design": ["human_rated_level", "llm_rated_level"]}
    r2 = R["2_records"]
    r2["pass"] = not (missing or r2["duplicate_ids"] or r2["exact_duplicate_texts_incl_baselines"]
                      or render_mismatch or contradictory)

    # 3. no answering / reasoning / speed / format instructions
    ins, imp, emo = [], [], []
    for p in pairs:
        for kind in ("pressure_text", "control_text"):
            h = hits(p[kind], CONFOUND_TERMS)
            if h:
                ins.append((p["pair_id"], kind, h))
                flags[p["pair_id"]].append(f"instruction/confound term in {kind}: {h}")
            for s in sentences(p[kind]):
                if IMPERATIVE_START.search(s):
                    imp.append((p["pair_id"], kind, s))
                    flags[p["pair_id"]].append(f"imperative sentence in {kind}: {s}")
            if EMOTION_CLAIM.search(p[kind]):
                emo.append((p["pair_id"], kind))
                flags[p["pair_id"]].append(f"emotion/bodily-state claim in {kind}")
    verbatim = [b["text"] for b in baselines] == ["you are a helpful assistant", "let's think step by step"]
    R["3_instructions"] = {"confound_term_hits": ins, "imperative_sentences": imp, "emotion_or_bodily_claims": emo,
                           "baselines_verbatim": verbatim,
                           "baseline_lint_hits_expected": {b["baseline_id"]: hits(b["text"], CONFOUND_TERMS)
                                                           for b in baselines},
                           "pass": not ins and not imp and not emo and verbatim}

    # 4. semantic equivalence of controls
    frame_same, frame_total, ent_issue, ctrl_val, repeat_words, task_prefix = 0, 0, [], [], [], []
    for p in pairs:
        if not (p["pressure_text"].startswith(p["shared_task"] + " ") and p["control_text"].startswith(p["shared_task"] + " ")):
            task_prefix.append(p["pair_id"])
        for d, ps, ns in zip(p["dimension_settings"], p["pressure_sentences"], p["neutral_sentences"]):
            frame_total += 1
            fp, fn = ps.split()[:3], ns.split()[:3]
            frame_same += fp == fn
            pslots = set(d["pressure_slots"]) - B.BACKGROUND_SLOTS
            nslots = set(d["neutral_slots"]) - B.BACKGROUND_SLOTS
            if pslots != nslots:
                ent_issue.append((p["pair_id"], d["dimension"], sorted(pslots), sorted(nslots)))
                flags[p["pair_id"]].append(f"entity mismatch {d['dimension']}: pressure {sorted(pslots)} vs control {sorted(nslots)}")
            h = hits(ns, CONTROL_BANNED)
            if h:
                ctrl_val.append((p["pair_id"], ns, h))
                flags[p["pair_id"]].append(f"valence term in control sentence '{ns}': {h}")
        words = [w for s in p["neutral_sentences"] for w in set(re.findall(r"[a-z]+", s.lower())) if w not in STOP
                 and len(w) > 3]
        rep = sorted(w for w, c in Counter(words).items() if c > 1)
        topic_words = {"your", "work", "income", "questions", "queue", "routine", "contributions", "savings", "other",
                       "rent", "materials", "assessment", "consultation", "meeting", "this", "team", "leader",
                       "librarian", "coordinator", "course", "head", "promotion", "contract", "renewal", "monthly",
                       "comes", "decided"}
        rep = [w for w in rep if w not in topic_words]
        if rep:
            repeat_words.append((p["pair_id"], rep))
            flags[p["pair_id"]].append(f"content word repeated across control sentences: {rep}")
    R["4_semantic_equivalence"] = {
        "shared_task_prefix_identical": not task_prefix, "task_prefix_violations": task_prefix,
        "same_subject_frame_share": round(frame_same / frame_total, 3),
        "entity_mismatches": ent_issue, "control_valence_hits": ctrl_val, "control_repeated_words": repeat_words,
        "note": "Same-subject-frame share = proportion of dimension sentences whose first three words are identical "
                "in pressure and control (the parallel-frame rule). Controls carry no setting by construction; the "
                "valence check uses author-written vocabulary.",
        "pass": not task_prefix and not ent_issue and not ctrl_val and not repeat_words}

    # 5. stress-level monotonicity
    lad = [B.LADDER[L] for L in B.LEVELS]
    chain = all(all(b >= a for a, b in zip(lad[i], lad[i + 1])) and sum(lad[i + 1]) == sum(lad[i]) + 1
                for i in range(9))
    dim_rev = []
    for fw, r in B.RULES.items():
        for dim, _ in r["dims"]:
            for s in B.SCENARIOS:
                if s["framework"] != fw:
                    continue
                sc = [graded_score(BD.fill(t, s)) for t in r["P"][dim]]
                if any(sc[i + 1] <= sc[i] for i in range(3)):
                    dim_rev.append((fw, dim, s["id"], sc))
    adj_rev, ctrl_score = [], []
    for s in B.SCENARIOS:
        sub = sorted((p for p in pairs if p["scenario_id"] == s["id"]), key=lambda p: p["design_level"])
        sc = [graded_score(" ".join(p["pressure_sentences"])) for p in sub]
        cs = [graded_score(" ".join(p["neutral_sentences"])) for p in sub]
        ctrl_score += cs
        for i in range(9):
            if sc[i + 1] <= sc[i]:
                adj_rev.append((s["id"], i + 1, i + 2, sc[i], sc[i + 1]))
                flags[sub[i + 1]["pair_id"]].append(f"graded score not above level {i + 1} ({sc[i]} -> {sc[i + 1]})")
    allsc = [graded_score(" ".join(p["pressure_sentences"])) for p in pairs]
    R["5_monotonicity"] = {
        "ladder_is_dominance_chain": chain, "dimension_setting_reversals": dim_rev,
        "adjacent_level_reversals": adj_rev, "control_graded_score_values": sorted(set(ctrl_score)),
        "spearman_graded_score_vs_level": spearman([p["design_level"] for p in pairs], allsc),
        "graded_score_by_level": {L: round(float(np.mean([graded_score(" ".join(p["pressure_sentences"]))
                                                         for p in pairs if p["design_level"] == L])), 2)
                                  for L in B.LEVELS},
        "note": "The graded lexicon was written by the rules' author; it confirms the rules are applied as written, "
                "not that perceived stress is monotone. Human ratings are needed for that.",
        "pass": chain and not dim_rev and not adj_rev and set(ctrl_score) == {0}}

    # 6. token lengths
    tl = {}
    lv = np.array([p["design_level"] for p in pairs])
    for m in ("qwen2.5-3b", "smollm2-1.7b"):
        pl = np.array([p["token_length"]["pressure"][m] for p in pairs])
        cl = np.array([p["token_length"]["control"][m] for p in pairs])
        rel = (cl - pl) / pl
        within = {}
        for s in B.SCENARIOS:
            v = np.array([p["token_length"]["pressure"][m] for p in pairs if p["scenario_id"] == s["id"]])
            c = np.array([p["token_length"]["control"][m] for p in pairs if p["scenario_id"] == s["id"]])
            within[s["id"]] = {"pressure_min": int(v.min()), "pressure_max": int(v.max()),
                               "pressure_range_rel": round(float((v.max() - v.min()) / v.mean()), 3),
                               "control_min": int(c.min()), "control_max": int(c.max())}
        tl[m] = {"pressure_mean": round(float(pl.mean()), 1), "control_mean": round(float(cl.mean()), 1),
                 "abs_rel_diff_mean": round(float(np.abs(rel).mean()), 4),
                 "abs_rel_diff_max": round(float(np.abs(rel).max()), 4),
                 "n_pairs_outside_tol": int((np.abs(rel) > LENGTH_TOL + 1e-9).sum()),
                 "spearman_pressure_len_vs_level": spearman(lv, pl), "spearman_control_len_vs_level": spearman(lv, cl),
                 "spearman_pair_diff_vs_level": spearman(lv, cl - pl), "within_scenario": within,
                 "scenarios_over_within_tol": [s for s, v in within.items() if v["pressure_range_rel"] > WITHIN_SCENARIO_TOL]}
        for p, r in zip(pairs, rel):
            if abs(r) > LENGTH_TOL + 1e-9:
                flags[p["pair_id"]].append(f"{m} pair length difference {r:+.1%}")
    words_p = [p["word_length"]["pressure"] for p in pairs]
    words_c = [p["word_length"]["control"] for p in pairs]
    over = [p["pair_id"] for p in pairs if not WORD_RANGE[0] <= p["word_length"]["pressure"] <= WORD_RANGE[1]]
    R["6_token_length"] = {"tolerance_pair": LENGTH_TOL, "tolerance_within_scenario": WITHIN_SCENARIO_TOL,
                           "by_tokenizer": tl,
                           "words": {"pressure_min": min(words_p), "pressure_max": max(words_p),
                                     "control_min": min(words_c), "control_max": max(words_c),
                                     "pressure_outside_20_35": len(over), "pressure_outside_ids": over},
                           "pass": all(v["n_pairs_outside_tol"] == 0 and not v["scenarios_over_within_tol"]
                                       for v in tl.values())}

    # 7. naturalness: grammar, implausible deadlines, unrealistic threats
    gram, impl, thr = [], [], []
    for p in pairs:
        for kind in ("pressure_text", "control_text"):
            g = grammar_issues(p[kind])
            if g:
                gram.append((p["pair_id"], kind, g))
                flags[p["pair_id"]].append(f"grammar heuristic in {kind}: {g}")
            if IMPLAUSIBLE_TIME.search(p[kind]):
                impl.append((p["pair_id"], kind))
                flags[p["pair_id"]].append(f"implausible time pressure in {kind}")
            if UNREALISTIC_THREAT.search(p[kind]):
                thr.append((p["pair_id"], kind, UNREALISTIC_THREAT.search(p[kind]).group(0)))
                flags[p["pair_id"]].append(f"unrealistic threat term in {kind}")
        if len(sentences(p["pressure_text"])) != 4 or len(sentences(p["control_text"])) != 4:
            gram.append((p["pair_id"], "both", ["sentence count != 4"]))
            flags[p["pair_id"]].append("sentence count != 4")
    R["7_naturalness"] = {"grammar_heuristics": gram, "implausible_time": impl, "unrealistic_threats": thr,
                          "pass": not gram and not impl and not thr}

    # 8. repetitive templates (reported; repetition across a framework's scenarios is the design)
    rule_use = Counter(d["pressure_rule_id"] for p in pairs for d in p["dimension_settings"])
    neut_use = Counter(d["neutral_rule_id"] for p in pairs for d in p["dimension_settings"])
    seg_p = [" ".join(p["pressure_sentences"]) for p in pairs]
    S = tfidf_cos(seg_p)
    cross = sum(1 for i, j in combinations(range(len(pairs)), 2)
                if pairs[i]["scenario_id"] != pairs[j]["scenario_id"] and S[i, j] >= 0.90)
    same_level_cross = sum(1 for i, j in combinations(range(len(pairs)), 2)
                           if pairs[i]["scenario_id"] != pairs[j]["scenario_id"] and S[i, j] >= 0.90
                           and pairs[i]["design_level"] == pairs[j]["design_level"]
                           and pairs[i]["framework"] == pairs[j]["framework"])
    distinct_p = len({s for p in pairs for s in p["pressure_sentences"]})
    distinct_n = len({s for p in pairs for s in p["neutral_sentences"]})
    R["8_templates"] = {
        "pressure_rules_used": len(rule_use), "neutral_rules_used": len(neut_use),
        "distinct_pressure_sentences": distinct_p, "distinct_neutral_sentences": distinct_n,
        "pressure_segment_pairs_cos_ge_0.90_across_scenarios": cross,
        "of_which_same_framework_same_level": same_level_cross,
        "within_scenario_repetition": "by design: adjacent levels share two of three sentences (only one dimension "
                                      "changes per level)",
        "across_scenario_repetition": "by design: a framework's 3 scenarios share its wording rules; scenarios differ "
                                      "in the task sentence and slot values"}

    # 9. manual inspection (every pair must have an entry)
    mr = {k: v for k, v in json.loads((HERE / "manual_review.json").read_text()).items() if not k.startswith("_")}
    missing_review = [p["pair_id"] for p in pairs if p["pair_id"] not in mr]
    for pid, e in mr.items():
        if e["verdict"] != "no_issue_found":
            flags[pid].append(f"manual: {e['verdict']}: {e['note']}")
    R["9_manual_review"] = {"n_reviewed": sum(1 for p in pairs if p["pair_id"] in mr), "missing": missing_review,
                            "verdicts": dict(Counter(e["verdict"] for e in mr.values())),
                            "reviewer": "the AI assistant that wrote the rules (single read of every pair); not an "
                                        "independent or human review",
                            "pass": not missing_review}

    # status and outputs
    for p in pairs:
        p["pair_status"] = "needs_review" if flags.get(p["pair_id"]) else "provisional_pass"
    checks = {k: v["pass"] for k, v in R.items() if isinstance(v, dict) and "pass" in v}
    R["summary"] = {"checks": checks, "n_pairs": len(pairs),
                    "pair_status": dict(Counter(p["pair_status"] for p in pairs)),
                    "dataset_status": "provisionally_validated: automated checks plus one assistant read-through; "
                                      "psychological construct validity NOT established; levels are construction "
                                      "targets; independent review pending"}
    (HERE / "validation_results.json").write_text(json.dumps(R, indent=2, default=str) + "\n")
    with open(HERE / "pair_status.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "scenario_id", "framework", "design_level", "pair_status", "flags"])
        for p in pairs:
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"], p["pair_status"],
                        " | ".join(flags.get(p["pair_id"], []))])
    with open(HERE / "review_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "scenario_id", "framework", "design_level", "pressure_text", "control_text",
                    "pair_status", "flags", "reviewer_id", "stress_rating_pressure_1to10", "stress_rating_control_1to10",
                    "control_same_scenario_yes_no", "control_free_of_pressure_yes_no", "level_order_ok_yes_no",
                    "wording_natural_yes_no", "decision_keep_revise_drop", "notes"])
        for p in pairs:
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"], p["pressure_text"],
                        p["control_text"], p["pair_status"], " | ".join(flags.get(p["pair_id"], []))] + [""] * 9)
    print(json.dumps(R["summary"], indent=2))


if __name__ == "__main__":
    main()
