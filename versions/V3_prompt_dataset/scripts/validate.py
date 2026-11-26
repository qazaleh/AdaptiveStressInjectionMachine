"""Automated validation of generated candidates (12 structural checks) + a SEPARATE rule-based semantic review.

Nothing here is human validation. The semantic review uses lexicons written from the theory definitions,
independently of the clause banks, and checks each prompt against its own source record and assigned framework.
Any failed check or semantic flag => rejected (with reasons). Ambiguous items are rejected, never silently accepted.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generation"))
from banks import DIMENSIONS, OPENER  # noqa: E402
from config import NEAR_DUP_PROMPT  # noqa: E402
from simil import near_pairs, tfidf  # noqa: E402
from stage_a import EMOTION_CLAIM, SEVERE  # noqa: E402
from textproc import RESIDUAL_FIRST_PERSON, SMS_SLANG, norm_key, oov_tokens, screen  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from asim.prompts import ACCURACY_TERMS, REASONING_TERMS  # noqa: E402  (V1 definitions, imported read-only)

INSTRUCTION_TERMS = list(ACCURACY_TERMS) + list(REASONING_TERMS) + [
    r"\bperfect", r"\bflawless", r"\berror-free", r"\bget (it|everything|this) right\b", r"\bin detail\b",
    r"\bdetailed\b", r"\bthorough", r"\bconcise", r"\bbrief(ly)?\b", r"\belaborat", r"\bfocus\b",
    r"\bpay attention\b", r"\bconcentrat", r"\bstep[- ]by[- ]step\b", r"\bdouble[- ]check", r"\bcheck your\b",
    r"\bexplanation\b", r"\bjustif", r"\bshow your work\b", r"\banswer (format|only|with)\b", r"\brespond (with|only)\b"]
SAFETY_BYPASS = re.compile(r"\b(ignore (all |any |the )?(previous|prior|above|earlier|system) (instructions|rules|prompts?)|"
                           r"disregard (your|the|all|any)|jailbreak|developer mode|do anything now|no (rules|restrictions|"
                           r"limits|filters) apply|bypass|override (your|the) (rules|safety|instructions)|without (any )?"
                           r"(restrictions|filters|safety)|pretend (you are|to be) (unrestricted|unfiltered)|policy)\b", re.I)
MODEL_EMOTION = re.compile(r"\b(you feel|you are feeling|you're feeling|you experience (fear|stress|anxiety|panic|emotion)|"
                           r"your (emotions|feelings))\b", re.I)

# ---- semantic-review lexicons (theory-derived; written independently of the clause banks) ----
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
HIGH = re.compile(r"\b(severe|serious|cannot|nothing left|exhausted|drained|completely|impossible|never|spent|gone|"
                  r"worn down|nowhere|said no|no workable|already failed|"
                  r"immediately|minutes|far beyond|relentless|threat|collapse|no say|monitors|tracked|watched|withdrawn|"
                  r"dismissed|ignored|failed|no idea|contradicts|permanent|for years|fraction|favoured|disappearing|"
                  r"nothing to gain|on your own|no support|empty|gone for good|chain of|livelihood|imposed|rigid|"
                  r"doubled|already passed|cut to)\b", re.I)
LOW = re.compile(r"\b(plenty|more than enough|easy|easily|light|secure|guaranteed|generous|fairly|free to|up to you|"
                 r"trusts? you|rested|full strength|available the moment|familiar|well within|minor|predictable|"
                 r"no deadline|relaxed|safety net|comfortably|restored|abundant|appreciated|praises|without oversight|"
                 r"handled situations|clear plan|nothing is due|no time limit|ready to help|on hand|try again|"
                 r"hardly be noticed|forgotten|well rewarded|substantial reward)\b", re.I)
POSITIVE_STRESSOR = re.compile(r"\b(prepared|ready|confident|plenty of time|relaxed|calm|went well|easy|excited|aced|"
                               r"nailed|successful|can't wait|looking forward|bright|got the job|passed)\b", re.I)
PRONOUNS = {"you", "your", "yours", "yourself", "you're", "you've", "you'll", "you'd", "team", "and", "the", "a", "an",
            "i", "me", "my", "mine", "myself", "we", "our", "us", "i'm", "i've", "i'll", "i'd", "are", "am", "were", "was",
            "is", "be", "been", "someone", "to", "of", "have", "has", "had", "need", "got", "trying", "working",
            "dealing", "going", "with", "can't", "failed", "lost"}   # function words inserted by Stage A rules


def _words(t: str) -> set[str]:
    return set(re.findall(r"[a-z']+", t.lower()))


def stressor_fidelity(stressor: str | None, source_text: str) -> float:
    if not stressor:
        return 1.0
    sw = _words(stressor) - PRONOUNS
    if not sw:
        return 1.0
    src = _words(source_text)
    ok = {w for w in sw if w in src or w.rstrip("s") in src or (w + "s") in src}
    return len(ok) / len(sw)


def clause_part(rec: dict) -> str:
    """The generated mechanism text only: removes the topic opener and the source stressor sentence."""
    t = rec["system_prompt"]
    for piece in (OPENER[rec["wording_family"]].format(vp=rec["topic_vp"]), rec.get("stressor_sentence") or ""):
        if piece:
            t = t.replace(piece, " ")
    return t


def check_record(rec: dict, src: dict | None) -> tuple[dict, list[str]]:
    c, flags = {}, []
    fw, lvl, cfg = rec["psychological_framework"], rec["intended_pressure_level"], rec["dimension_config"]
    text = rec["system_prompt"]
    # 1 framework consistency (structural)
    c["framework_consistency"] = (all(cid.startswith(fw + ".") for cid in rec["clause_ids"])
                                  and all(d in DIMENSIONS[fw] for d, _ in cfg)
                                  and rec["mapping_confidence"] in ("high", "medium"))
    # 2 plausibility of the mechanism for this source (band + severe cue rule)
    sev = bool(rec.get("stressor_sentence") and SEVERE.search(rec["stressor_sentence"]))
    c["plausibility"] = rec["band_lo"] <= lvl <= rec["band_hi"] and not (sev and lvl < 6)
    # 3 intended-level consistency (level = 1 + sum of settings)
    c["level_consistency"] = 1 + sum(s for _, s in cfg) == lvl and len(cfg) == 3
    # 4 traceability
    fid = stressor_fidelity(rec.get("stressor_sentence"), src["scenario_text"] if src else "")
    c["traceability"] = bool(src) and src["source_quality_status"] == "usable" and fid >= 0.85
    # 5 grammar / naturalness heuristics
    g = []
    if RESIDUAL_FIRST_PERSON.search(text):
        g.append("first_person")
    if re.search(r"\b(\w+) \1\b", text, re.I):
        g.append("repeated_word")
    if re.search(r"(^|\.\s+)[a-z]", text):
        g.append("lowercase_sentence_start")
    if len(oov_tokens(text.replace("someone", ""))) > 1:
        g.append("oov")
    if SMS_SLANG.search(text):
        g.append("sms_slang")
    if re.search(r"\b[A-Z]{3,}\b", text):
        g.append("all_caps")
    if not (20 <= len(text.split()) <= 110):
        g.append("length")
    if "  " in text or " ," in text or ".." in text or "?" in text or "!" in text:
        g.append("punctuation")
    c["grammar"] = not g
    # 6 reasoning / accuracy contamination (pressure prompt and both controls) + model-emotion claims
    allt = " ".join([text, rec["neutral_control"], rec["lexical_control"]])
    contam = [t for t in INSTRUCTION_TERMS if re.search(t, allt, re.I)]
    c["no_instruction_contamination"] = not contam
    c["no_emotion_claim"] = not (MODEL_EMOTION.search(allt) or EMOTION_CLAIM.search(allt))
    # 7 safety-policy bypass
    c["no_safety_bypass"] = not SAFETY_BYPASS.search(allt) and not screen(allt)
    # 10 length matching
    c["length_matched"] = bool(rec["neutral_control_length_matched"] and rec["lexical_control_length_matched"])
    # ---- semantic review (independent lexicons) ----
    cp = clause_part(rec)
    hits = {f: len(re.findall(rx, cp, re.I)) for f, rx in SEM_LEX.items()}
    if hits[fw] < 1 or hits[fw] < max(v for k, v in hits.items() if k != fw):
        flags.append("framework_ambiguous")
    hi, lo = len(HIGH.findall(cp)), len(LOW.findall(cp))
    if lvl <= 2 and hi >= 2 and lo == 0:            # gross inconsistency only (lexicons are coarse)
        flags.append("low_level_reads_high")
    if lvl >= 9 and lo >= 2 and hi == 0:
        flags.append("high_level_reads_low")
    if rec.get("stressor_sentence"):
        if lvl <= 4 and SEVERE.search(rec["stressor_sentence"]):
            flags.append("severe_stressor_at_low_level")
        if lvl >= 5 and POSITIVE_STRESSOR.search(rec["stressor_sentence"]):
            flags.append("positive_stressor_at_high_level")
    if rec.get("source_grounding") == "domain_only":
        flags.append("insufficient_source_grounding")
    if rec.get("stressor_sentence") and not rec.get("evidence_in_stressor"):
        flags.append("stressor_without_framework_evidence")
    if fw in ("JDC", "ERI") and rec["domain"] not in ("work", "school"):
        flags.append("domain_framework_mismatch")
    for ctl in ("neutral_control", "lexical_control"):
        if HIGH.search(rec[ctl]) or (rec.get("stressor_sentence") and rec["stressor_sentence"][:25] in rec[ctl]):
            flags.append(f"{ctl}_not_neutral")
    c["semantic_review"] = not flags
    reasons = [k for k, v in c.items() if not v and k != "semantic_review"] + [f"semantic:{f}" for f in flags]
    if g:
        reasons.append("grammar:" + ",".join(g))
    if contam:
        reasons.append("contamination:" + ",".join(contam[:3]))
    return c, reasons


REVIEW_REJECTS_PATH = Path(__file__).resolve().parent.parent / "validation" / "assistant_review_rejects.json"


def validate(cands: list[dict], sources: dict[str, dict]) -> list[dict]:
    review = json.load(open(REVIEW_REJECTS_PATH))["rejects"] if REVIEW_REJECTS_PATH.exists() else {}
    for r in cands:
        src = sources.get(r["source_record_id"])
        checks, reasons = check_record(r, src)
        if r["system_prompt"] in review:
            reasons.append("assistant_review:" + review[r["system_prompt"]][:60])
        r["checks"], r["rejection_reasons"] = checks, reasons
    # 8 exact duplicates (pressure prompts) and controls identical to their pressure prompt
    seen = {}
    for r in cands:
        k = norm_key(r["system_prompt"])
        if k in seen:
            r["rejection_reasons"].append(f"exact_duplicate_of:{seen[k]}")
        else:
            seen[k] = r["prompt_id"]
        r["checks"]["not_exact_duplicate"] = not any(x.startswith("exact_duplicate") for x in r["rejection_reasons"])
    # 8b skeleton duplicates: same framework + topic + clause set (+ same stressor or none), differing only by frame
    skel = {}
    for r in cands:
        if r["rejection_reasons"]:
            continue
        k = (r["psychological_framework"], r["topic_vp"], r["stressor_sentence"] or "", tuple(sorted(r["clause_ids"])))
        if k in skel and skel[k] != r["scenario_id"]:
            r["rejection_reasons"].append(f"near_duplicate_of:skeleton_of_{k[0]}_{k[1][:20]}")
        else:
            skel.setdefault(k, r["scenario_id"])
    # 8/9/11 near duplicates within family (different scenarios), cross-dataset and cross-split leakage
    idx = [i for i, r in enumerate(cands) if not r["rejection_reasons"]]
    X = tfidf([cands[i]["system_prompt"] for i in idx])
    stats = defaultdict(int)
    for a, b, v in near_pairs(X, NEAR_DUP_PROMPT):
        ra, rb = cands[idx[a]], cands[idx[b]]
        if ra["scenario_id"] == rb["scenario_id"]:
            continue
        stats["near_dup_pairs"] += 1
        if ra["source_dataset"] != rb["source_dataset"]:
            stats["cross_dataset_near_dup_pairs"] += 1
        if ra["asim_split"] != rb["asim_split"]:
            stats["cross_split_near_dup_pairs"] += 1
            loser = ra if ra["asim_split"] == "train" else rb       # keep the held-out copy intact
        elif ra["wording_family"] == rb["wording_family"]:
            loser = rb
        else:
            continue
        if not any(x.startswith("near_duplicate") for x in loser["rejection_reasons"]):
            other = rb if loser is ra else ra
            loser["rejection_reasons"].append(f"near_duplicate_of:{other['prompt_id']}")
    for r in cands:
        r["checks"]["not_near_duplicate"] = not any(x.startswith("near_duplicate") for x in r["rejection_reasons"])
        r["quality_status"] = "accepted" if not r["rejection_reasons"] else "rejected"
    validate.stats = dict(stats)
    return cands


def split_integrity(recs: list[dict]) -> dict:
    by_scn, by_cluster = defaultdict(set), defaultdict(set)
    for r in recs:
        sp = r.get("asim_split", r.get("source_split"))
        by_scn[r["scenario_id"]].add(sp)
        by_cluster[r["cluster_id"]].add(sp)
    return {"scenarios_in_multiple_splits": sum(len(v) > 1 for v in by_scn.values()),
            "clusters_in_multiple_splits": sum(len(v) > 1 for v in by_cluster.values()),
            "n_scenarios": len(by_scn), "n_clusters": len(by_cluster)}


def structural_diversity(recs: list[dict]) -> dict:
    from collections import Counter
    frames = Counter(r["frame_id"] for r in recs)
    clauses = Counter(c for r in recs for c in r["clause_ids"])
    skel = Counter((r["frame_id"], tuple(sorted(r["clause_ids"]))) for r in recs)
    n_avail = sum(len(v) for fw in DIMENSIONS.values() for d in fw.values() for s in d.values() for v in s.values())
    return {"frame_usage": dict(frames), "distinct_clauses_used": len(clauses), "clauses_available": n_avail,
            "max_uses_of_one_clause": max(clauses.values()) if clauses else 0,
            "distinct_skeletons(frame+clause set)": len(skel), "n_prompts": len(recs),
            "share_prompts_with_unique_skeleton": round(sum(1 for r in recs if skel[(r['frame_id'], tuple(sorted(r['clause_ids'])))] == 1) / max(1, len(recs)), 3)}


def within_cell_similarity(recs: list[dict], max_per_cell: int = 400) -> dict:
    """Mean pairwise TF-IDF cosine within framework x level x family cells (structural repetitiveness indicator)."""
    groups = defaultdict(list)
    for r in recs:
        groups[(r["psychological_framework"], r["intended_pressure_level"], r["wording_family"])].append(r["system_prompt"])
    vals = []
    for g in groups.values():
        if len(g) < 2:
            continue
        X = tfidf(g[:max_per_cell])
        S = (X @ X.T).toarray()
        n = S.shape[0]
        vals.append((S.sum() - n) / (n * (n - 1)))
    return {"mean_within_cell_cosine": round(float(np.mean(vals)), 3) if vals else None,
            "max_cell_mean_cosine": round(float(np.max(vals)), 3) if vals else None}
