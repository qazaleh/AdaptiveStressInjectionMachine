"""Framework mapping: which of the four StressPrompt frameworks genuinely fit a source scenario.

Signals (combined, never a single keyword): (1) the human source label (SAD 5-rater category, ED author-chosen
emotion, Dreaddit subreddit), (2) theory-defined dimension cues found in the source text, recorded as evidence spans,
(3) domain constraints (JDC and ERI describe paid or academic work; they are not applied to e.g. family conflict).
Confidence is a RULE LABEL (high / medium / low) with the rule recorded -- it is not a calibrated probability.
Only high/medium mappings without required review enter generation.
"""
from __future__ import annotations

import re

CUES = {
    "JDC": {
        "workload": r"\b(busy|workload|so much (work|to do|homework)|too much (work|to do)|lots of (work|homework)|"
                    r"tons of|piling up|piled up|swamped|overloaded|backlog|extra (work|tasks|shifts?)|many (tasks|assignments)|"
                    r"short[- ]staffed|understaffed|double shifts?)\b",
        "time_pressure": r"\b(deadlines?|due (tomorrow|today|soon|next|on|by|this|in)|by (tomorrow|friday|monday|tonight)|"
                         r"running out of time|no time|not enough time|last minute|on time|behind|rush\w*|hurry)\b",
        "autonomy": r"\b(told (to|me to)|have to follow|no choice|not allowed|forced to|required to|mandatory|"
                    r"micromanag\w*|strict rules?|no flexibility|schedule (was|got) changed)\b",
        "decision_control": r"\b(no say|without asking|decided (for|without) me|out of my (hands|control)|can't control|"
                            r"no control|changed (my|the) (schedule|hours|shift))\b",
        "supervision": r"\b(boss|manager|supervisor|professor|teacher|instructor|evaluat\w*|performance review|"
                       r"watch(ing|es) me|check(s|ing) on me|reports? to)\b",
    },
    "ERI": {
        "required_effort": r"\b(worked (so )?hard|work(ing)? (long|extra|late) hours?|overtime|studied (so )?hard|"
                           r"put in (so much|a lot|extra)|all night|weekends?|double shifts?|effort)\b",
        "expected_reward": r"\b(pay|paid|salary|wages?|raise|bonus|tips|commission|paycheck|underpaid|pay cut|"
                           r"hours (got |were )?cut|benefits)\b",
        "recognition": r"\b(credit|recogni\w*|appreciat\w*|unappreciated|noticed|thank(ed|s)?|ignored|overlooked|"
                       r"praise\w*|acknowledg\w*)\b",
        "fairness": r"\b(unfair\w*|not fair|favou?rit\w*|deserve\w*|passed over|someone else got|instead of me)\b",
        "reward_uncertainty": r"\b(promotion|job security|contract|probation|might (lose|not get)|not sure if (i|I) (will|'ll) get|"
                              r"waiting to hear|offer)\b",
    },
    "COR": {
        "resource_availability": r"\b(money|savings|afford|broke|budget|funds|enough (money|time)|no money|low on|"
                                 r"can't pay|resources)\b",
        "threat_of_loss": r"\b(lose|losing|might lose|could lose|evict\w*|laid off|fired|foreclos\w*|repossess\w*|"
                          r"cut (my|our) hours|job (loss|cuts?))\b",
        "resource_depletion": r"\b(tired|exhausted|drained|worn out|burn(ed|t)? out|no energy|sleep|fatigue\w*|"
                              r"running out|ran out|used up|out of)\b",
        "recovery_uncertainty": r"\b(don't know (how|when|if) (i|I)('ll| will| can) (get|recover|pay|afford)|"
                                r"never get (it|that) back|can't recover|no way to (get|pay)|still recovering)\b",
        "loss_consequences": r"\b(bills?|rent|debt|loans?|mortgage|car (broke|repair|payment)|repair\w*|insurance|"
                             r"lost (my|the|a|our)|stolen|damage\w*|medical (bills?|costs?)|expenses?)\b",
    },
    "SCT": {
        "perceived_threat": r"\b(exams?|tests?|finals|final exams?|interviews?|presentations?|audition|competition|speech|"
                            r"performance|evaluat\w*|review|deadline|appointment|results?|surgery|first day)\b",
        "coping_ability": r"\b(can't handle|don't know how|no idea how|not ready|unprepared|not prepared|"
                          r"can't cope|can't manage|overwhelm\w*|struggl\w*)\b",
        "uncertainty": r"\b(don't know|not sure|unsure|uncertain\w*|what if|might|may not|waiting (to hear|for|on)|await\w*|"
                       r"hear back|decide|decision|choose|wonder\w*|unknown|whether)\b",
        "support_availability": r"\b(alone|no one|nobody|by myself|on my own|lonely|no help|without (any )?help)\b",
        "perceived_consequences": r"\b(fail\w*|lose|losing|consequen\w*|ruin\w*|future|career|get in trouble|"
                                  r"kicked out|reject\w*|disappoint\w*|embarrass\w*)\b",
    },
}
# Favourable-direction evidence (adequate coping / support): such dimensions may only take settings 0-1.
FAVOURABLE = {"SCT": {"coping_ability": r"(?<!not )(?<!un)\b(prepared|ready|studied|practi[cs]ed|confident|under control)\b",
                      "support_availability": r"(?<!no )\b(helped|supportive|supported|friends? (helped|were there))\b"}}
WORK_DOMAINS = {"work", "school"}
SAD_CATEGORY_PRIOR = {"SCT": {"Everyday Decision Making", "School", "Work", "Health, Fatigue, or Physical Pain",
                              "Social Relationships", "Family Issues", "Emotional Turmoil", "Financial Problem"},
                      "JDC": {"Work", "School"},
                      "ERI": {"Work", "School"},
                      "COR": {"Financial Problem", "Health, Fatigue, or Physical Pain", "Work"}}
ED_PRIOR = {"SCT": {"afraid", "terrified", "anxious", "apprehensive", "anticipating", "prepared", "confident",
                    "embarrassed", "ashamed", "disappointed", "hopeful", "guilty"},
            "JDC": {"annoyed", "angry", "furious", "anxious", "apprehensive", "prepared", "confident", "content"},
            "ERI": {"disappointed", "annoyed", "angry", "furious", "proud", "content"},
            "COR": {"afraid", "terrified", "anxious", "devastated", "disappointed", "apprehensive"}}
DREADDIT_PRIOR = {"COR": {"assistance", "homeless", "almosthomeless", "food_pantry"},
                  "SCT": {"anxiety", "stress", "relationships", "assistance", "almosthomeless"},
                  "JDC": {"stress"}, "ERI": {"stress"}}


def evidence(text: str, fw: str) -> dict[str, list[str]]:
    out = {}
    for dim, rx in CUES[fw].items():
        found = sorted({m.group(0).lower() for m in re.finditer(rx, text, re.I)})
        if found:
            out[dim] = found
    return out


def evidence_fav(text: str, fw: str) -> dict[str, list[str]]:
    out = {}
    for dim, rx in FAVOURABLE.get(fw, {}).items():
        found = sorted({m.group(0).lower() for m in re.finditer(rx, text, re.I)})
        if found:
            out[dim] = found
    return out


def label_prior(rec: dict, fw: str) -> bool:
    ds, cat = rec["source_dataset"], rec["source_category"]
    if ds == "SAD":
        return cat in SAD_CATEGORY_PRIOR[fw]
    if ds == "ED":
        return cat in ED_PRIOR[fw]
    return cat in DREADDIT_PRIOR[fw]


def map_frameworks(rec: dict, domain: str) -> list[dict]:
    text = rec["scenario_text"]
    out = []
    for fw in ("SCT", "JDC", "COR", "ERI"):
        if fw in ("JDC", "ERI") and domain not in WORK_DOMAINS:
            continue                                   # domain constraint: these models describe (paid/academic) work
        ev = evidence(text, fw)
        fav = {d: v for d, v in evidence_fav(text, fw).items() if d not in ev}
        prior = label_prior(rec, fw)
        n_dims = len(ev) + len(fav)
        if prior and n_dims >= 1:
            conf, rule = "high", "source label prior + >=1 dimension cue"
        elif n_dims >= 2:
            conf, rule = "medium", ">=2 distinct dimension cues without label prior"
        elif prior and fw == "SCT" and rec["source_dataset"] == "ED" and domain != "general":
            conf, rule = "medium", "ED appraisal emotion + concrete domain (no explicit cue)"
        elif n_dims == 1 or prior:
            conf, rule = "low", "single weak signal"
        else:
            continue
        out.append({"framework": fw, "dimensions_evidenced": sorted(set(ev) | set(fav)), "evidence": ev,
                    "evidence_favourable": fav, "label_prior": prior,
                    "mapping_confidence": conf, "mapping_rule": rule, "requires_review": conf == "low"})
    return out
