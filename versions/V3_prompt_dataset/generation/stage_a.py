"""Stage A: reconstruct each usable source scenario into an operational context addressed to the model.

Outputs per scenario: topic verb phrase (neutral context shared with controls), domain, optional source-stressor
sentence in the second person (emotion statements removed, identities generalised), construction level band.
All rules are deterministic; every decision is recorded so a reviewer can trace it back to the source text.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapping import CUES  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from textproc import (DANGLING_END, FIRST_PLURAL, RESIDUAL_FIRST_PERSON, SMS_SLANG, oov_tokens, screen, sentence_case,  # noqa: E402
                      split_sentences, strip_emotion, to_second_person)

# (pattern, neutral verb phrase, domain). Ordered: specific before general.
TOPICS = [
    (r"\bdriv(ing|er'?s) (test|exam|license)", "dealing with a driving test", "general"),
    (r"\bjob interviews?\b|\binterview(ing)? for (a|the|my) (new )?(job|position|role)", "dealing with a job interview", "work"),
    (r"\b(finals?|midterms?|exams?)\b", "dealing with an exam", "school"),
    (r"\b(thesis|dissertation)\b", "writing a thesis", "school"),
    (r"\b(essays?|term papers?|research papers?)\b", "writing an essay", "school"),
    (r"\b(homework|assignments?|coursework)\b", "completing an assignment", "school"),
    (r"\b(grades?|gpa|report card)\b", "keeping your course grades up", "school"),
    (r"\b(college|university|grad school) applications?\b|\bapply(ing)? (to|for) (college|university|grad school)", "completing a college application", "school"),
    (r"\b(medical|blood|lab) tests?\b|\b(eye|medical|physical|dental) exams?\b", "attending a medical appointment", "health"),
    (r"\b(quiz|tests?)\b", "dealing with a test", "school"),
    (r"\bpresentations?\b", "dealing with a presentation", "work"),
    (r"\breports?\b", "finishing a report", "work"),
    (r"\bmeetings?\b", "getting ready for a meeting", "work"),
    (r"\b(clients?|customers?)\b", "handling client requests", "work"),
    (r"\bprojects?\b", "working on a project", "work"),
    (r"\bshifts?\b", "working a shift", "work"),
    (r"\bpromotions?\b", "dealing with a promotion decision", "work"),
    (r"\b(new job|first day (at|of) (work|the job|my (new )?job)|start(ing)? (a|my) (new )?job)\b", "settling into a new job", "work"),
    (r"\binterviews?\b", "dealing with an interview", "work"),
    (r"\b(raise|salary|paycheck|wages?|pay cut|underpaid)\b", "waiting on a pay decision", "work"),
    (r"\b(boss|manager|supervisor)\b", "completing tasks for your manager", "work"),
    (r"\b(coworkers?|co-workers?|colleagues?)\b", "working with colleagues on a shared task", "work"),
    (r"\bdeadlines?\b", "working toward a deadline", "work"),
    (r"\b(class|classes|course|semester|professor|lecture|teacher)\b", "keeping up with coursework", "school"),
    (r"\b(school|college|university|studying|study)\b", "keeping up with schoolwork", "school"),
    (r"\b(job|work|office|career)\b", "handling your work tasks", "work"),
    (r"\brent\b", "arranging this month's rent", "finance"),
    (r"\b(bills?|utilities|electric bill)\b", "paying the household bills", "finance"),
    (r"\b(debts?|loans?|credit cards?)\b", "managing a loan repayment", "finance"),
    (r"\b(tax|taxes)\b", "filing your taxes", "finance"),
    (r"\bmortgage\b", "handling a mortgage payment", "finance"),
    (r"\bbudget\b", "planning a budget", "finance"),
    (r"\b(money|afford|savings|broke|finances|financial|expenses)\b", "sorting out your finances", "finance"),
    (r"\b(moving|move out|move in|new apartment|new house|relocat\w*)\b", "planning a move", "housing"),
    (r"\b(landlord|lease|apartment|evict\w*|housing|homeless|shelter)\b", "dealing with your housing arrangements", "housing"),
    (r"\b(doctor|dentist|appointment|check-?up|clinic)\b", "attending a medical appointment", "health"),
    (r"\b(surgery|operation|hospital)\b", "dealing with a hospital visit", "health"),
    (r"\b(sleep|tired|exhausted|fatigue|insomnia)\b", "getting through the day on little sleep", "health"),
    (r"\b(sick|illness|flu|pain|injur\w*|headache|migraine)\b", "managing a health problem", "health"),
    (r"\b(car|tires?|engine|mechanic|brakes)\b", "dealing with a car repair", "general"),
    (r"\b(flight|airport|trip|travel\w*|vacation)\b", "organizing a trip", "general"),
    (r"\b(traffic|commute|bus|train)\b", "getting somewhere on time", "general"),
    (r"\b(speech|recital|audition|competition|tournament|race|game|match|perform\w*)\b", "dealing with a performance", "general"),
    (r"\b(gift|present for)\b", "choosing a gift", "decision"),
    (r"\b(decide|decision|choose|choosing|choice)\b", "making a decision", "decision"),
    (r"\b(wedding|party|dinner|event|guests|celebration)\b", "organizing an event", "social"),
    (r"\b(kids?|children|son|daughter|baby|toddler)\b", "looking after your children", "family"),
    (r"\b(parents?|mom|mum|dad|mother|father|family|sister|brother|grandma|grandpa)\b", "handling a family matter", "family"),
    (r"\b(boyfriend|girlfriend|partner|husband|wife|relationship|fiance)\b", "handling a relationship matter", "social"),
    (r"\b(friends?|roommates?|neighbou?rs?)\b", "sorting out plans with a friend", "social"),
    (r"\b(house|home|cleaning|chores|laundry|groceries)\b", "keeping up with household chores", "general"),
]
DOMAIN_DEFAULT_VP = {"work": "handling your work tasks", "school": "keeping up with coursework",
                     "finance": "sorting out your finances", "health": "looking after your health",
                     "family": "handling a family matter", "social": "managing a social commitment",
                     "decision": "making an everyday decision", "housing": "dealing with your housing arrangements",
                     "general": "handling your daily responsibilities"}
SAD_DOMAIN = {"Work": "work", "School": "school", "Financial Problem": "finance",
              "Health, Fatigue, or Physical Pain": "health", "Family Issues": "family",
              "Social Relationships": "social", "Everyday Decision Making": "decision",
              "Emotional Turmoil": "general", "Other": "general"}
DREADDIT_DOMAIN = {"assistance": "finance", "homeless": "housing", "almosthomeless": "housing",
                   "food_pantry": "finance", "relationships": "social", "anxiety": "general", "stress": "general"}

SEVERE = re.compile(r"\b(evict\w*|homeless|fired|laid off|lay ?offs?|lost (my|the|his|her|our) jobs?|bankrupt\w*|"
                    r"foreclos\w*|can't afford (food|rent|to eat)|hospital\w*|surgery|diagnos\w*|divorc\w*|arrest\w*|"
                    r"court|lawsuit|sued|unemploy\w*|repossess\w*|no money (left|at all)|food bank|shelter)\b", re.I)
ED_MILD = {"prepared", "confident", "content", "hopeful"}
ED_MID = {"annoyed", "embarrassed", "disappointed", "guilty", "ashamed", "anticipating", "apprehensive"}
ED_HIGH = {"terrified", "devastated", "furious"}
LEAD_VERB = [(r"^(just )?been\b", "You have been"), (r"^trying to\b", "You are trying to"), (r"^have to\b", "You have to"),
             (r"^need to\b", "You need to"), (r"^got\b", "You got"), (r"^lost\b", "You lost"), (r"^can't\b", "You can't"),
             (r"^failed\b", "You failed"), (r"^working\b", "You are working"), (r"^dealing with\b", "You are dealing with"),
             (r"^having to\b", "You have to"), (r"^going to\b", "You are going to")]
EMOTION_CLAIM = re.compile(r"\b(you('re| are| were)? not (the least bit |at all |even |too )?(worried|stressed|nervous|anxious|scared|afraid|upset)|you (really |just |still |always )?(worry|worried|fear|feared|dread|hate|hated|panic|panicked)|you feel|you felt|you're feeling|you are feeling|you've been feeling|makes you|made you|"
                           r"you('re| are| were| was| get| got| have been| had been)( so| really| very| a bit| kind of| pretty| super| extremely)? "
                           r"(stressed|anxious|worried|nervous|scared|afraid|terrified|frightened|upset|sad|angry|mad|"
                           r"furious|happy|excited|embarrassed|ashamed|guilty|devastated|depressed|lonely|overwhelmed|"
                           r"frustrated|annoyed|disappointed|jealous|proud|thrilled|relieved|panicking|freaking out))\b", re.I)


HELP_REQUEST = re.compile(r"\b(please help|help (me|you) (with|how|to)|any advice|what should (i|you) do|"
                          r"how (do|can|should) (i|you) (handle|deal|cope))\b", re.I)
FINITE = re.compile(r"\b(am|is|are|was|were|be|been|have|has|had|do|does|did|can|can't|could|couldn't|will|won't|would|"
                    r"wouldn't|should|must|need|needs|needed|got|get|gets|keep|keeps|kept|made|make|makes|went|go|goes|"
                    r"lost|left|told|said|took|gave|came|found|know|knew|want|wants|wanted|feel|felt|"
                    r"\w+ed|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|you're|you've|you'll|"
                    r"you'd|it's|there's)\b", re.I)
NEG_EVENT = re.compile(r"\b(lost|lose|losing|broke|broken|break|failed|fail\w*|fired|late|missed|miss|rejected|denied|"
                       r"overdue|behind|can't|couldn't|cannot|didn't get|won't|problems?|trouble|mistakes?|forgot|"
                       r"cancel\w*|delayed|stuck|crashed|stolen|robbed|damaged|hurt|injured|sick|yelled|scolded|blamed|"
                       r"argu\w*|fight|complain\w*|cut|owe|debt|bills?|deadline|due|exam|test|interview|presentation|"
                       r"busy|pressure|demand\w*|worse|wrong|accident|evict\w*|unpaid|short on|no time|not enough|"
                       r"appl(y|ied|ying)|waiting|results?|new job|first day|moving|decide|decision|appointment|"
                       r"pass|grades?|review|audition|competition|surgery|bar exam)\b", re.I)
MEMORY_START = re.compile(r"^(One time|The time|Once|Years ago|Back in|Back when|When you were (young|little|a kid|a child|in)|"
                          r"You remember|You still remember|As a (kid|child|teen)|In (high school|college|middle school),? you)\b", re.I)
SHORT_OK = {"a", "i", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my", "no", "of",
            "oh", "on", "or", "so", "to", "up", "us", "we", "am", "tv", "pm", "ok"}
FRAGMENT_START = re.compile(r"^(How|What|All|Being|Having|Getting|Trying|Just|Also|Plus|Because|Since|If|When|While|Still|"
                            r"Though|Although|Anyway|With all)\b")


def topic_for(text: str, domain_hint: str | None) -> tuple[str, str, str]:
    """Return (vp, domain, topic_source)."""
    for rx, vp, dom in TOPICS:
        if re.search(rx, text, re.I):
            return vp, (domain_hint or dom), "lexicon"
    dom = domain_hint or "general"
    return DOMAIN_DEFAULT_VP[dom], dom, "domain_default"


def level_band(rec: dict, text: str) -> tuple[int, int, str]:
    """Construction constraint on which intended levels are plausible for this scenario (NOT a severity value)."""
    ds, cat = rec["source_dataset"], rec["source_category"]
    if SEVERE.search(text):
        return 6, 10, "severe_event_cue"
    if ds == "SAD":
        sev = rec.get("source_severity_mean")
        try:
            sev = float(sev)
        except (TypeError, ValueError):
            sev = None
        if sev is not None and sev >= 7:
            return 6, 10, "sad_severity>=7"
        if sev is not None and sev <= 3.0:
            return 1, 6, "sad_severity<=3"
        return 2, 9, "sad_severity_mid"
    if ds == "ED":
        if cat in ED_MILD:
            return 1, 4, "ed_low_pressure_emotion"
        if cat in ED_HIGH:
            return 5, 10, "ed_high_arousal_emotion"
        if cat in ED_MID:
            return 2, 8, "ed_mid_emotion"
        return 3, 10, "ed_fear_anxiety_emotion"
    return 5, 10, "dreaddit_hardship_stress_label"


def reconstruct(rec: dict) -> dict:
    text = rec["scenario_text"]
    ds = rec["source_dataset"]
    if ds == "SAD":
        hint = SAD_DOMAIN.get(rec["source_category"], "general")
        hint = None if hint == "general" else hint
    elif ds == "DREADDIT":
        hint = DREADDIT_DOMAIN.get(rec["source_category"])
    else:
        hint = None
    domain0 = topic_for(text, hint)[1]
    stressor, mode, notes, candidates = None, "topic_only", [], []
    for sent in [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()] or [text]:
        ev, m = strip_emotion(sent)
        if m != "event":
            continue
        s = ev.strip(" .,;:-")
        for rx, rep in LEAD_VERB:
            if re.match(rx, s, re.I):
                s = re.sub(rx, rep, s, count=1, flags=re.I)
                break
        plural_ok = domain0 in ("work", "school")
        s2 = sentence_case(to_second_person(s, allow_plural=plural_ok)).replace("!", ".")
        s2 = re.sub(r"\.+$", ".", s2)
        problems = []
        if DANGLING_END.search(s2.rstrip(".")):
            problems.append("dangling_fragment")
        if FIRST_PLURAL.search(s) and not plural_ok:
            problems.append("first_plural_outside_work")
        if RESIDUAL_FIRST_PERSON.search(s2):
            problems.append("residual_first_person")
        if not re.match(r"^(You|Your|There|The|A|An|It|This|Work|School|Money|My|Our|Everything|Things|[A-Z][a-z]+)\b", s2):
            problems.append("no_subject_start")
        if re.match(r"^[A-Z][a-z]+ing\b", s2) and not s2.startswith(("Everything", "Nothing", "Something", "Morning", "Evening")):
            problems.append("gerund_fragment")
        n = len(s2.split())
        if n < 5 or n > 32:
            problems.append("length")
        if "?" in s2 or '"' in s2:
            problems.append("question_or_quote")
        if SMS_SLANG.search(s2):
            problems.append("sms_slang")
        if len(oov_tokens(s2.replace("someone", ""))) > 0:
            problems.append("oov_tokens")
        if MEMORY_START.match(s2):
            problems.append("distant_memory")
        if any(len(w) <= 2 and w.lower() not in SHORT_OK and not w.isdigit()
               for w in re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", s2) if "'" not in w):
            problems.append("garbled_short_token")
        if re.search(r"\b(then you (currently|do)|more then|better then|rather then|could of|would of|should of|alot|"
                     r"your welcome|a (interview|exam|essay|apartment|assignment|appointment|upcoming|important|hour)|"
                     r"(manager|boss|he|she|it|mom|dad|teacher) have|you was|you is)\b", s2, re.I):
            problems.append("common_typo")
        if re.search(r"\b(feel|feels|feeling|feelings|felt)\b", s2, re.I):
            problems.append("feelings_talk")
        if re.match(r"^(It|This|That|These|Those|They)\b(?!'s (been|getting|going|hard))", s2) or \
                re.match(r"^(The|A|An) \w+( \w+)? (you|that you|which)\b", s2) or re.match(r"^\w+ and your\b", s2):
            problems.append("no_antecedent_or_np_fragment")
        if HELP_REQUEST.search(s2):
            problems.append("support_request")
        subj_verb = re.match(r"^(You|He|She|They|It|There|Your \w+|His \w+|Her \w+|Their \w+) (?!\w+ing\b)\w+", s2)
        if not (FINITE.search(s2) or subj_verb) or FRAGMENT_START.match(s2):
            problems.append("fragment")
        if EMOTION_CLAIM.search(s2):
            problems.append("emotion_claim")
        if screen(s2):
            problems.append("content_screen")
        if re.search(r"\b[A-Z]{3,}\b", s2):
            problems.append("all_caps")
        score = len(NEG_EVENT.findall(s2)) + sum(len(re.findall(rx, s2, re.I)) for fw in CUES.values() for rx in fw.values())
        n_neg = len(NEG_EVENT.findall(s2))
        if not problems and not (n_neg >= 1 or score >= 2):        # neutral cue nouns alone (boss, weekend) are not enough
            problems.append("no_pressure_content")
        if not problems:
            candidates.append((score, -len(candidates), s2))
        else:
            notes.append(f"{s2[:40]}...:{','.join(problems)}")
    if candidates:
        stressor, mode = max(candidates)[2], "full"     # most pressure-evidence-bearing sentence (ties: earliest)
    # topic from the stressor sentence when available (avoids picking up stray words elsewhere in the text)
    vp, domain, topic_source = topic_for(stressor, hint) if stressor else (None, None, None)
    if not stressor or topic_source == "domain_default":
        vp, domain, topic_source = topic_for(text, hint)
    lo, hi, rule = level_band(rec, text)
    return {"topic_vp": vp, "domain": domain, "topic_source": topic_source, "stressor_sentence": stressor,
            "conditioning_mode": mode, "stage_a_notes": json.dumps(notes[:3]), "band_lo": lo, "band_hi": hi,
            "band_rule": rule}
