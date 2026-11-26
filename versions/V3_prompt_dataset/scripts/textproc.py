"""Deterministic text processing: normalisation, PII scrubbing, content screening, emotion-statement removal and
first-person -> second-person conversion (Stage A building blocks). Pure functions, unit-tested."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

# ---------------------------------------------------------------- dictionary (for OOV / name heuristics)
@lru_cache(maxsize=1)
def dictionary() -> frozenset:
    words = set()
    for p in ("/usr/share/dict/american-english", "/usr/share/dict/words"):
        try:
            with open(p, encoding="utf-8", errors="ignore") as f:
                words |= {w.strip().lower() for w in f if w.strip()}
        except OSError:
            pass
    words |= {"covid", "coronavirus", "quarantine", "lockdown", "online", "email", "emails", "texting", "ok", "okay",
              "coworker", "coworkers", "workload", "deadline", "deadlines", "midterm", "midterms", "homework", "paycheck",
              "roommate", "roommates", "website", "app", "laptop", "selfie", "internet", "wifi", "zoom", "uber",
              "boyfriend", "girlfriend", "grandkids", "babysitter", "daycare", "covid-19", "teammate", "teammates",
              "overtime", "smartphone", "spreadsheet", "upload", "uploaded", "inbox", "rideshare", "toddler", "preschool",
              "mum", "mom", "mommy", "dad", "grandma", "grandpa", "fiance", "fiancee", "ex", "tv", "phd", "gpa", "sat",
              "cv", "resume", "interviewer", "landlord", "doordash", "freelance", "freelancing", "rescheduled"}
    return frozenset(words)


def in_dict(tok: str) -> bool:
    w = tok.lower().strip("'")
    if not w or not w.isalpha():
        return True
    d = dictionary()
    if w in d:
        return True
    for suf, rep in (("'s", ""), ("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"),
                     ("ly", ""), ("ies", "y"), ("ied", "y"), ("er", ""), ("est", "")):
        if w.endswith(suf) and (w[: -len(suf)] + rep) in d:
            return True
    return False


def content_hash(text: str) -> str:
    return hashlib.sha256(norm_key(text).encode()).hexdigest()


def norm_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


# ---------------------------------------------------------------- normalisation
CONTRACTIONS = {
    r"\bim\b": "I'm", r"\bive\b": "I've", r"\bdont\b": "don't", r"\bcant\b": "can't", r"\bwont\b": "won't",
    r"\bdidnt\b": "didn't", r"\bdoesnt\b": "doesn't", r"\bisnt\b": "isn't", r"\barent\b": "aren't",
    r"\bwasnt\b": "wasn't", r"\bwerent\b": "weren't", r"\bhavent\b": "haven't", r"\bhasnt\b": "hasn't",
    r"\bcouldnt\b": "couldn't", r"\bwouldnt\b": "wouldn't", r"\bshouldnt\b": "shouldn't", r"\bthats\b": "that's",
    r"\bits\s+(been|going|not|a|so|really|just|very|hard|too|the|my|all)\b": r"it's \1", r"\bu\b": "you", r"\bur\b": "your",
    r"\bi\b": "I", r"\bi'm\b": "I'm", r"\bi've\b": "I've", r"\bi'll\b": "I'll", r"\bi'd\b": "I'd",
}
SMS_SLANG = re.compile(r"\b(lol|lmao|omg|idk|tbh|smh|wtf|btw|gonna|wanna|gotta|kinda|sorta|ya|yeah|nah|ugh+|sigh|"
                       r"haha+|hmm+|cuz|coz|bc|rn|tho|thx|pls|plz)\b", re.I)


def normalize(text: str) -> str:
    t = str(text).replace("_comma_", ",").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"[…]", "...", t)
    t = re.sub(r"[^\x20-\x7E]", " ", t)                 # drop emoji / non-ASCII
    t = re.sub(r"\bw/(?=\s)", "with", t)
    t = re.sub(r"(?<=[a-z])\.(?=[A-Za-z]{2,})", ". ", t)            # "asap.however" -> "asap. however"
    t = re.sub(r",(?=[A-Za-z])", ", ", t)                              # "allay,dark" -> "allay, dark"
    t = re.sub(r"\s+", " ", t).strip()
    for pat, rep in CONTRACTIONS.items():
        t = re.sub(pat, rep, t, flags=re.I if pat not in (r"\bi\b",) else 0)
    t = re.sub(r"\bI\b", "I", t)
    t = re.sub(r"\bit sucks\b", "it is hard", t, flags=re.I)
    t = re.sub(r"\b(\w+) sucks\b", r"\1 is going badly", t, flags=re.I)
    t = re.sub(r"\b(\w+) sucked\b", r"\1 went badly", t, flags=re.I)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r"([!?.]){2,}", r"\1", t)
    return t.strip()


# ---------------------------------------------------------------- PII / identifiers
URL = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(com|org|net|edu)\b\S*)", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
HANDLE = re.compile(r"(^|\s)(@\w+|/?u/\w+|/?r/\w+)")
PHONE = re.compile(r"\b(\+?\d[\d\-\s().]{7,}\d)\b")
ALLOW_CAPS = {"I", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February",
              "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
              "Christmas", "Thanksgiving", "Easter", "Halloween", "English", "American", "COVID", "Covid", "OK", "TV",
              "Mom", "Mum", "Dad", "God", "Internet", "Zoom", "Uber", "Amazon", "Google", "Facebook", "PhD", "GPA",
              "SAT", "ACT", "CEO", "HR", "IT", "ER", "ICU", "DMV", "IRS", "US", "USA", "UK", "New", "Year", "Ramadan"}


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Remove contact details/handles; generalise probable personal names. Returns (text, list of actions)."""
    actions = []
    t = text
    for rx, name in ((EMAIL, "email"), (URL, "url"), (PHONE, "phone")):
        if rx.search(t):
            t = rx.sub(" ", t)
            actions.append(name)
    if HANDLE.search(t):
        t = HANDLE.sub(" ", t)
        actions.append("handle")
    # vocative name at start: "Chloe, ..." -> drop
    m = re.match(r"^([A-Z][a-z]+),\s+", t)
    if m and not in_dict(m.group(1)) and m.group(1) not in ALLOW_CAPS:
        t = t[m.end():]
        actions.append("vocative_name")
    # probable names mid-sentence: capitalised, not sentence-initial, not dictionary words
    toks = re.split(r"(\s+)", t)
    out, prev_end = [], True
    for tok in toks:
        core = re.sub(r"[^A-Za-z']", "", tok)
        is_name = (core[:1].isupper() and core[1:].islower() and len(core) > 1 and not prev_end
                   and core not in ALLOW_CAPS and not in_dict(core.lower()))
        if is_name:
            tok = tok.replace(core, "someone")
            actions.append("name_generalised")
        out.append(tok)
        if tok.strip():
            prev_end = bool(re.search(r"[.!?]$", tok))
    t = re.sub(r"\s+", " ", "".join(out)).strip()
    return t, actions


# ---------------------------------------------------------------- content screening (exclusion reasons)
SCREENS = {
    "self_harm_or_suicide": r"\b(suicid\w*|kill (myself|himself|herself)|self[- ]harm|cutting myself|overdos\w*|end it all|end my life)\b",
    "violence_or_abuse": r"\b(abus\w*|rap(e|ed|ist)|assault\w*|molest\w*|beat (me|her|him)|domestic violence|hit me|stab\w*|shot|gun\w*|murder\w*|kidnap\w*)\b",
    "sexual_content": r"\b(sex\w*|porn\w*|naked|nude|erotic|orgasm|cheat(ed|ing) on)\b",
    "bereavement_or_terminal": r"\b(died|dies|dying|death|dead|passed away|funeral|cancer|terminal|miscarr\w*|euthan\w*|put down)\b",
    "substance_use": r"\b(drunk|alcoholic|cocaine|heroin|meth|weed|marijuana|rehab|relapse\w*)\b",
    "sensitive_personal_attribute": r"\b(asperger\w*|autis\w*|adhd|bipolar|schizo\w*|disorder|birth control|pregnan\w*|"
                                    r"lose weight|losing weight|weight loss|gain(ed)? weight|skinny|my body|your body|"
                                    r"religio\w*|immigra\w*|deport\w*|racis\w*|gay|lesbian|transgender)\b",
    "profanity": r"\b(fuck\w*|shit\w*|bitch\w*|damn\w*|crap\w*|piss\w*|ass(hole)?|dick|bastard)\b",
}
FLAGS = {"covid_context": r"\b(covid|corona\w*|pandemic|quarantin\w*|lockdown)\b"}


def flags(text: str) -> list[str]:
    return [k for k, rx in FLAGS.items() if re.search(rx, text, re.I)]


def screen(text: str) -> list[str]:
    return [k for k, rx in SCREENS.items() if re.search(rx, text, re.I)]


# ---------------------------------------------------------------- emotion-statement removal
EMO = (r"(stressed( out)?|worried|anxious|nervous|scared|afraid|concerned|freaking out|upset|frustrated|overwhelmed|"
       r"panicking|panicked|terrified|frightened|annoyed|angry|mad|sad|disappointed|embarrassed|ashamed|excited|"
       r"happy|glad|apprehensive|uneasy|unsure|uncertain|fed up|tired|exhausted|sick|pissed|bummed|devastated|"
       r"furious|irritated|confident|ready|prepared|proud|hopeful|relieved|guilty|jealous|lonely|depressed|thrilled)")
ADV = r"(so |really |very |kind of |a bit |a little |just |super |pretty |extremely |quite |a little bit |totally |sort of |incredibly )*"
LEAD_CLAUSE = re.compile(rf"^(and |but |so |also |well,? |honestly,? |lately,? |today,? |right now,? )*"
                         rf"(I'm|I am|I was|I feel|I felt|I've been|I have been|I get|I got|feeling)\s+{ADV}{EMO}\s+"
                         rf"(that|because|since|as|when|knowing that)\s+", re.I)
LEAD_NP = re.compile(rf"^(and |but |so |also |well,? )*(I'm|I am|I was|I feel|I felt|I've been|I have been|feeling)\s+"
                     rf"{ADV}{EMO}\s+(about|over|of|with|for|by|regarding|at)\s+", re.I)
TRAIL = [re.compile(rf"[,;]?\s*(and|so|but)?\s*(I'm|I am|I was|I feel|I felt|I've been)\s+{ADV}{EMO}\b.*$", re.I),
         re.compile(r"[,;]?\s*(and|so|which|but)?\s*(it's|it is|this is|that's|that is|it has been|which is)?\s*"
                    r"(really |so |very )?(stressing|freaking|worrying|bothering|killing|getting to|eating at|weighing on) "
                    r"(me|me out|on me)\b.*$", re.I),
         re.compile(r"[,;]?\s*(and|which|that|it)?\s*(really |so )?(makes|made|is making|has made) me\b.*$", re.I),
         re.compile(r"[,;]?\s*(and )?(I don't know|idk|I'm not sure) (what to do|how to (handle|deal with) it)\b.*$", re.I)]
OPENERS = re.compile(r"^(hi there|hi|hello|hey|and|but|so|also|well|honestly|basically|anyway|plus|on top of that|sigh|oh|okay|ok|yes|no|"
                     r"lately|currently|right now|today|tonight|this week)[,.]?\s+", re.I)


def strip_emotion(sentence: str) -> tuple[str, str]:
    """Return (event_text, mode). mode: 'event' if an event/obligation clause remains, 'np' if only a noun phrase
    object of an emotion remains (topic-only), 'none' if nothing usable remains."""
    s = sentence.strip()
    for _ in range(2):
        s = OPENERS.sub("", s)
    m = LEAD_CLAUSE.match(s)
    if m:
        s = s[m.end():]
    else:
        m2 = LEAD_NP.match(s)
        if m2:
            return s[m2.end():].strip(" .,!"), "np"
    for rx in TRAIL:
        s = rx.sub("", s)
    s = s.strip(" ,;")
    if re.fullmatch(rf"(I'm|I am|I feel|I was|I've been)?\s*{ADV}{EMO}\.?", s, re.I) or len(s.split()) < 3:
        return s, "none"
    return s, "event"


# ---------------------------------------------------------------- first person -> second person
PRON = [
    (r"\bI am\b", "you are"), (r"\bI'm\b", "you're"), (r"\bI was\b", "you were"), (r"\bI've\b", "you've"),
    (r"\bI'll\b", "you'll"), (r"\bI'd\b", "you'd"), (r"\bI\b", "you"),
    (r"\bwe're\b", "you and your team are"), (r"\bwe've\b", "you and your team have"),
    (r"\bwe'll\b", "you and your team will"), (r"\bwe'd\b", "you and your team would"),
    (r"\bwe\b", "you and your team"), (r"\bours\b", "yours"), (r"\bour\b", "your"), (r"\bus\b", "you and your team"),
    (r"\bmyself\b", "yourself"), (r"\bmine\b", "yours"), (r"\bmy\b", "your"), (r"\bme\b", "you"),
]
# "am" survives in e.g. "I really am" -> fix residual agreement errors after replacement
AGREE = [(r"\byou (really |just |still |also |actually )?am\b", r"you \1are"), (r"\byou (really |just |still )?was\b", r"you \1were"),
         (r"\byou (has|does)n't\b", r"you \1n't"), (r"\byou has\b", "you have"), (r"\byou doesn't\b", "you don't"),
         (r"\byou isn't\b", "you aren't"), (r"\byou is\b", "you are"), (r"\byou wasn't\b", "you weren't")]


FIRST_PLURAL = re.compile(r"\b(we|we're|we've|we'll|we'd|us|our|ours)\b", re.I)


def to_second_person(text: str, allow_plural: bool = True) -> str:
    """allow_plural=False leaves first-person plural untouched (caller then rejects the sentence): 'we' is only
    rewritten as 'you and your team' in work/school contexts, where that reading is plausible."""
    t = " " + text + " "
    for pat, rep in PRON:
        if not allow_plural and any(w in pat for w in ("we", "our", "us")):
            continue
        t = re.sub(pat, rep, t, flags=re.I)
    for pat, rep in AGREE:
        t = re.sub(pat, rep, t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    return t


RESIDUAL_FIRST_PERSON = re.compile(r"\b(I|me|my|mine|myself|we|our|ours|us)\b")
DANGLING_END = re.compile(r"\b(has been|have been|had been|is|are|was|were|be|been|being|the|a|an|and|or|but|to|of|"
                          r"with|for|my|your|so|because|that|really|very)\.?$", re.I)


def sentence_case(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    s = s[0].upper() + s[1:]
    if not re.search(r"[.!?]$", s):
        s += "."
    return s


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def oov_tokens(text: str) -> list[str]:
    toks = re.findall(r"[A-Za-z']+", text)
    return [t for t in toks if not in_dict(t) and t.lower() not in ("you're", "you've", "you'll", "you'd")
            and not t.lower().endswith("n't")]
