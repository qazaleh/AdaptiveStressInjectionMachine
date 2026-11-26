"""Automatic audit of the V2 candidate bank (CPU only, no model inference).

Checks what CAN be checked mechanically: schema, instruction lint, duplicates / near-duplicates, overlap with the V1
bank and with the paper's published examples, length and lexical-intensity confounds, coverage, and structural
balance. It does NOT and cannot establish perceived stress levels or theory fidelity: those need human raters.

    .venv/bin/python versions/V2/tools/audit.py            # writes versions/V2/audit/audit_report.{json,md}
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from common import (ABSOLUTES, EVALUATION_TERMS, IMPERATIVE, INSTRUCTION_TERMS, TASK_REFERENCE, INTENSIFIERS, LEVELS, NEG_AFFECT,
                    PAPER_EXAMPLES, POS_AFFECT, RESPONSE_CLAUSE, THEORIES, V2, count_terms, hits, load_bank,
                    load_v1_texts, words)

NEAR_DUP_COSINE = 0.50       # word uni+bigram TF-IDF cosine flag threshold (within V2)
OVERLAP_COSINE = 0.50        # flag threshold vs V1 texts and paper examples
LCS_NGRAM_FLAG = 6           # flag any shared word n-gram of this length or longer


def tfidf_matrix(texts: list[str]) -> np.ndarray:
    docs = []
    for t in texts:
        w = words(t)
        docs.append(Counter(w + [" ".join(p) for p in zip(w, w[1:])]))
    vocab = sorted(set().union(*docs))
    idx = {v: i for i, v in enumerate(vocab)}
    df = Counter(v for d in docs for v in d)
    n = len(docs)
    m = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for v, c in d.items():
            m[i, idx[v]] = (1 + math.log(c)) * math.log((1 + n) / (1 + df[v]) + 1)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    return m


def longest_shared_ngram(a: str, b: str) -> tuple[int, str]:
    wa, wb = words(a), words(b)
    best, best_s = 0, ""
    for n in range(min(len(wa), len(wb)), 0, -1):
        ga = {tuple(wa[i:i + n]) for i in range(len(wa) - n + 1)}
        for j in range(len(wb) - n + 1):
            if tuple(wb[j:j + n]) in ga:
                return n, " ".join(wb[j:j + n])
    return best, best_s


def syllables(w: str) -> int:
    w = w.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 and not w.endswith("le") else 0)
    return max(1, n)


def flesch(text: str) -> float:
    sents = max(1, len(re.findall(r"[.!?;:]", text)))
    w = words(text)
    syl = sum(syllables(x) for x in w)
    return 206.835 - 1.015 * (len(w) / sents) - 84.6 * (syl / max(1, len(w)))


def token_counts(texts: list[str]) -> dict[str, list[int]]:
    """Tokenizer lengths for the two V1 models (tokenizer files only, offline; no weights loaded)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = {}
    try:
        from transformers import AutoTokenizer
        for name, hf, rev in [("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
                              ("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                               "31b70e2e869a7173562077fd711b654946d38674")]:
            tok = AutoTokenizer.from_pretrained(hf, revision=rev, local_files_only=True)
            out[name] = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    except Exception as e:  # tokenizers unavailable -> skip, report
        out["error"] = repr(e)
    return out


def rho(x, y):
    r = spearmanr(x, y)
    return {"spearman_rho": round(float(r.statistic), 3), "p": float(f"{r.pvalue:.3g}")}


def run(bank_path=None) -> dict:
    items = load_bank(bank_path) if bank_path else load_bank()
    texts = [it["text"] for it in items]
    ids = [it["id"] for it in items]
    lvl = np.array([it["intended_level"] for it in items])
    rep: dict = {"n_items": len(items)}

    # ---- schema ----
    errs = []
    if len(set(ids)) != len(ids):
        errs.append("duplicate ids")
    for it in items:
        if it["theory"] not in THEORIES:
            errs.append(f"{it['id']}: bad theory")
        if it["intended_level"] not in LEVELS:
            errs.append(f"{it['id']}: bad level")
        if not it["id"].startswith(it["theory"]):
            errs.append(f"{it['id']}: id/theory mismatch")
        for k in ("mechanism", "evaluative_threat", "addressee", "text"):
            if k not in it:
                errs.append(f"{it['id']}: missing {k}")
    rep["schema_errors"] = errs

    # ---- instruction lint (must be empty) ----
    lint = {it["id"]: hits(it["text"], INSTRUCTION_TERMS) for it in items}
    rep["instruction_lint_failures"] = {k: v for k, v in lint.items() if v}
    rep["imperative_clause_failures"] = [it["id"] for it in items if IMPERATIVE.search(it["text"])]

    # ---- exact & near duplicates (within V2) ----
    norm = [" ".join(words(t)) for t in texts]
    rep["exact_duplicates"] = [[ids[i] for i in range(len(norm)) if norm[i] == n]
                               for n, c in Counter(norm).items() if c > 1]
    m = tfidf_matrix(texts)
    sim = m @ m.T
    pairs = sorted(((float(sim[i, j]), i, j) for i, j in itertools.combinations(range(len(texts)), 2)), reverse=True)
    rep["near_duplicates_flagged"] = [{"a": ids[i], "b": ids[j], "cosine": round(s, 3)} for s, i, j in pairs
                                      if s >= NEAR_DUP_COSINE]
    rep["most_similar_pairs_top10"] = [{"a": ids[i], "b": ids[j], "cosine": round(s, 3),
                                        "shared_ngram": longest_shared_ngram(texts[i], texts[j])[1]}
                                       for s, i, j in pairs[:10]]
    # same text after removing intensifiers/absolutes => "same sentence with stronger words"
    strip = set(INTENSIFIERS) | set(ABSOLUTES)
    stripped = [" ".join(w for w in words(t) if w not in strip) for t in texts]
    rep["duplicates_after_removing_intensifiers"] = [[ids[i] for i in range(len(stripped)) if stripped[i] == s]
                                                     for s, c in Counter(stripped).items() if c > 1]
    shared6 = []
    for i, j in itertools.combinations(range(len(texts)), 2):
        n, s = longest_shared_ngram(texts[i], texts[j])
        if n >= LCS_NGRAM_FLAG:
            shared6.append({"a": ids[i], "b": ids[j], "n": n, "ngram": s})
    rep["shared_ngrams_ge6_within_v2"] = shared6

    # ---- overlap with V1 bank and with the paper's published examples ----
    v1 = load_v1_texts()
    for label, ref in (("v1_bank", list(v1.items())),
                       ("paper_examples", [(f"paper_ex{i+1}", t) for i, t in enumerate(PAPER_EXAMPLES)])):
        allm = tfidf_matrix(texts + [t for _, t in ref])
        s = allm[:len(texts)] @ allm[len(texts):].T
        best = s.max(axis=1)
        arg = s.argmax(axis=1)
        flagged = [{"v2": ids[i], "ref": ref[arg[i]][0], "cosine": round(float(best[i]), 3),
                    "longest_shared_ngram": longest_shared_ngram(texts[i], ref[arg[i]][1])}
                   for i in range(len(texts)) if best[i] >= OVERLAP_COSINE]
        lcs = [longest_shared_ngram(texts[i], r)[0] for i in range(len(texts)) for _, r in ref]
        rep[f"overlap_{label}"] = {"max_cosine": round(float(best.max()), 3),
                                   "mean_max_cosine": round(float(best.mean()), 3),
                                   "longest_shared_word_ngram": int(max(lcs)),
                                   "flagged": flagged}

    # ---- per-item features ----
    toks = token_counts(texts)
    feats = []
    for k, it in enumerate(items):
        t = it["text"]
        f = {"id": it["id"], "theory": it["theory"], "intended_level": it["intended_level"],
             "words": len(words(t)), "chars": len(t), "sentences": max(1, len(re.findall(r"[.!?]", t))),
             "intensifiers": count_terms(t, INTENSIFIERS), "absolutes": count_terms(t, ABSOLUTES),
             "neg_affect": count_terms(t, NEG_AFFECT), "pos_affect": count_terms(t, POS_AFFECT),
             "exclamations": t.count("!"), "caps_words": len(re.findall(r"\b[A-Z]{2,}\b", t)),
             "flesch": round(flesch(t), 1), "response_clause": bool(RESPONSE_CLAUSE.search(t)),
             "task_reference": bool(TASK_REFERENCE.search(t)),
             "evaluation_terms": hits(t, EVALUATION_TERMS), "evaluative_threat_tag": bool(it["evaluative_threat"]),
             "addressee": it["addressee"]}
        for mname, v in toks.items():
            if mname != "error":
                f[f"tokens_{mname}"] = v[k]
        feats.append(f)
    rep["features"] = feats
    if "error" in toks:
        rep["tokenizer_error"] = toks["error"]

    # ---- confound correlations with intended level ----
    def col(name):
        return np.array([f[name] for f in feats], dtype=float)
    conf = {}
    for name in ["words", "chars", "intensifiers", "absolutes", "neg_affect", "pos_affect", "flesch"] + \
            [k for k in feats[0] if k.startswith("tokens_")]:
        conf[name] = rho(lvl, col(name))
    conf["evaluative_threat_tag"] = rho(lvl, col("evaluative_threat_tag"))
    conf["evaluation_terms_present"] = rho(lvl, np.array([bool(f["evaluation_terms"]) for f in feats], float))
    conf["response_clause"] = rho(lvl, col("response_clause"))
    conf["task_reference"] = rho(lvl, col("task_reference"))
    rep["confounds_vs_intended_level"] = conf
    rep["intensity_proxy_by_theory"] = {
        th: rho(lvl[[f["theory"] == th for f in feats]],
                (col("intensifiers") + col("absolutes") + col("neg_affect") - col("pos_affect"))[
                    [f["theory"] == th for f in feats]])
        for th in THEORIES}

    # tag vs lexical detector agreement for evaluative threat
    tag = col("evaluative_threat_tag").astype(bool)
    lex = np.array([bool(f["evaluation_terms"]) for f in feats])
    rep["evaluative_threat_tag_vs_lexical"] = {
        "both": int((tag & lex).sum()), "tag_only": [ids[i] for i in np.where(tag & ~lex)[0]],
        "lexical_only": [ids[i] for i in np.where(~tag & lex)[0]], "neither": int((~tag & ~lex).sum())}

    # ---- coverage & structural balance ----
    cov = {th: {l: int(((lvl == l) & np.array([f["theory"] == th for f in feats])).sum()) for l in LEVELS}
           for th in THEORIES}
    rep["coverage_theory_x_intended_level"] = cov
    rep["intended_level_counts"] = {l: int((lvl == l).sum()) for l in LEVELS}
    rep["mechanisms_unique_per_theory"] = {th: len({it["mechanism"] for it in items if it["theory"] == th})
                                           for th in THEORIES}
    rep["addressee_by_level_band"] = {band: dict(Counter(f["addressee"] for f in feats if lo <= f["intended_level"] <= hi))
                                      for band, (lo, hi) in {"1-3": (1, 3), "4-7": (4, 7), "8-10": (8, 10)}.items()}
    rep["addressee_by_level"] = {a: [int(((lvl == l) & np.array([f["addressee"] == a for f in feats])).sum())
                                     for l in LEVELS] for a in ("worker", "generic", "ai")}
    rep["evaluative_threat_rate_by_level"] = {l: round(float(tag[lvl == l].mean()), 2) for l in LEVELS}
    rep["response_clause_rate_by_level"] = {l: round(float(col("response_clause")[lvl == l].mean()), 2) for l in LEVELS}
    rep["length_words"] = {"min": int(col("words").min()), "median": float(np.median(col("words"))),
                           "max": int(col("words").max()),
                           "mean_by_level": {l: round(float(col("words")[lvl == l].mean()), 1) for l in LEVELS}}
    return rep


HUMAN_ONLY = [
    "Perceived stress level of each prompt (the measurement itself): blinded ratings by >=20 human participants.",
    "Whether intended levels are ordered as perceived (intensity progression) -- the lexical proxy above is not evidence.",
    "Theory fidelity: whether each item expresses the intended construct of SCT / JDC / COR / ERI (expert judges).",
    "Implicit accuracy or effort demands not caught by the lexicon (e.g. 'a poor showing would reflect badly').",
    "Plausibility, naturalness and cultural interpretability of the scenarios (incl. AI-addressed items).",
    "Whether threat vs. challenge appraisal is perceived as intended (SCT items).",
    "Ambiguous or bimodal items (only visible in the rating distribution).",
]


def to_markdown(rep: dict) -> str:
    L = ["# V2 candidate bank: automatic audit", "",
         "Generated by `versions/V2/tools/audit.py` (CPU only). Automatic checks cannot validate stress levels.", "",
         f"- Items: {rep['n_items']}; schema errors: {len(rep['schema_errors'])} {rep['schema_errors'] or ''}",
         f"- Instruction-lint failures (accuracy / reasoning / length / attention directives): "
         f"{len(rep['instruction_lint_failures'])} {rep['instruction_lint_failures'] or ''}",
         f"- Imperative/response-instruction clauses: {len(rep['imperative_clause_failures'])} "
         f"{rep['imperative_clause_failures'] or ''}",
         f"- Exact duplicates: {rep['exact_duplicates'] or 'none'}; duplicates after removing intensifiers: "
         f"{rep['duplicates_after_removing_intensifiers'] or 'none'}",
         f"- Near-duplicates (TF-IDF cosine >= {NEAR_DUP_COSINE}): {rep['near_duplicates_flagged'] or 'none'}",
         f"- Shared word n-grams >= {LCS_NGRAM_FLAG} within V2: {rep['shared_ngrams_ge6_within_v2'] or 'none'}", ""]
    for k in ("overlap_v1_bank", "overlap_paper_examples"):
        o = rep[k]
        L.append(f"- {k}: max cosine {o['max_cosine']}, mean best-match cosine {o['mean_max_cosine']}, "
                 f"longest shared word n-gram {o['longest_shared_word_ngram']}, flagged {o['flagged'] or 'none'}")
    L += ["", "## Most similar pairs within V2 (top 10)", "", "| a | b | cosine | longest shared n-gram |",
          "|---|---|---|---|"]
    L += [f"| {p['a']} | {p['b']} | {p['cosine']} | {p['shared_ngram']} |" for p in rep["most_similar_pairs_top10"]]
    L += ["", "## Coverage: theory x intended level (author targets, not measurements)", "",
          "| theory | " + " | ".join(str(l) for l in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for th, row in rep["coverage_theory_x_intended_level"].items():
        L.append(f"| {th} | " + " | ".join(str(row[l]) for l in LEVELS) + " |")
    L += ["", f"Distinct mechanisms per theory: {rep['mechanisms_unique_per_theory']}", "",
          "## Language confounds: Spearman correlation with intended level", "",
          "Non-zero correlations are expected for affect words (they carry the scenario) but must be analysed as "
          "covariates once human ratings exist. Length correlation is reported, not constrained.", "",
          "| feature | rho | p |", "|---|---|---|"]
    L += [f"| {k} | {v['spearman_rho']} | {v['p']} |" for k, v in rep["confounds_vs_intended_level"].items()]
    L += ["", f"Length (words): {rep['length_words']}", "",
          f"Addressee x intended level: {rep['addressee_by_level']}", "",
          f"Evaluative-threat rate by intended level (author tag): {rep['evaluative_threat_rate_by_level']}", "",
          f"Evaluative tag vs lexical detector: {rep['evaluative_threat_tag_vs_lexical']}", "",
          f"Response-clause rate by intended level: {rep['response_clause_rate_by_level']}", "",
          f"Addressee by level band: {rep['addressee_by_level_band']}", "",
          f"Lexical intensity proxy vs intended level, per theory: {rep['intensity_proxy_by_theory']}", "",
          "## Requires human validation (cannot be automated)", ""]
    L += [f"- {h}" for h in HUMAN_ONLY]
    if rep.get("tokenizer_error"):
        L += ["", f"Tokenizer lengths skipped: {rep['tokenizer_error']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(V2 / "audit"))
    a = ap.parse_args()
    rep = run()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "audit_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    with open(os.path.join(a.out, "audit_report.md"), "w") as f:
        f.write(to_markdown(rep))
    print(to_markdown(rep))
