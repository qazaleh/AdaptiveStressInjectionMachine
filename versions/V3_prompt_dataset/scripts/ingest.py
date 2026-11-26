"""Step 1: ingest the original source files (unchanged) into ONE standardised source-scenario table.

Output (Data drive): work/source_scenarios.csv.gz  -- one row per original record, with every exclusion reason.
Output (V3):         source_manifest/source_summary.json, source_manifest/exclusions.csv

Source labels are copied verbatim; missing labels stay missing. Nothing is fabricated.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zlib

import numpy as np
import pandas as pd

from config import LICENSES, NEAR_DUP_SOURCE, RAW, SEED, SPLIT_FRACS, V3, WORK
from simil import UnionFind, near_pairs, tfidf
from textproc import content_hash, flags, normalize, screen, scrub_pii, split_sentences
from xlsx_reader import read_xlsx

ED_PRESSURE = {"afraid", "terrified", "anxious", "apprehensive", "anticipating", "disappointed", "embarrassed",
               "ashamed", "annoyed", "angry", "furious", "guilty", "devastated"}
ED_LOW_PRESSURE = {"prepared", "confident", "content", "hopeful"}       # grounding for low-pressure levels
DREADDIT_TRAUMA = {"ptsd", "domesticviolence", "survivorsofabuse"}
STRESSOR_CUE = re.compile(r"\b(rent|job|bills?|money|work|working|boss|manager|school|class|exam|deadline|pay|paid|"
                          r"evict\w*|car|landlord|apartment|loan|debt|interview|shift|hours|landlady|lease|house|"
                          r"afford|savings|unemploy\w*|hired|fired|laid off|benefits|insurance|grades?|semester|"
                          r"tuition|college|degree|appointment|food|groceries|utility|electric\w*|deposit)\b", re.I)

COLUMNS = ["source_dataset", "source_record_id", "source_category", "source_label_type", "source_label_value",
           "source_severity_mean", "source_severity_sd", "scenario_text", "scenario_language", "source_license",
           "source_split", "source_quality_status", "content_hash"]


def _row(**kw):
    base = {c: None for c in COLUMNS}
    base.update(kw)
    return base


def load_sad() -> list[dict]:
    rows = read_xlsx(str(RAW / "SAD" / "extracted" / "SAD_v1.xlsx"))
    h = rows[0]
    out = []
    for r in rows[1:]:
        d = dict(zip(h, r + [None] * (len(h) - len(r))))
        out.append(_row(source_dataset="SAD", source_record_id=f"SAD:{d['sID']}", source_category=d["top_label"],
                        source_label_type="is_stressor (binary; majority of 5 raters)",
                        source_label_value=d["is_stressor"], source_severity_mean=d["avg_severity"],
                        source_severity_sd=d["SD_severity"], scenario_language="en", source_license=LICENSES["SAD"],
                        source_split="none", original_text=d["sentence"],
                        extra=json.dumps({"second_label": d["second_label"], "median_severity": d["median_severity"],
                                          "is_stressor_conf": d["is_stressor_conf"], "is_covid": d["is_covid"],
                                          "origin": d["Source"]})))
    return out


def load_ed() -> list[dict]:
    out, seen = [], set()
    for sp in ("train", "valid", "test"):
        with open(RAW / "ED" / "empatheticdialogues" / f"{sp}.csv", encoding="utf-8") as f:
            lines = f.read().split("\n")
        for line in lines[1:]:
            p = line.split(",")
            if len(p) < 8 or p[0] in seen:
                continue
            seen.add(p[0])
            out.append(_row(source_dataset="ED", source_record_id=f"ED:{p[0]}", source_category=p[2],
                            source_label_type="emotion label chosen by the situation author (not intensity)",
                            source_label_value=p[2], scenario_language="en", source_license=LICENSES["ED"],
                            source_split=sp, original_text=p[3].replace("_comma_", ","), extra="{}"))
    return out


def load_dreaddit() -> list[dict]:
    out = []
    for sp in ("train", "test"):
        df = pd.read_csv(RAW / "dreaddit" / f"dreaddit-{sp}.csv")
        for _, d in df.iterrows():
            out.append(_row(source_dataset="DREADDIT", source_record_id=f"DREADDIT:{d['id']}",
                            source_category=d["subreddit"],
                            source_label_type="binary stress label (majority of crowd annotators)",
                            source_label_value=int(d["label"]), scenario_language="en",
                            source_license=LICENSES["DREADDIT"], source_split=sp, original_text=str(d["text"]),
                            extra=json.dumps({"post_id": d["post_id"], "sentence_range": d["sentence_range"],
                                              "label_confidence": float(d["confidence"])})))
    return out


def pick_dreaddit_sentence(text: str) -> str | None:
    for s in split_sentences(normalize(text)):
        n = len(s.split())
        if 6 <= n <= 30 and re.search(r"\b(I|my|me|I'm|I've)\b", s) and STRESSOR_CUE.search(s) and "?" not in s:
            return s
    return None


def assign_quality(r: dict) -> dict:
    ds = r["source_dataset"]
    reasons = []
    if ds == "SAD":
        if r["source_label_value"] != 1:
            reasons.append("not_labelled_stressor")
        text = normalize(r["original_text"])
    elif ds == "ED":
        if r["source_category"] not in ED_PRESSURE | ED_LOW_PRESSURE:
            reasons.append("emotion_not_pressure_relevant")
        text = normalize(r["original_text"])
    else:
        if r["source_label_value"] != 1:
            reasons.append("not_labelled_stress")
        if r["source_category"] in DREADDIT_TRAUMA:
            reasons.append("trauma_or_abuse_domain")
        text = pick_dreaddit_sentence(r["original_text"]) if not reasons else None
        if not reasons and text is None:
            reasons.append("no_concise_first_person_stressor_sentence")
        text = text or ""
    text, pii = scrub_pii(text)
    if not reasons:
        n = len(text.split())
        if n < 4:
            reasons.append("too_short_or_empty")
        elif n > 45:
            reasons.append("too_long_for_scenario")
        if text.strip().endswith("?"):
            reasons.append("question_not_situation")
        reasons += [f"content:{s}" for s in screen(text)]
    r["scenario_text"] = text
    r["pii_actions"] = ";".join(sorted(set(pii)))
    r["content_flags"] = ";".join(flags(text))
    r["content_hash"] = content_hash(text) if text else None
    r["source_quality_status"] = "usable" if not reasons else "excluded:" + "|".join(reasons)
    return r


def cluster_and_split(df: pd.DataFrame) -> pd.DataFrame:
    """Exact-duplicate removal, near-duplicate clustering (TF-IDF cosine >= NEAR_DUP_SOURCE, across datasets) and
    cluster-level 70/15/15 split. Dreaddit segments of the same post share a cluster."""
    df = df.copy()
    df["cluster_id"] = None
    df["near_duplicate_of"] = None
    usable = df.index[df.source_quality_status == "usable"].tolist()
    # exact duplicates (after normalisation)
    first = {}
    for i in usable:
        h = df.at[i, "content_hash"]
        if h in first:
            df.at[i, "source_quality_status"] = f"excluded:exact_duplicate_of:{df.at[first[h], 'source_record_id']}"
        else:
            first[h] = i
    usable = df.index[df.source_quality_status == "usable"].tolist()
    X = tfidf(df.loc[usable, "scenario_text"].tolist())
    uf = UnionFind(len(usable))
    pairs = list(near_pairs(X, NEAR_DUP_SOURCE))
    for a, b, _ in pairs:
        uf.union(a, b)
    post = {}
    for k, i in enumerate(usable):          # same Dreaddit post -> same cluster
        if df.at[i, "source_dataset"] == "DREADDIT":
            pid = json.loads(df.at[i, "extra"])["post_id"]
            if pid in post:
                uf.union(post[pid], k)
            else:
                post[pid] = k
    roots = [uf.find(k) for k in range(len(usable))]
    for k, i in enumerate(usable):
        df.at[i, "cluster_id"] = f"C{roots[k]:06d}"
    # near-duplicates: keep the cluster representative (lowest index) usable, mark others (kept in table)
    rep = {}
    in_pair = {a for a, b, _ in pairs} | {b for a, b, _ in pairs}
    for k, i in enumerate(usable):
        r = roots[k]
        if r not in rep:
            rep[r] = i
        elif k in in_pair:   # textual near-duplicate (not merely another segment of the same Dreaddit post)
            df.at[i, "near_duplicate_of"] = df.at[rep[r], "source_record_id"]
            df.at[i, "source_quality_status"] = f"excluded:near_duplicate_of:{df.at[rep[r], 'source_record_id']}"
    # split by cluster hash (deterministic)
    def split_of(cid: str) -> str:
        u = (zlib.crc32(f"{SEED}|{cid}".encode()) % 10_000) / 10_000
        return "train" if u < SPLIT_FRACS["train"] else ("validation" if u < SPLIT_FRACS["train"] + SPLIT_FRACS["validation"] else "test")
    df["asim_split"] = df.cluster_id.map(lambda c: split_of(c) if isinstance(c, str) else None)
    df.attrs["near_pairs"] = len(pairs)
    return df


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rows = load_sad() + load_ed() + load_dreaddit()
    rows = [assign_quality(r) for r in rows]
    df = pd.DataFrame(rows)
    df = cluster_and_split(df)
    df.to_csv(WORK / "source_scenarios.csv.gz", index=False, compression="gzip", quoting=csv.QUOTE_NONNUMERIC)
    man = V3 / "source_manifest"
    man.mkdir(exist_ok=True)
    ex = df[df.source_quality_status != "usable"][["source_dataset", "source_record_id", "source_quality_status"]]
    ex.to_csv(man / "exclusions.csv", index=False)
    reason = (ex.source_quality_status.str.replace("excluded:", "", regex=False)
              .str.replace(r"_of:.*", "_of", regex=True).str.split("|").explode())
    summ = {"n_records": int(len(df)),
            "by_dataset": df.groupby("source_dataset").size().to_dict(),
            "usable_by_dataset": df[df.source_quality_status == "usable"].groupby("source_dataset").size().to_dict(),
            "exclusion_reasons": reason.value_counts().to_dict(),
            "exclusion_reasons_by_dataset": {ds: reason[reason.index.isin(ex.index[ex.source_dataset == ds])]
                                             .value_counts().to_dict() for ds in sorted(ex.source_dataset.unique())},
            "content_flags_usable": df[df.source_quality_status == "usable"].content_flags.replace("", np.nan)
                                    .dropna().value_counts().to_dict(),
            "near_duplicate_pairs_source_level": df.attrs.get("near_pairs"),
            "clusters": int(df.cluster_id.nunique()),
            "split_of_usable": df[df.source_quality_status == "usable"].asim_split.value_counts().to_dict(),
            "pii_actions": df.pii_actions.str.split(";").explode().replace("", np.nan).dropna().value_counts().to_dict(),
            "file_sha256": hashlib.sha256(open(WORK / "source_scenarios.csv.gz", "rb").read()).hexdigest()}
    with open(man / "source_summary.json", "w") as f:
        json.dump(summ, f, indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
