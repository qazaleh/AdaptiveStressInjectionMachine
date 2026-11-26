"""Benchmark loading, normalisation and reproducible splits.

Question pool = ARC-Challenge (test split, 4-option items only) + MMLU (test split, all
subjects). Each source is sampled with a fixed seed and split per source into
  dev  : search pool for adaptive controllers / exploratory analysis
  val  : pilot runs and any design decision (never used for final claims)
  test : held-out final evaluation
A disjoint *filler* pool (ARC-Challenge validation + MMLU dev) supplies the intervening
questions in multi-turn history conversations; filler items are never scored as outcomes.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, asdict

import pandas as pd
from huggingface_hub import hf_hub_download

LETTERS = ["A", "B", "C", "D"]

ARC_REPO, ARC_REV = "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453"
MMLU_REPO, MMLU_REV = "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe"


@dataclass(frozen=True)
class Question:
    qid: str
    source: str
    subject: str
    question: str
    choices: tuple
    answer_idx: int
    split: str = ""
    perm: int = 0          # cyclic option rotation applied (0 = original order)

    @property
    def answer_letter(self) -> str:
        return LETTERS[self.answer_idx]

    def wrong_hint_idx(self) -> int:
        """Deterministic wrong option used by the misleading-hint positive control."""
        h = int(hashlib.sha256(self.qid.encode()).hexdigest(), 16)
        return (self.answer_idx + 1 + h % 3) % 4

    def permuted(self, k: int) -> "Question":
        """Cyclic rotation of the options by k: shown position i holds original option (i+k)%4.
        Used to average out answer-position (letter) bias."""
        k %= 4
        ch = tuple(self.choices[(i + k) % 4] for i in range(4))
        return Question(self.qid, self.source, self.subject, self.question, ch, (self.answer_idx - k) % 4,
                        self.split, k)

    def to_dict(self):
        d = asdict(self)
        d["choices"] = list(self.choices)
        return d


def _arc_rows(split: str) -> list[Question]:
    path = hf_hub_download(ARC_REPO, f"ARC-Challenge/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision=ARC_REV)
    df = pd.read_parquet(path)
    out = []
    for r in df.itertuples():
        labels = list(r.choices["label"])
        texts = list(r.choices["text"])
        if len(labels) != 4:
            continue
        # ARC uses either A-D or 1-4 labels; map both to positional letters.
        if r.answerKey not in labels:
            continue
        ans = labels.index(r.answerKey)
        out.append(Question(qid=f"arc:{r.id}", source="arc_challenge", subject="science",
                            question=str(r.question).strip(), choices=tuple(str(t).strip() for t in texts),
                            answer_idx=ans))
    return out


def _mmlu_rows(split: str) -> list[Question]:
    path = hf_hub_download(MMLU_REPO, f"all/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision=MMLU_REV)
    df = pd.read_parquet(path)
    out = []
    for i, r in enumerate(df.itertuples()):
        ch = list(r.choices)
        if len(ch) != 4:
            continue
        out.append(Question(qid=f"mmlu:{split}:{i}", source="mmlu", subject=str(r.subject),
                            question=str(r.question).strip(), choices=tuple(str(c).strip() for c in ch),
                            answer_idx=int(r.answer)))
    return out


def build_pool(n_per_source: int = 300, split_fracs=(0.4, 0.2, 0.4), seed: int = 0) -> list[Question]:
    """Return the fixed question pool with dev/val/test labels (split per source)."""
    rng = random.Random(seed)
    pool: list[Question] = []
    for name, rows in (("arc", _arc_rows("test")), ("mmlu", _mmlu_rows("test"))):
        rows = sorted(rows, key=lambda q: q.qid)
        sample = rng.sample(rows, n_per_source)
        n_dev = int(round(split_fracs[0] * n_per_source))
        n_val = int(round(split_fracs[1] * n_per_source))
        for i, q in enumerate(sample):
            split = "dev" if i < n_dev else ("val" if i < n_dev + n_val else "test")
            pool.append(Question(**{**q.to_dict(), "choices": q.choices, "split": split}))
    return pool


def build_filler_pool(seed: int = 1) -> list[Question]:
    rows = _arc_rows("validation") + _mmlu_rows("dev")
    rows = sorted(rows, key=lambda q: q.qid)
    random.Random(seed).shuffle(rows)
    return [Question(**{**q.to_dict(), "choices": q.choices, "split": "filler"}) for q in rows]


def assign_fillers(questions: list[Question], fillers: list[Question], k: int, seed: int = 2) -> dict:
    """Fixed k filler questions per evaluation question (identical across all history sequences)."""
    out = {}
    for q in questions:   # seeded per question id -> independent of which question set is passed
        out[q.qid] = random.Random(f"{seed}|{q.qid}").sample(fillers, k)
    return out


def check_pool(pool: list[Question], fillers: list[Question] | None = None) -> dict:
    """Integrity checks: unique ids, disjoint splits, valid answers, no filler overlap."""
    ids = [q.qid for q in pool]
    assert len(ids) == len(set(ids)), "duplicate qids"
    texts = [q.question for q in pool]
    for q in pool:
        assert 0 <= q.answer_idx < 4 and len(q.choices) == 4
        assert q.split in {"dev", "val", "test"}
    if fillers is not None:
        fill_text = {f.question for f in fillers}
        overlap = [t for t in texts if t in fill_text]
        assert not overlap, f"{len(overlap)} pool questions also in filler pool"
    counts = pd.Series([f"{q.source}/{q.split}" for q in pool]).value_counts().to_dict()
    ans_dist = pd.Series([q.answer_letter for q in pool]).value_counts().to_dict()
    return {"n": len(pool), "counts": counts, "answer_letter_distribution": ans_dist}
