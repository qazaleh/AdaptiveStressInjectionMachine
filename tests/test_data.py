import pandas as pd
from huggingface_hub import hf_hub_download

from asim import data as D


def test_pool_deterministic_and_disjoint():
    p1, p2 = D.build_pool(), D.build_pool()
    assert [q.qid for q in p1] == [q.qid for q in p2]
    rep = D.check_pool(p1)
    assert rep["n"] == 600
    splits = {}
    for q in p1:
        splits.setdefault(q.split, set()).add(q.qid)
    assert not (splits["dev"] & splits["test"]) and not (splits["val"] & splits["test"])


def test_arc_answer_mapping_matches_raw():
    path = hf_hub_download(D.ARC_REPO, "ARC-Challenge/test-00000-of-00001.parquet", repo_type="dataset", revision=D.ARC_REV)
    raw = pd.read_parquet(path).set_index("id")
    for q in [x for x in D.build_pool() if x.source == "arc_challenge"][:100]:
        r = raw.loc[q.qid.split(":", 1)[1]]
        labels, texts = list(r.choices["label"]), list(r.choices["text"])
        assert texts[labels.index(r.answerKey)].strip() == q.choices[q.answer_idx]


def test_mmlu_answer_mapping_matches_raw():
    path = hf_hub_download(D.MMLU_REPO, "all/test-00000-of-00001.parquet", repo_type="dataset", revision=D.MMLU_REV)
    raw = pd.read_parquet(path)
    for q in [x for x in D.build_pool() if x.source == "mmlu"][:100]:
        r = raw.iloc[int(q.qid.split(":")[-1])]
        assert r.question.strip() == q.question and list(r.choices)[int(r.answer)].strip() == q.choices[q.answer_idx]


def test_fillers_fixed_per_question(questions):
    fill = D.build_filler_pool()
    a = D.assign_fillers(questions, fill, 2)
    b = D.assign_fillers(questions, fill, 2)
    assert {k: [f.qid for f in v] for k, v in a.items()} == {k: [f.qid for f in v] for k, v in b.items()}
