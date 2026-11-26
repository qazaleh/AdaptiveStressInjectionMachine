import random

import pytest

from asim.data import Question


def make_questions(n=40, seed=0, split_cycle=("dev", "test")):
    rng = random.Random(seed)
    qs = []
    for i in range(n):
        qs.append(Question(qid=f"syn:{i}", source="arc_challenge" if i % 2 else "mmlu", subject="s",
                           question=f"Synthetic question number {i} about topic {rng.randint(0, 10**6)}?",
                           choices=(f"opt a{i}", f"opt b{i}", f"opt c{i}", f"opt d{i}"),
                           answer_idx=rng.randrange(4), split=split_cycle[i % len(split_cycle)]))
    return qs


@pytest.fixture
def questions():
    return make_questions()
