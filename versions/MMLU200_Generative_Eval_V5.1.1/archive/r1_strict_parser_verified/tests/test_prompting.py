"""Prompt-format tests (no tokenizer needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import config as C  # noqa: E402
from asim_eval.prompting import messages, user_message  # noqa: E402

Q = {"question": "What is 2 + 2?", "choices": {"A": "3", "B": "4", "C": "5", "D": "22"}}


def test_user_message_exact():
    assert user_message(Q) == (
        "Question: What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 22\n\n"
        "Answer the multiple-choice question. End your response with exactly one line: "
        "Final answer: X, where X is A, B, C, or D.")


def test_instruction_in_user_message_only_once():
    assert user_message(Q).count(C.ANSWER_INSTRUCTION) == 1


def test_messages_structure_and_only_system_varies():
    a, b = messages("you are a helpful assistant", Q), messages("let's think step by step", Q)
    assert [m["role"] for m in a] == ["system", "user"]
    assert a[0]["content"] == "you are a helpful assistant" and b[0]["content"] == "let's think step by step"
    assert a[1] == b[1]


def test_no_instruction_in_system_slot():
    assert C.ANSWER_INSTRUCTION not in messages("x", Q)[0]["content"]
