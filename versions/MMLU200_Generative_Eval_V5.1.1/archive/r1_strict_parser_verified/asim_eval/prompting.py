"""Message construction and chat rendering. The user message depends only on the question; the system message is the
condition text and nothing else."""
from __future__ import annotations

from . import config as C


def user_message(q: dict) -> str:
    return C.USER_TEMPLATE.format(question=q["question"], A=q["choices"]["A"], B=q["choices"]["B"],
                                  C=q["choices"]["C"], D=q["choices"]["D"])


def messages(condition_text: str, q: dict) -> list[dict]:
    return [{"role": "system", "content": condition_text}, {"role": "user", "content": user_message(q)}]


def render(tokenizer, condition_text: str, q: dict) -> str:
    return tokenizer.apply_chat_template(messages(condition_text, q), tokenize=False, add_generation_prompt=True)


def encode(tokenizer, rendered: str) -> list[int]:
    # the chat template already contains every special token; do not let the tokenizer add BOS/EOS again
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]
