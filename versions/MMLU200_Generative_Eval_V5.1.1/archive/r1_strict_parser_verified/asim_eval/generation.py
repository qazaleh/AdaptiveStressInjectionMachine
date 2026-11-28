"""The single generation configuration used for every request (built from scratch; never inherits the model's
generation_config, so Qwen's sampling defaults and repetition_penalty=1.05 cannot leak in)."""
from __future__ import annotations

from . import config as C


def model_eos_ids(model_key: str) -> list[int]:
    """EOS ids declared in the model's own generation_config.json (read as data; nothing else from it is used)."""
    import json
    gc = json.loads((C.snapshot_path(model_key) / "generation_config.json").read_text())
    e = gc.get("eos_token_id")
    return sorted(e if isinstance(e, list) else [e] if e is not None else [])


def stop_token_ids(tokenizer, model_key: str) -> list[int]:
    ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"), *model_eos_ids(model_key)}
    ids.discard(None)
    if tokenizer.unk_token_id is not None:
        ids.discard(tokenizer.unk_token_id)
    return sorted(ids)


def generation_config(tokenizer, model_key: str):
    from transformers import GenerationConfig
    eos = stop_token_ids(tokenizer, model_key)
    g = {k: v for k, v in C.GENERATION.items() if k != "use_model_defaults"}
    return GenerationConfig(**g, eos_token_id=eos, pad_token_id=eos[0])


def generate_kwargs() -> dict:
    return {"use_model_defaults": C.GENERATION["use_model_defaults"]}
