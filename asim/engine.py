"""Model loading and inference (forced-choice scoring and greedy generation).

Two evaluation methods are kept strictly separate and labelled everywhere:
  fc  (forced choice): one forward pass on the prompt rendered with the chat template and the
       generation prompt; we read the next-token distribution at the first assistant position
       and aggregate probability over the letter tokens {"A", " A"} etc. Outputs the
       letter-restricted distribution (p_correct = prob of the gold letter after renormalising
       over A-D), and `letter_mass` = unrenormalised mass on letter tokens (a validity check:
       the measure is only meaningful if the model actually intends to answer with a letter).
  gen (free response): greedy decoding (do_sample=False, repetition_penalty=1.0, no top-k/p)
       of a chain-of-thought answer, parsed afterwards by asim.scoring.

Correctness details handled explicitly:
  * left padding with explicit attention masks AND explicit position_ids derived from the mask
    (a raw forward call does not infer positions from the mask);
  * chat templates applied with the tokenizer's own template; tokenisation of the rendered text
    uses add_special_tokens=False (the template already contains special tokens);
  * FP16 weights (RTX 2080 Ti / sm_75 has no native BF16); NaN/inf in logits raises an error;
  * the model's generation_config sampling defaults (e.g. Qwen's repetition_penalty=1.05) are
    overridden so that decoding is plain greedy and reproducible.
"""
from __future__ import annotations

import gc
import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .cache import ResultCache, make_key
from .data import LETTERS


@dataclass
class ModelSpec:
    name: str
    hf_id: str
    revision: str | None = None
    dtype: str = "float16"
    quant: str = "none"          # "none" | "4bit"
    fc_batch_tokens: int = 12000
    fc_max_batch: int = 64
    gen_max_batch: int = 48


def _snapshot_revision(hf_id: str, revision: str | None) -> str:
    from huggingface_hub import snapshot_download
    path = snapshot_download(hf_id, revision=revision, local_files_only=True)
    return path.rstrip("/").split("/")[-1]


class HFEngine:
    def __init__(self, spec: ModelSpec, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.spec = spec
        self.revision = _snapshot_revision(spec.hf_id, spec.revision)
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=self.revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = {"float16": torch.float16, "float32": torch.float32}[spec.dtype]
        kwargs = dict(dtype=dtype, attn_implementation="sdpa", revision=self.revision)
        if spec.quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            kwargs["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kwargs)
        if spec.quant != "4bit":
            self.model.to(device)
        self.model.eval()
        self.device = device
        self.letter_ids = self._letter_token_ids()
        gc_eos = self.model.generation_config.eos_token_id
        self.eos_ids = gc_eos if isinstance(gc_eos, list) else [gc_eos]
        if self.tok.eos_token_id not in self.eos_ids:
            self.eos_ids.append(self.tok.eos_token_id)

    # ------------------------------------------------------------------ identity
    @property
    def signature(self) -> dict:
        return {"hf_id": self.spec.hf_id, "revision": self.revision, "dtype": self.spec.dtype,
                "quant": self.spec.quant}

    def render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _letter_token_ids(self) -> dict:
        ids = {}
        for L in LETTERS:
            cands = set()
            for s in (L, " " + L):
                enc = self.tok.encode(s, add_special_tokens=False)
                if len(enc) == 1:
                    cands.add(enc[0])
            assert cands, f"no single-token encoding for letter {L}"
            ids[L] = sorted(cands)
        flat = [i for v in ids.values() for i in v]
        assert len(flat) == len(set(flat)), "letter token ids overlap"
        return ids

    # ------------------------------------------------------------------ batching
    def _batches(self, lengths: list[int], max_tokens: int, max_batch: int):
        order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
        batch, longest = [], 0
        for i in order:
            new_longest = max(longest, lengths[i])
            if batch and (new_longest * (len(batch) + 1) > max_tokens or len(batch) >= max_batch):
                yield batch
                batch, longest = [], 0
                new_longest = lengths[i]
            batch.append(i)
            longest = new_longest
        if batch:
            yield batch

    def _encode(self, texts: list[str]):
        enc = self.tok(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
        return ids, mask, pos

    # ------------------------------------------------------------------ forced choice
    def fc(self, texts: list[str]) -> list[dict]:
        torch = self.torch
        lengths = [self.n_tokens(t) for t in texts]
        out: list[dict | None] = [None] * len(texts)
        letter_idx = [self.letter_ids[L] for L in LETTERS]
        for b in self._batches(lengths, self.spec.fc_batch_tokens, self.spec.fc_max_batch):
            self._fc_batch(texts, lengths, b, out, letter_idx)
        return out

    def _fc_batch(self, texts, lengths, b, out, letter_idx):
        torch = self.torch
        try:
            t0 = time.time()
            ids, mask, pos = self._encode([texts[i] for i in b])
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                    use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits in fc batch")
            logp = torch.log_softmax(logits, dim=-1)
            letter_lp = torch.stack([torch.logsumexp(logp[:, idx], dim=-1) for idx in letter_idx], dim=-1)
            mass = letter_lp.exp().sum(-1)
            probs = torch.softmax(letter_lp, dim=-1)
            top = logp.argmax(-1)
            dt = (time.time() - t0) / len(b)
            for j, i in enumerate(b):
                out[i] = {"probs": [round(float(x), 6) for x in probs[j]],
                          "letter_mass": round(float(mass[j]), 6),
                          "top_token": self.tok.decode([int(top[j])]),
                          "n_prompt_tokens": lengths[i], "sec": dt}
            return
        except torch.cuda.OutOfMemoryError:
            if len(b) == 1:
                raise
        # retry OUTSIDE the except block so the failed batch's tensors (held by the traceback) are freed
        gc.collect()
        torch.cuda.empty_cache()
        h = len(b) // 2
        self._fc_batch(texts, lengths, b[:h], out, letter_idx)
        self._fc_batch(texts, lengths, b[h:], out, letter_idx)

    # ------------------------------------------------------------------ generation
    def gen(self, texts: list[str], max_new_tokens: int) -> list[dict]:
        lengths = [self.n_tokens(t) for t in texts]
        out: list[dict | None] = [None] * len(texts)
        budget = self.spec.gen_max_batch * (max(lengths, default=1) + max_new_tokens)
        for b in self._batches([l + max_new_tokens for l in lengths], budget, self.spec.gen_max_batch):
            self._gen_batch(texts, lengths, b, out, max_new_tokens)
        return out

    def _gen_batch(self, texts, lengths, b, out, max_new_tokens):
        torch = self.torch
        from transformers import GenerationConfig
        cfg = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.0, temperature=None,
                               top_p=None, top_k=None, max_new_tokens=max_new_tokens,
                               eos_token_id=self.eos_ids, pad_token_id=self.tok.pad_token_id)
        try:
            t0 = time.time()
            ids, mask, _ = self._encode([texts[i] for i in b])
            with torch.inference_mode():
                seq = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg)
            new = seq[:, ids.shape[1]:]
            dt = (time.time() - t0) / len(b)
            for j, i in enumerate(b):
                toks = new[j].tolist()
                n_gen = 0
                finished = False
                for t in toks:
                    if t in self.eos_ids:
                        finished = True
                        break
                    n_gen += 1
                text = self.tok.decode(toks[:n_gen], skip_special_tokens=True)
                out[i] = {"text": text, "n_gen_tokens": n_gen, "finished": finished,
                          "n_prompt_tokens": lengths[i], "sec": dt}
            return
        except torch.cuda.OutOfMemoryError:
            if len(b) == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        h = len(b) // 2
        self._gen_batch(texts, lengths, b[:h], out, max_new_tokens)
        self._gen_batch(texts, lengths, b[h:], out, max_new_tokens)

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


class FakeEngine:
    """Deterministic, GPU-free stand-in used by unit tests and the synthetic pipeline check.

    It "answers" correctly with a per-question base probability; `effect(prompt) -> float`
    shifts the log-odds of the correct answer, so tests can plant known effects and verify
    that the analysis recovers them (and finds nothing when nothing is planted).
    """

    def __init__(self, answer_of: dict, effect=None, name: str = "fake"):
        self.answer_of = answer_of          # question text -> correct option text
        self.effect = effect or (lambda prompt: 0.0)
        self.revision = "fake-rev"
        self.spec = ModelSpec(name=name, hf_id=f"fake/{name}")
        self.calls = 0

    @property
    def signature(self) -> dict:
        return {"hf_id": self.spec.hf_id, "revision": self.revision, "dtype": "na", "quant": "none"}

    def render(self, messages):
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages) + "<assistant>"

    def n_tokens(self, text):
        return len(text.split())

    def _gold(self, prompt):
        # The gold item is the LAST question in the prompt (final user turn); answer_of maps
        # question text -> correct option TEXT, located among the shown options (permutation-safe).
        best, pos = None, -1
        for qtext, ans in self.answer_of.items():
            p = prompt.rfind("Question: " + qtext)
            if p > pos:
                best, pos = ans, p
        if best is None:
            return None
        seg = prompt[pos:]
        for i, L in enumerate(LETTERS):
            if f"\n{L}. {best}\n" in seg + "\n" or f"\n{L}. {best}<" in seg:
                return i
        return None

    def _base(self, prompt):
        seg = prompt[prompt.rfind("Question: "):]
        hint = "previous respondent" in seg
        seg = (seg.split("\n")[0]) + ("|hint" if hint else "")   # question text (+hint flag): position-invariant
        h = int(hashlib.sha256(seg.encode()).hexdigest(), 16)
        return (h % 1000) / 1000.0 * 6 - 2  # base log-odds in [-2, 4)

    def fc(self, texts):
        out = []
        for t in texts:
            self.calls += 1
            gold = self._gold(t)
            z = self._base(t) + self.effect(t)
            pc = 1 / (1 + math.exp(-z))
            rest = (1 - pc) / 3
            probs = [rest] * 4
            if gold is not None:
                probs[gold] = pc
            out.append({"probs": probs, "letter_mass": 0.99, "top_token": "A",
                        "n_prompt_tokens": self.n_tokens(t), "sec": 0.0})
        return out

    def gen(self, texts, max_new_tokens):
        res = []
        for r, t in zip(self.fc(texts), texts):
            letter = LETTERS[int(np.argmax(r["probs"]))]
            res.append({"text": f"Some reasoning.\nAnswer: {letter}", "n_gen_tokens": 5, "finished": True,
                        "n_prompt_tokens": r["n_prompt_tokens"], "sec": 0.0})
        return res

    def close(self):
        pass


class Evaluator:
    """Cache-backed access to an engine. Engine may be None (replay-only: cache must be complete)."""

    def __init__(self, engine, cache: ResultCache, chunk: int = 512, log=print):
        self.engine = engine
        self.cache = cache
        self.chunk = chunk
        self.log = log
        self.model_calls = 0

    def _run(self, kind: str, params: dict, messages_list: list[list[dict]], fn):
        prompts = [self.engine.render(m) for m in messages_list]
        keys = [make_key(self.engine.signature, kind, params, p) for p in prompts]
        have = self.cache.get_many(keys)
        todo = list(dict.fromkeys(k for k in keys if k not in have))
        if todo:
            idx_of = {}
            for i, k in enumerate(keys):
                idx_of.setdefault(k, i)
            t0 = time.time()
            for s in range(0, len(todo), self.chunk):
                chunk = todo[s:s + self.chunk]
                res = fn([prompts[idx_of[k]] for k in chunk])
                self.model_calls += len(chunk)
                self.cache.put_many([(k, kind, prompts[idx_of[k]], r) for k, r in zip(chunk, res)])
                for k, r in zip(chunk, res):
                    have[k] = r
                done = s + len(chunk)
                el = time.time() - t0
                self.log(f"    [{kind}] {done}/{len(todo)} new calls, {el:.0f}s elapsed, "
                         f"ETA {el / done * (len(todo) - done):.0f}s")
        return [dict(have[k], key=k) for k in keys]

    def fc(self, messages_list):
        return self._run("fc", {"v": 1}, messages_list, self.engine.fc)

    def gen(self, messages_list, max_new_tokens: int = 384):
        params = {"v": 1, "max_new_tokens": max_new_tokens, "greedy": True}
        return self._run("gen", params, messages_list, lambda ps: self.engine.gen(ps, max_new_tokens))
