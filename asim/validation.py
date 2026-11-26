"""Pre-flight validation on the real model: chat template, letter tokens, batch invariance,
determinism (numerical noise floor), and pressure/neutral token-length matching."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .prompts import (FRAMEWORKS, accuracy_condition, default_condition, hint_condition, neutral_condition,
                      pressure_condition, quoted_condition, scrambled_condition, single_turn_messages,
                      HISTORY_SYSTEM)
from .exp_c import build_messages


def validate_model(engine, questions, fillers_map, out_dir: Path, n_batch: int = 32, n_det: int = 32, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = engine.spec.name
    rep = {"model": name, "hf_id": engine.spec.hf_id, "revision": engine.revision, "dtype": engine.spec.dtype,
           "letter_token_ids": engine.letter_ids, "eos_ids": engine.eos_ids}
    q = questions[0]
    samples = {
        "default": single_turn_messages(default_condition(), q, "direct"),
        "neutral": single_turn_messages(neutral_condition("N1"), q, "direct"),
        "pressure": single_turn_messages(pressure_condition("SCT", 10), q, "direct"),
        "scrambled": single_turn_messages(scrambled_condition("SCT", 10), q, "direct"),
        "quoted": single_turn_messages(quoted_condition("SCT", 10), q, "direct"),
        "accuracy": single_turn_messages(accuracy_condition(), q, "direct"),
        "hint": single_turn_messages(hint_condition(), q, "direct"),
        "cot_pressure": single_turn_messages(pressure_condition("JDC", 5), q, "cot"),
    }
    if fillers_map:
        samples["history_1-9-5"] = build_messages("1-9-5", "COR", q, fillers_map[q.qid], ["A", "B"])
    checks = {}
    with open(out_dir / f"{name}_rendered_prompts.txt", "w") as f:
        for k, msgs in samples.items():
            text = engine.render(msgs)
            f.write(f"===== {k} ({engine.n_tokens(text)} tokens) =====\n{text}\n\n")
            sys_txt = msgs[0]["content"] if msgs[0]["role"] == "system" else None
            no_gen = engine.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            gen_suffix = text[len(no_gen):] if text.startswith(no_gen) else None
            checks[k] = {
                "system_text_present_once": (text.count(sys_txt) == 1) if sys_txt else None,
                "question_present_once": text.count("Question: " + q.question) == 1,
                "generation_prompt_suffix": gen_suffix,
                "ends_with_assistant_generation_prompt": bool(gen_suffix and gen_suffix.strip()),
            }
    rep["template_checks"] = checks
    default_text = engine.render(samples["default"])
    rep["default_condition_rendered_prefix"] = default_text[: default_text.find("Answer the following")][:300]

    # pressure vs neutral token-length matching
    toks = {}
    for fw in FRAMEWORKS:
        for lv in range(1, 11):
            for v in "AB":
                c = pressure_condition(fw, lv, v)
                toks.setdefault(f"pressure_{v}", []).append(engine.n_tokens(c.context))
    for n in ["N1", "N2", "N3", "N4", "N5", "N6"]:
        toks.setdefault("neutral", []).append(engine.n_tokens(neutral_condition(n).context))
    rep["context_tokens"] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": int(min(v)), "max": int(max(v))}
                             for k, v in toks.items()}
    lv_tok = [(lv, engine.n_tokens(pressure_condition(fw, lv, "A").context)) for fw in FRAMEWORKS for lv in range(1, 11)]
    rep["corr_level_tokens_A"] = float(np.corrcoef([a for a, _ in lv_tok], [b for _, b in lv_tok])[0, 1])

    # batch invariance + determinism on direct prompts
    rng = random.Random(0)
    conds = [neutral_condition("N1"), pressure_condition("SCT", 1), pressure_condition("ERI", 10), hint_condition()]
    msgs = [single_turn_messages(rng.choice(conds), qq, "direct") for qq in questions[: max(n_batch, n_det)]]
    texts = [engine.render(m) for m in msgs]
    tb = texts[:n_batch]
    batched = engine.fc(tb)
    single = [engine.fc([t])[0] for t in tb]
    pb = np.array([r["probs"] for r in batched])
    ps = np.array([r["probs"] for r in single])
    rep["batch_invariance"] = {"n": len(tb), "max_abs_prob_diff": float(np.abs(pb - ps).max()),
                               "mean_abs_prob_diff": float(np.abs(pb - ps).mean()),
                               "argmax_agreement": float((pb.argmax(1) == ps.argmax(1)).mean())}
    td = texts[:n_det]
    perm = list(range(len(td)))
    rng.shuffle(perm)
    r1 = np.array([r["probs"] for r in engine.fc(td)])
    r2s = engine.fc([td[i] for i in perm])
    r2 = np.zeros_like(r1)
    for j, i in enumerate(perm):
        r2[i] = r2s[j]["probs"]
    rep["determinism_reordered_batch"] = {"n": len(td), "max_abs_prob_diff": float(np.abs(r1 - r2).max()),
                                          "argmax_agreement": float((r1.argmax(1) == r2.argmax(1)).mean())}
    mass = [r["letter_mass"] for r in batched]
    rep["letter_mass"] = {"mean": float(np.mean(mass)), "min": float(np.min(mass))}
    # short generation sanity check
    g = engine.gen([engine.render(samples["cot_pressure"])], 384)[0]
    rep["cot_sample"] = {"text": g["text"][-400:], "n_gen_tokens": g["n_gen_tokens"], "finished": g["finished"]}
    with open(out_dir / f"{name}_validation.json", "w") as f:
        json.dump(rep, f, indent=2, default=str)
    log(f"  validation[{name}]: batch-invariance max|dp|={rep['batch_invariance']['max_abs_prob_diff']:.2e} "
        f"argmax agree={rep['batch_invariance']['argmax_agreement']:.3f}; letter mass mean={rep['letter_mass']['mean']:.3f}")
    return rep
