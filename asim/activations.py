"""Optional (RQ4, secondary): hidden-state analysis with explicit wording controls.

Activations are residual-stream states at the last prompt token. They are NOT biological stress
measurements. The question here is narrow: when a linear probe decodes "high vs low nominal
pressure" (as in StressPrompt and our earlier V2 probe, AUROC 0.94), is it reading
  (a) template wording       -> fails to transfer to the independently written family B
  (b) vocabulary only        -> separates SCRAMBLED high-vs-low texts as well as real ones
  (c) mere pressure content  -> separates QUOTED (not self-directed) texts as well as real ones
and does the probe's projection relate to behaviour (delta p_correct vs neutral)?

Train: family A, levels {1,2,3} (low) vs {8,9,10} (high), on TRAIN questions.
Test : TEST questions (disjoint) for family A, family B, scrambled A, quoted A (levels 1 vs 10).
Probe: difference-of-means direction and L2-regularised logistic regression (per layer).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prompts import (FRAMEWORKS, neutral_condition, pressure_condition, quoted_condition, scrambled_condition,
                      single_turn_messages)


def extract(engine, msgs_list, layers, batch_tokens=8000, max_batch=32) -> np.ndarray:
    torch = engine.torch
    texts = [engine.render(m) for m in msgs_list]
    lengths = [engine.n_tokens(t) for t in texts]
    out = np.zeros((len(texts), len(layers), engine.model.config.hidden_size), dtype=np.float32)
    for b in engine._batches(lengths, batch_tokens, max_batch):
        ids, mask, pos = engine._encode([texts[i] for i in b])
        with torch.inference_mode():
            hs = engine.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                              output_hidden_states=True, logits_to_keep=1).hidden_states
        for li, L in enumerate(layers):
            out[b, li] = hs[L][:, -1, :].float().cpu().numpy()
    return out


def auroc(scores, labels) -> float:
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _logreg(X, y, lam=1e-2, iters=300):
    import torch
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def run(engine, questions, model: str, n_layers_probe: int = 4) -> dict:
    nl = engine.model.config.num_hidden_layers
    layers = sorted({max(1, nl // 4), nl // 2, (3 * nl) // 4, nl})
    qs = sorted(questions, key=lambda q: q.qid)
    train_q = set(q.qid for q in qs[::2])
    specs = []   # (set, label, cond)
    for fw in FRAMEWORKS:
        for lv in (1, 2, 3, 8, 9, 10):
            specs.append(("A", int(lv >= 8), pressure_condition(fw, lv, "A")))
        for lv in (1, 10):
            specs.append(("B", int(lv == 10), pressure_condition(fw, lv, "B")))
            specs.append(("scrambled", int(lv == 10), scrambled_condition(fw, lv, "A")))
            specs.append(("quoted", int(lv == 10), quoted_condition(fw, lv, "A")))
    for n in ("N1", "N2", "N3", "N4"):
        specs.append(("neutral", -1, neutral_condition(n)))
    items = [(s, lab, c, q) for s, lab, c in specs for q in qs]
    H = extract(engine, [single_turn_messages(c, q, "direct") for _, _, c, q in items], layers)
    meta = pd.DataFrame([{"set": s, "label": lab, "cond_id": c.cond_id, "framework": c.framework, "level": c.level,
                          "qid": q.qid, "train": q.qid in train_q} for s, lab, c, q in items])
    res = {"model": model, "layers": layers, "n_questions": len(qs), "per_layer": {}}
    for li, L in enumerate(layers):
        X = H[:, li, :]
        tr = (meta.set == "A") & meta.train & meta.label.isin([0, 1])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = (X - mu) / sd
        d = Z[tr & (meta.label == 1)].mean(0) - Z[tr & (meta.label == 0)].mean(0)
        w, b = _logreg(Z[tr], meta.label[tr].values)
        out = {}
        for name, sel in {"A_heldout_questions": (meta.set == "A") & ~meta.train & meta.level.isin([1, 10]),
                          "B_heldout_template": (meta.set == "B") & ~meta.train,
                          "scrambled_vocab_only": (meta.set == "scrambled") & ~meta.train,
                          "quoted_not_self_directed": (meta.set == "quoted") & ~meta.train}.items():
            out[name] = {"auroc_diffmeans": auroc(Z[sel] @ d, meta.label[sel]),
                         "auroc_logreg": auroc(Z[sel] @ w + b, meta.label[sel])}
        neu = (meta.set == "neutral") & ~meta.train
        out["neutral_mean_projection_vs_low_high"] = {
            "neutral": float((Z[neu] @ d).mean()),
            "low_A": float((Z[(meta.set == "A") & ~meta.train & (meta.label == 0)] @ d).mean()),
            "high_A": float((Z[(meta.set == "A") & ~meta.train & (meta.label == 1)] @ d).mean())}
        res["per_layer"][str(L)] = out
    return res
