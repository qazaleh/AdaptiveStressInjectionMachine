# Adaptive Stress Injection Machine (ASIM)

ASIM is a controlled study of **psychological-pressure framing** in prompts and its effect on
reasoning reliability in small open-weight LLMs. It covers fixed dose-response, adaptive pressure
testing, and pressure-history (order) effects. "Stress" means experimentally induced pressure
framing only. Nominal intensity levels are not validated psychological measurements.

- Main results: [`results/RESULTS.txt`](results/RESULTS.txt)
- Literature and novelty review: [`research/NOVELTY_AUDIT.md`](research/NOVELTY_AUDIT.md)
- Design, confound controls and decisions: [`research/DESIGN.md`](research/DESIGN.md)

## Commands

```bash
uv sync                                    # pinned env (torch 2.9.1, transformers 4.57.6)
uv run pytest -q                           # unit + synthetic planted-effect tests (no GPU)
uv run python run.py --mode smoke          # ~2 min: model validation + tiny end-to-end run
uv run python run.py --mode pilot          # ~20 min: feasibility pilot on validation questions
uv run python run.py --mode full           # all experiments, both models (~5.5 GPU-hours on an RTX 2080 Ti), resumable
uv run python run.py --mode full --stages analyze           # re-analyse only (CPU)
uv run python run.py --mode full --stages Breplay analyze   # re-run controller replay only
uv run python run.py --mode full --models smollm2-1.7b      # one model only
```

Models must be in the local Hugging Face cache, because runs use `HF_HUB_OFFLINE=1`. To fetch them:

```bash
uv run huggingface-cli download Qwen/Qwen2.5-3B-Instruct
uv run huggingface-cli download HuggingFaceTB/SmolLM2-1.7B-Instruct --include "*.json" "*.safetensors" "*.txt"
```

Every model call is cached in `results/cache/<model>.sqlite`, keyed by model, revision, dtype, call
type, parameters and the rendered prompt; each row stores the prompt and the response. Re-running a
stage after an interruption resumes, and completed calls are never repeated.

## Layout

```
asim/data.py         benchmark loading (ARC-Challenge, MMLU), fixed splits, filler pool
asim/prompts.py      pressure bank access, control conditions, chat messages, lint rules
prompts/prompt_bank.yaml   80 pressure prompts (4 frameworks x 10 levels x 2 template families) + 6 neutral
asim/engine.py       HF inference: forced-choice letter scoring, greedy generation, FakeEngine, cached Evaluator
asim/cache.py        SQLite result cache
asim/scoring.py      deterministic scoring and answer parsing
asim/stats.py        bootstrap, sign-flip tests, McNemar, Holm/BH, dose-response shape tests
asim/exp_a.py        Experiment A: fixed dose-response with controls
asim/controllers.py  random, grid, escalation, sequential halving, top-two TS, structured Bayesian TS, +uq
asim/exp_b.py        Experiment B: replay protocol, spike-in calibration, live closed loop
asim/exp_c.py        Experiment C: pressure-history / order design and analysis
asim/exp_d.py        Experiment D gate: does history order carry predictive value?
asim/validation.py   chat template, letter tokens, batch invariance, determinism, length matching
asim/analysis.py     metrics.json, detailed_results.csv, plots
configs/             smoke / pilot / full configs, model specs
results/             outputs (full mode); results/pilot, results/smoke for the other modes
```

## Outputs (full mode)

- `results/RESULTS.txt`: short interpretation.
- `results/metrics.json`: all computed statistics.
- `results/detailed_results.csv`: per-condition table for every experiment and model.
- `results/raw/<model>/*.csv.gz`: per-item records (prompt metadata, responses, scores, cache keys).
- `results/validation/`: rendered prompts per model, validation JSON.
- `results/runs/`: run metadata (config, model revisions, versions, timings, call counts).
- Plots: `plot_pressure_vs_accuracy.png`, `plot_controller_query_efficiency.png`, `plot_pressure_history.png`.

## Licences

- Qwen2.5-3B-Instruct: Qwen Research License (research use).
- SmolLM2-1.7B-Instruct: Apache-2.0.
- ARC: CC BY-SA 4.0.
- MMLU: MIT.
