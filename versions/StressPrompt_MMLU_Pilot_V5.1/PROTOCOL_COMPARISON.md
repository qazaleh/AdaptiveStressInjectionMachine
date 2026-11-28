# MMLU protocol: StressPrompt paper vs previous ASIM runs vs proposed V5.1 pilot

**Status: configuration only.** No model inference was run.

**Sources.**
- **Paper:** arXiv 2409.17167v2 HTML body. Quotes are verbatim. The appendix ("A more detailed description of the
  experimental setup is provided in the Appendix") was **not retrieved**, because the PDF exceeded the fetch size
  limit.
- **ASIM:** the run configurations and code in this repository.

**Columns.**
- **P1** = `StressPrompt_Performance_200Q`; the SmolLM2 200Q runs and the stopped `StressPrompt_3Bench_Baseline` MMLU
  leg use the same method.
- **P2** = `StressPrompt_TwoModel_Baseline`.

| Setting | Paper (quoted, or "not stated") | P1: custom generative | P2: lm-eval | **Proposed pilot** |
|---|---|---|---|---|
| Framework | "lm_eval framework with default settings"; version not stated | frozen V1 HFEngine (not lm-eval) | lm-eval 0.4.13 | lm-eval 0.4.13 (commit ddd67220), task YAML unchanged |
| Benchmark | "MMLU" and "MMLU-P" (separate rows); "Leaderboard 2" | MMLU (cais/mmlu, 200 fixed items) | MMLU, 20 of the 200 | MMLU, the same 200 fixed items (52 `mmlu_<subject>` tasks, `samples=`) |
| Few-shot | not stated | 0 | **5** (multi-turn) | task default = **0** |
| Prompt | not stated | user: question + options + "Answer with only A, B, C, or D." | lm-eval doc_to_text, ending "Answer:" | lm-eval doc_to_text, ending "Answer:" |
| Chat template | "specific dialogue tokens were used"; template not named | yes (tokenizer template) | yes | **yes** (ASIM choice; lm-eval CLI default is no) |
| Stress prompt placement | "via system prompts" / "as a system instruction" | system message = text | system = text + "\n\n" + subject description | system = text + "\n\n" + subject description |
| Baseline 1 | "you are a helpful assistant" | "you are a helpful assistant" (P1) / **"You are a helpful assistant."** (3Bench) | **"You are a helpful assistant."** | **"you are a helpful assistant"** |
| Baseline 2 | "let’s think step by step" (typographic apostrophe in the HTML) | **absent** | **absent** | **"let's think step by step"** (straight apostrophe, as you specified) |
| Baseline placement | not stated | system slot | system slot | system slot (same as stress prompts) |
| Temperature / decoding | "temperature was set to 0"; nothing else stated | greedy, repetition_penalty 1.0, 8 new tokens | none (log-likelihood) | none: no generation, so temperature is not applicable and scoring is deterministic |
| Answer extraction | not stated | regex letter parser; invalid = incorrect | none (argmax over A–D log-likelihoods) | none (argmax over log-likelihoods of "A".."D" as the first assistant token) |
| Metric | "evaluation metric specific to the task" | accuracy on the parsed letter | `acc` | `acc` (lm-eval default for mmlu) |
| Aggregation | mean over the prompts in a level (Eq. 1, Table 1) | per condition | per condition | per condition; level means computed later |
| Precision / batch | A100; precision and batch not stated | FP16; batch 48 or 16 | FP16; batch 2 | FP16; **batch 1** for every condition and both models |
| Seeds | not stated | n/a (greedy) | lm-eval defaults plus 42 | lm-eval simple_evaluate defaults (inert at 0-shot) |
| Models | Llama-3/3.1 8B and 70B, Phi-3-mini, Qwen2-7B/72B, Mistral-7B (Instruct) | Qwen2.5-3B; SmolLM2-1.7B | Qwen2.5-3B (Llama gated) | Qwen2.5-3B-Instruct, SmolLM2-1.7B-Instruct |
| Conditions | 100 human-rated prompts + 2 baselines | V3 prompts + controls + 1 baseline | 270 V3 prompts + 540 controls + 1 baseline | 120 V5.1 prompts + 12 controls + 2 baselines = 134 |

## Discrepancies that remain after the proposed configuration

1. **Paper settings not stated:**
   - lm-eval version;
   - few-shot count;
   - chat template name;
   - prompt format;
   - log-likelihood vs generation scoring;
   - answer extraction;
   - precision, batch size and seeds;
   - baseline placement.

   The pilot fixes each of these explicitly (the `source` field in `PILOT_CONFIG.json`). It does not claim to match
   the paper on any of them.
2. **The paper's MMLU numbers.** Llama-3-8B-Instruct is reported at Base 35.07 and CoT 32.36, with levels ranging
   27.06–56.02. That is far below commonly reported lm-eval MMLU accuracy for this model, so the paper's MMLU
   configuration probably differs from the lm-eval `mmlu` defaults in ways the text does not state. It cannot be
   reconstructed from the available text.
3. **"let's think step by step" under log-likelihood scoring.** It is only system text and cannot elicit reasoning,
   because nothing is generated. The paper does not say how its CoT baseline was scored.
4. **Few-shot count differs from P2 (5 → 0)** and the prompt and scoring differ from P1 (generation + parser →
   log-likelihood). Pilot results are therefore not directly comparable with P1 or P2.
5. **Delimiter under the chat template.** lm-eval 0.4.13 scores the letter with no leading space, as the first
   assistant token. This is verified in the render check and matches P2's rendered inputs.
6. **Apostrophe.** The baseline uses a straight apostrophe, as you specified. The paper's HTML shows a typographic
   one, and the paper's actual string is unknown.
