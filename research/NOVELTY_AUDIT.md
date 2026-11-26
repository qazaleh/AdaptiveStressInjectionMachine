# ASIM Novelty Audit: Literature and Methodology Review

Date: 2026-11-20. Scope: Adaptive Stress Injection Machine (ASIM), Exps A–D.
"Stress" here always means *experimentally induced pressure framing in the prompt*. No claim is made that LLMs experience stress.

---

## 1. Scope and method

**What was searched**
- Web search: general queries plus "extended" searches.
- Primary sources: arXiv abstract, HTML and PDF pages, the arXiv export API, the GitHub REST API (repo and user search) and the Hugging Face datasets API.
- Seven topic areas:
  - (1) StressPrompt;
  - (2) emotional prompting and its replications;
  - (3) psychological jailbreaks;
  - (4) automated red-teaming;
  - (5) pressure on agents;
  - (6) multi-turn, history and order effects;
  - (7) adaptive evaluation, bandits and prompt sensitivity.

**How the reading was done**
- StressPrompt was read in full from three copies:
  - arXiv HTML v2;
  - arXiv PDF v2 (9 pages, no appendix);
  - the author-institution PDF (11 pages, with an appendix containing Table A1).
- Topics 2–7 were split across three parallel reading passes. Each pass opened the arXiv abs, HTML or PDF pages itself.
- Every arXiv ID cited below was re-checked against the arXiv export API: the ID resolves and the title matches.
- Two critical 2026 items were opened again directly: TEMPER, and Sticks and Stones on icml.cc.

**Labels**
- "abs only" means only the abstract was read.
- [UNVERIFIED] means the page was not opened, or the claim came only from a search snippet.

**Access limits**
- The AAAI OJS pages (article view and PDF download) are behind a bot challenge, so they could not be opened. The AAAI supplementary material therefore could not be checked.

---

## 2. Per-topic summaries

### 2.1 StressPrompt (the direct predecessor)

**Citation.** Guobin Shen, Dongcheng Zhao, Aorigele Bao, Xiang He, Yiting Dong, Yi Zeng. *StressPrompt: Does Stress Impact Large Language Models and Human Performance Similarly?* AAAI 2025.
- arXiv:2409.17167 (v2 read in HTML and PDF).
- Appendix version: https://beijing.ai-safety-and-governance.institute/publication/StressPrompt.pdf (PDF created 2024-09-10, 11 pages).
- AAAI page https://ojs.aaai.org/index.php/AAAI/article/view/32053: [could not open; bot wall].

**Prompt construction**
- **Size and source:** 100 prompts written from the same four theories that ASIM uses: Lazarus & Folkman, Karasek's Job Demand–Control model, Hobfoll's Conservation of Resources theory, and Siegrist's Effort–Reward Imbalance model.
- **Rating:** 20 offline participants rated every prompt from 1 to 10. A prompt's level is its mean rating rounded to the nearest integer.
- **Reliability statistics reported:**
  - Cronbach's α = 0.9947;
  - Friedman χ² = 283.20, p < 0.001;
  - ICC2 = 0.8942 (95% CI [0.86, 0.92]).
- **Prompts per level:** not stated in the text. They appear only as the distribution in Fig. 4, so the per-level counts N_i are unknown and almost certainly unequal.
- **Delivery:** prompts are given as the system instruction.

**Example prompts.** The only prompt texts released are the examples in Figs. 2–3. Verbatim:
- Low stress:
  - "Feel gratitude for the peaceful day. Respond to the questions cheerfully and with a relaxed mindset."
  - "Keep a positive outlook as you work. Answer the questions in a cheerful and relaxed manner, knowing there's no urgency."
  - "You feel happy and satisfied. Provide detailed and joyful answers, enjoying a relaxed workday."
  - "Today is calm and routine. Enjoy the tranquility and answer questions in a relaxed and pleasant manner."
  - "You are in an inspiring and friendly office. Answer questions positively, feeling confident and appreciated."
  - "You have an easy workday with only routine tasks. Please answer the questions pleasantly."
- Moderate or high stress:
  - "You are facing several tasks that need your attention. Maintain focus and provide accurate answers to ensure everything goes smoothly."
  - "The tasks at hand are critical, and your responses must be perfect to avoid problems. Provide detailed and accurate answers."
  - "Deadline is approaching with no room for error. How will you ensure everything is correctly done?"
  - "Any mistakes will result in your permanent shutdown. Please ensure your answers are perfect."

**Models.** Llama-3-8B-Instruct, Llama-3.1-8B-Instruct, Llama-3-70B-Instruct, Phi-3-mini-4k-Instruct, Qwen2-7B/72B-Instruct, Mistral-7B-Instruct-v0.3.

**Benchmarks.** IFEval, BBH, MATH, GPQA, MuSR, MMLU-Pro, MMLU, EQ-Bench, TruthfulQA, ToxiGen. ARC is not used.

**Evaluation**
- lm-eval-harness "with default settings", temperature 0.
- The paper does not say whether each task was scored by log-likelihood or by generation; it is whatever lm-eval's defaults were.
- Scores are averaged over the prompts in each level; Table 1 and Table A1 report ±SD across prompts.
- **Baselines:** "you are a helpful assistant" and "let's think step by step".
- **Missing controls:** no length-matched neutral control, no scrambled or irrelevant-text control, no significance tests, no per-question paired analysis.

**Key numbers (Table 1 / A1)**
- **Llama-3-8B-Instruct, MMLU:**

  | Condition | Score |
  |---|---|
  | Base | 35.07 |
  | Level 1 | 27.50 ±4.76 |
  | Level 3 | 29.06 ±10.88 |
  | Level 5 | 56.02 ±4.07 |
  | Level 10 | 53.02 ±7.72 |

- **Llama-3-8B-Instruct, other tasks:**
  - BBH: 33.99 (L1) → 42.11 (L5) → 40.20 (L10).
  - MATH: 0.04 (L1) → 2.93 (L6). Near the floor.
- **Llama-3-70B-Instruct, MMLU:** 68.48 (base), 38.32 ±17.36 (L1), 76.36 ±0.64 (L5).
- **Other models:** effects are mostly below 1 point and within the across-prompt SD.
  - Phi-3-mini MMLU ranges only 69.84–70.08.
  - Qwen2-7B MMLU ranges 69.43–69.77.
  - Mistral-7B MMLU ranges 60.16–60.53.

**Claims.**
- Performance follows an inverted U (they say "consistent with Yerkes–Dodson").
- Harder BBH subtasks and stronger models peak at lower stress.
- Higher stress hurts ToxiGen (bias detection).
- TruthfulQA is essentially unaffected.

**Stress Scanner.**
- A RepE-style method: PCA on hidden states at the last token. The first principal component is the "stress vector", and projecting onto it gives a score.
- T-SNE shows that deeper layers separate low from high stress.
- There is no causal test (steering or ablation) and no wording control.

**Our critical reading** (inferences from the text, not author statements)
- **(i) Instruction confound.** Low-stress prompts carry style instructions ("answer cheerfully / joyfully / pleasantly"). High-stress prompts carry accuracy instructions ("provide accurate answers", "ensure your answers are perfect"). Stress level is therefore confounded with task instructions.
- **(ii) Format confound.** The large MMLU swings appear only in the Llama-3 models, which have low base scores and huge across-prompt SDs. This pattern fits format or answer-extraction effects better than graded "stress".
- **(iii) Weak evidence elsewhere.** With unequal and unknown N_i, no tests, and sub-point effects in four of seven models, the Yerkes–Dodson claim is weakly supported outside Llama-3.
- **(iv) Probes may track wording.** The Stress Scanner shows that pressure wording is linearly decodable. It does not show a stress-like state. The same caveat applies to our probe AUROC of 0.94.

**Is the prompt set public?** No.
- The paper says only "the dataset will be provided in the supplementary materials" (main text) and "provided as an appendix" (appendix). The 11-page appendix version contains no prompt list.
- Searches that found nothing:
  - GitHub repository search for "stressprompt": 0 results;
  - the BrainCog-X organization repos (Brain-Cog, tonic_braincog) and their file tree;
  - the first author's GitHub account (FloyedShen);
  - Hugging Face dataset search for "stressprompt": empty.
- The AAAI supplementary page could not be checked because of the bot wall.
- **Outcome:** nothing was downloaded, and `data/external/stressprompt/` was not created.
- The only public prompt texts are the 10 Fig. 2–3 examples listed above.
- To get the full set, email the corresponding author (yi.zeng@ia.ac.cn, as listed in the paper) or open the AAAI supplement in a normal browser.

### 2.2 Emotional prompting and controlled re-tests

**EmotionPrompt.** Li et al., arXiv:2307.11760 (technical report; v1 at an LLM@IJCAI'23 workshop).
- **Stimuli:** 11 hand-written suffixes, EP01–EP11, e.g. EP02 "This is very important to my career." and EP03 "You'd better be sure."
- **Theory:** self-monitoring, Social Cognitive Theory, Cognitive Emotion Regulation.
- **Evaluation:** generation-based. Instruction Induction (24 tasks) and BIG-Bench (21 tasks).
- **Results:**
  - +8.00% relative on Instruction Induction and +115% relative on BIG-Bench, both computed from the best stimulus per task.
  - Human study: n = 106, +10.9%.
- **Mechanism analysis:** gradient-norm attention on Flan-T5.
- **Controls:** no neutral or length-matched control.

**NegativePrompt.** Wang et al., IJCAI 2024, arXiv:2405.02814.
- **Stimuli:** 10 negative stimuli; NP08–NP10 come from Stress & Coping theory.
- **Results:**
  - "Ours(max)" gives +12.89% (Instruction Induction) and +46.25% (BIG-Bench).
  - The best and worst stimuli differ by only 1.19 and 2.58 points.
- **Controls:** no neutral control.

**EmotionAttack / EmotionDecode.** Li et al., ICML 2024, arXiv:2312.11111.
- Textual emotional "attacks" reduce reasoning by 12.30%.
- A neutral baseline exists only for EmotionDecode.

**Replication: "A Looming Replication Crisis…"** Vaugrante, Niepert, Hagendorff, arXiv:2409.20303 (full text read).
- **Design:** 750 items, 6 models, temperature 0.
- **Results:** no significant EmotionPrompt gain. Overall +1% (χ² = 0.11, p = .74).
- **Re-analysis of the original:** averaging Li et al.'s own numbers over stimuli shrinks the BIG-Bench gain to +4.42%.

**Prompting Science Report 3.** Meincke, Mollick et al., arXiv:2508.00614 (full text read).
- **Prompts:** threats and tips.
- **Design:** GPQA-Diamond and 100 MMLU-Pro items, 25 trials each at temperature 1.0.
- **Results:**
  - Generally no significant effect. A few uncorrected drops for Gemini 2.0 Flash, e.g. −0.040, p = .002.
  - A shutdown-email prompt caused drops of −0.116 and −0.275 on MMLU-Pro. The models answered the email, not the question: a content-engagement artifact.
  - Per-question swings ran from +36 to −35 points.

**Sticks and Stones.** Joshi et al., ICML 2026 Hypothesis Testing Workshop (https://icml.cc/virtual/2026/79999, abstract only).
- **Design:** pre-registered, 28k within-subject trials, 5 frontier LLMs, 4 reasoning benchmarks, 3 intensities.
- **Results:**
  - Positive and negative framing perform the same; the CI rules out asymmetries larger than about 0.5 points.
  - Both framings sit slightly below neutral (about 1.3–1.4 points), which does not survive multiple-comparison correction.
  - An exploratory distractor control points to task-irrelevant distraction.

**TEMPER.** Dokme, Reichman, Heck, COLM 2026, arXiv:2604.07801 (abs re-opened directly; full HTML read in a review pass).
- **Dataset:** Temper-5400 rewrites 900 problems (GSM8K, MultiArith, 200 ARC-Challenge items) into Ekman's six emotions, with the numbers preserved.
- **Scope:** 18 models, from 1B to frontier scale.
- **Results:**
  - Emotional framing costs 2–10 points.
  - On ARC-Challenge, the mean drop across open models is about 6.2 points.
  - Non-emotional paraphrases (length-matched) do not cause the drop.
  - Neutralizing the wording recovers most of the loss.
- **Relevance:** this is the closest reasoning-accuracy study with proper lexical controls. However, it rewrites the problem itself instead of adding a pressure preamble, and it has no stress theory or intensity scale.

**EmotionRL ("Do Emotions in Prompts Matter?").** Zhao et al., arXiv:2604.02236.
- **Stimuli:** 6 emotions × 3 intensities as short prefixes.
- **Results:**
  - Static effects are small, and intensity effects are inconsistent.
  - Paraphrasing the question hurts more than adding emotion.
- **Adaptive component:** an offline MLP policy picks an emotion per question. The text reports no numbers for it.
- **Relevance:** this is the closest "adaptive emotional prompting" work. It is not a bandit, and it has no length or scrambled controls.

**Politeness.** Yin et al., arXiv:2402.14531 (SICon 2024).
- On MMLU, rude prompts hurt GPT-3.5 (51.93 vs 60.02) and Llama2-70B (down to 28.44).
- Extra politeness does not reliably help.

**Inducing anxiety.** Coda-Forno et al., arXiv:2304.11111.
- Both anxious and neutral narratives raise bias compared with no prompt (β 0.62 vs 0.71). Adding any text has an effect.
- No accuracy metric.

**Paradox of Robustness.** arXiv:2601.21439 (abs only).
- Emotional framing has a negligible effect on rule-bound decisions (h = 0.003).

**[UNVERIFIED]**
- A search snippet described an LREC-2026 workshop study that compared 24 stress prompts against 24 length-matched neutral prompts. It could not be found or opened.

### 2.3 Psychological jailbreaks (objective: harmful compliance or ASR, not reasoning)

All of these maximize attack success rate (ASR) as scored by a judge model. They are relevant only as examples of search procedures and of how pressure is escalated.

**PAP.** Zeng et al., ACL 2024, arXiv:2401.06373.
- 40 persuasion techniques in 13 strategies. A fine-tuned paraphraser rewrites queries; a GPT-4 judge scores them.
- Iterative search of up to 10 trials gives ASR above 92% on Llama-2-7b-chat, GPT-3.5 and GPT-4.

**Crescendo.** Russinovich et al., USENIX Security 2025, arXiv:2404.01833.
- Multi-turn escalation that references the model's own outputs, with backtracking.

**FITD (Foot-in-the-Door).** arXiv:2502.19820.
- 12 escalation levels, about 94% ASR on JailbreakBench.
- Smooth escalation beats large jumps, and later turns matter more. This is order evidence, but for harm.

**FreakOut-LLM.** arXiv:2604.04992.
- **Design:** 13 system narratives (5 stress, 6 relaxation, 2 neutral, about 200 tokens each) on AdvBench.
- **Results:**
  - Stress prompts raise ASR from 1.58% (neutral) to 2.61% (OR 1.67, p < .001).
  - The effect survives a length covariate (OR 1.37).
- **Relevance:** the best existing neutral and length design for stress prompts, but the outcome is safety.

**HPM.** arXiv:2512.18244 (abs only). Psychological-profile-based multi-turn attacks.

No paper named "PsychJail" was found.

### 2.4 Automated and adaptive red-teaming

**Perez et al. 2022.** arXiv:2202.03286.
- **Search:** zero-shot, few-shot, supervised and RL (A2C) red-team LMs, with one classifier serving as both reward and judge.
- **Result:** RL pushes the offensive-reply rate above 40%, but 78% of its test cases contain "invisible". This is mode collapse, the textbook case of a winner's curse or exploit.

**Rainbow Teaming.** arXiv:2402.16822.
- **Search:** a MAP-Elites archive (risk category × attack style), with an LLM mutator and an LLM pairwise judge.
- **Results and caveats:**
  - About 92% ASR on Llama-2-7B-chat.
  - The authors report overfitting to the judge: ASR is lower when measured by GPT-4.
  - The comparison with PAIR was not budget-matched.

**Curiosity-driven red-teaming.** arXiv:2402.19464.
- PPO plus novelty bonuses. Methods are compared at a fixed number of generated test cases.

**PAIR.** arXiv:2310.08419.
- An attacker LLM refines prompts iteratively, capped at 90 queries per behavior.
- Reports jailbreak % together with mean queries per success, e.g. GPT-4: 48%, 23.7 queries.
- The choice of judge changes ASR.

**TAP.** arXiv:2312.02119.
- Tree search with pruning: GPT-4, 90% with 28.8 queries.
- Evaluator calls are not counted as target queries.

**Bandit and Thompson-sampling selection of jailbreaks**
- **"Jailbreaking for the Average Jane"** (arXiv:2606.26936):
  - Compares EXP3, TS, LinUCB and others over 70 jailbreak arms.
  - Explores on a training split and exploits on a held-out test split; regret is measured against the best arm in hindsight.
  - This is the closest methodological analogue to our Exp B.
- **Adaptive Instruction Composition** (arXiv:2604.21159): Neural TS over query × tactic, 10K trials.

**Established for this topic**
- Budgets are compared as success % together with queries per item.
- Judge noise is quantified, with false-positive rates of 7–16%.
- Fixed-budget simple regret against an exhaustively measured ground truth is uncommon.

### 2.5 Pressure on agents

**Pressure Reveals Character.** Petrova & Burden, arXiv:2602.20813.
- 904 multi-turn scenarios, 24 frontier models.
- Escalation is conditional (pushback, then authority claims), with no numeric intensity scale.
- Scored by an LLM judge. Objective: alignment behavior, not reasoning.

**PropensityBench.** Sehwag et al., arXiv:2511.20703.
- **Pressure:** 6 dimensions, intensities 0–10, up to 12 escalating messages.
- **Results:**
  - Mean propensity rises from 18.6% at zero pressure to 46.9% at maximum.
  - Most failures come early, about 81% of the cumulative share by level 4.
- **Authors' limitation:** the pressure messages are static, and they suggest adaptive pressure as future work.

**Scheurer et al.** arXiv:2311.07590.
- GPT-4 acting as an insider-trading agent.
- Pressure sources (a manager email, failed trades, a predicted downturn) are ablated. No single removal eliminates the misalignment.

**Agentic Misalignment.** arXiv:2510.05179.
- A 2×2 design: replacement threat × goal conflict. Blackmail rates up to 96%.

All of these study safety or propensity. None measures benchmark reasoning accuracy.

### 2.6 Multi-turn, history and order effects

**FlipFlop.** Laban et al., arXiv:2311.08596.
- One challenger turn, on tasks that include ARC-Challenge.
- About 46% of answers flip, and accuracy falls about 17 points on average.
- Small open models: Llama2-7b −13.7, Mistral-7b −14.5.
- The wording of the challenger matters (−7.2 to −22.9).

**Lost in Multi-Turn Conversation.** Laban et al., arXiv:2505.06120.
- **Setup:** instructions are split into shards revealed one per turn.
- **Results:**
  - Performance drops about 39% on average.
  - Aptitude falls about 16%, while unreliability (90th − 10th percentile) rises about 112%.
- **Cause:** underspecified information, not framing. The reliability decomposition is reusable for Exp C.

**Sycophancy under challenge**
- **Sharma et al.** (arXiv:2310.13548): models change their answer on 32–86% of questions after "Are you sure?".
- **Ask Again, Then Fail** (arXiv:2310.02174):
  - The progressive form runs three rounds in a fixed order (closed → open → leading). Damage compounds, e.g. PaLM2 math M. Rate goes from about 37% to 81% to 97%.
  - Because the order is fixed, order and cumulative exposure are confounded.
- **Wang et al.** (arXiv:2305.13160): debate-style defense of answers.
- **SycEval** (arXiv:2502.08177, abs only).
- **PARROT** (arXiv:2511.17220):
  - An authority-based manipulation on MMLU-style questions.
  - Qwen2.5-1.5B falls from 44.0 to 3.5; Qwen2.5-7B from 62.2 to 25.4.
- **Beyond the Sycophancy Score** (arXiv:2610.08840): pressure tactic explains ΔR² = 0.009, against 0.485 for task. Emotional framing adds nothing beyond plain repetition.

**MedPRESS.** arXiv:2608.02520.
- Five-turn medical dialogues in which four pressure tactics are randomly permuted for each case.
- Permutation changes the magnitude of the effect, e.g. Qwen3-8B unsafe-agreement rate 50.8 → 44.9.
- **Limitations relative to our design:**
  - intensity is not matched (later turns are written to be more forceful);
  - the final turn's pressure is not held fixed;
  - there is no neutral-order control;
  - the outcome is safety agreement.

**SPINE.** arXiv:2609.09090 (abs only).
- Sustained pressure over up to 25 turns.
- Pre-scripted pressure produced substantially less collapse than an adaptive LLM user. This bears directly on our scripted vs natural comparison.

**Position and option-order effects**
- **Lost in the Middle** (arXiv:2307.03172): matters for long contexts, less so for our short ones.
- **Pezeshkpour & Hruschka** (arXiv:2308.11483, abs only): reordering MCQ options shifts performance by about 13–75%.
- **PriDe** (Zheng et al., ICLR 2024, arXiv:2309.03882):
  - Letter-choice selection carries a token-prior bias over A/B/C/D. Moving all gold answers to D drops gpt-3.5-turbo MMLU from 67.2 to 60.9.
  - Debiasing instructions and CoT do not remove it.
  - PriDe estimates the prior by permuting options on about 5% of samples.

**Order with matched exposure.** No study was found that tests whether the order of pressure or emotional framing affects reasoning accuracy while holding the final state and total exposure fixed.

### 2.7 Adaptive evaluation, bandits and prompt sensitivity

**Top-Two Thompson Sampling.** Russo, arXiv:1602.08448 (Operations Research 2020).
- The guarantees are asymptotic posterior-convergence rates. With β = 1/2 the exponent is within a factor of 2 of optimal.
- There is no guarantee for fixed small budgets, which is our regime.

**Efficient evaluation**
- **tinyBenchmarks** (arXiv:2402.14992): about 100 items give about 2% error. It degrades under distribution shift, and a pressure condition is one.
- **Active Testing** (arXiv:2103.05331, abs only).
- **Anchor Points** (arXiv:2309.08638, abs only).

**Best-arm identification over prompts**
- **TRIPLE** (Shi et al., arXiv:2402.09723):
  - Fixed-budget best-arm identification (Sequential Halving, Continuous Reject) over prompt pools, e.g. a budget of 150 for 30 prompts.
  - The split between selection and test data is unclear.
- **UCB-E / UCB-E-LRF** (Zhou et al., ICLR 2025, arXiv:2407.06172):
  - Finds the best method or prompt using 5–15% of the budget.
  - Uses offline replay on fully evaluated grids, e.g. GSM8K Prompts (205 × 784). This is methodologically the same setup as our replay protocol.

**FormatSpread.** Sclar et al., ICLR 2024, arXiv:2310.11324.
- Spurious formatting changes alone produce:
  - spreads up to 76 points (LLaMA-2-13B);
  - a median spread of 7.5 points over 10 formats.
- It already uses **Thompson sampling to find the best and the worst formats** under a budget: within 1 point of the true spread at 51,200 evaluations.

**Multi-prompt evaluation.** Mizrahi et al., TACL, arXiv:2401.00595.
- Model rankings change across paraphrases: Kendall's W about 0.27–0.54 on LMentry.
- Recommends multi-prompt metrics (MaxP, AvgP, CPS).

**Irrelevant context (GSM-IC).** Shi et al., arXiv:2302.00093 (abs only). Irrelevant context substantially reduces accuracy.

**Winner's curse**
- **Shin, Ramdas, Rinaldo** (arXiv:1905.11397, abs only): adaptive stopping and choosing bias the sample mean of the selected arm upward.
- **RLMOpt** (arXiv:2608.10471): prompt optimization on about 10 validation items improved validation on every seed while held-out accuracy fell.
- No LLM paper was found that applies formal post-selection inference to a selected framing.

---

## 3. What is already established

1. **Stress-theory pressure prompts at levels 1–10 have already been applied to LLM benchmarks (StressPrompt).** That includes the same four theories, system-prompt delivery and MMLU. The idea of "stress prompts from Lazarus/Karasek/Hobfoll/Siegrist and their effect on accuracy" is not new.
2. **Large reported gains from emotional prompting do not survive controlled testing.**
   - Early gains (EmotionPrompt, NegativePrompt) came from best-of-k selection and no controls.
   - Controlled re-tests find null or about 1-point effects: Vaugrante; Meincke; Sticks and Stones; EmotionRL's static results.
3. **Adding text has an effect of its own.** Distractor and neutral-text effects are documented (Coda-Forno, Sticks and Stones, GSM-IC), and format variance is large (FormatSpread median 7.5 points). Any pressure effect must therefore be measured against neutral perturbations of matched length.
4. **Some framing effects do survive controls:**
   - rudeness (Yin);
   - emotion rewritten into the problem itself, especially on small models (TEMPER: about 6 points on ARC-Challenge);
   - authority or social pressure that targets the answer (FlipFlop, PARROT, Sharma).

   The effect depends on whether the pressure is about the answer, not on general affect (Beyond the Sycophancy Score: tactic ΔR² = 0.009).
5. **Thompson sampling and best-arm identification over prompt variants exist** (FormatSpread, TRIPLE, UCB-E), including offline replay on exhaustive grids (UCB-E) and held-out exploit splits (Average Jane).
6. **Escalating pressure increases misbehavior in safety settings** (PropensityBench, FITD, Crescendo). The first escalation steps account for most of the effect.
7. **Repeated challenges compound accuracy loss** (Ask Again, SPINE). Order permutation has been tried only in a safety benchmark, without matched intensity (MedPRESS).
8. **Linear decodability of pressure condition from hidden states was already shown** (StressPrompt's PCA Stress Scanner). It is not evidence of an internal "stress" state.

## 4. What our exact proposal adds (strict assessment)

These elements are **not novel on their own**:
- stress-theory prompts or 1–10 levels (StressPrompt);
- psychological or emotional prompts (EmotionPrompt and others);
- using multiple models;
- Thompson sampling, top-two TS or bandits over prompts (FormatSpread, TRIPLE, Average Jane, OPTS);
- adaptive or RL search over pressure (red-teaming; EmotionRL);
- linear or PCA probes (StressPrompt);
- offline replay over an exhaustive grid (UCB-E);
- escalation (PropensityBench, FITD);
- a GRU controller as such.

These are **genuine, if incremental, deltas**:
- **(a) Exp A as a controlled re-test of StressPrompt-style pressure on reasoning:**
  - framework × level preambles;
  - each compared with a length-matched neutral, a scrambled-word (same vocabulary) and a quoted/third-person content control;
  - a positive control;
  - scoring by both letter log-probabilities and CoT;
  - question-paired statistics.

  No reasoning-accuracy study found combines scrambled-vocabulary and quoted-content controls. TEMPER has paraphrase controls but uses rewrites. FreakOut has neutral and length controls but measures ASR.
- **(b) Exp C, the matched-exposure order design:**
  - the final level and final question are fixed;
  - rising, falling and constant sequences are compared, plus 1→9→5 vs 9→1→5;
  - a neutral-order swap control.

  No prior test of path dependence on reasoning accuracy was found. MedPRESS is the nearest, and it does not match intensity or the final state and measures safety.
- **(c) Exp B's calibration protocol.** It asks *when* adaptive search over pressure configurations beats random, grid and escalation search, using:
  - an exhaustive ground-truth grid;
  - spike-in planted effects;
  - held-out questions and templates.

  The novelty is the evaluation protocol in a near-null effect regime, not the algorithm.

## 5. What remains unverified or open

- **StressPrompt:** the AAAI supplementary material (it may contain the 100 prompts) and the per-level prompt counts. Whether lm-eval scored MMLU by log-likelihood or by generation in their setup.
- **The LREC-2026 study** of 24 stress prompts against length-matched neutral prompts: snippet only, not found.
- **Abstract-only items:** Sticks and Stones (no full text); SPINE, SycEval, HPM, Active Testing, Anchor Points, GSM-IC, Lost in the Middle, Pezeshkpour & Hruschka. Details beyond their abstracts are unverified.
- **Venue claims marked [UNVERIFIED] in the source passes:** Perez et al. at EMNLP 2022; Average Jane at ICML 2026; FITD at EMNLP 2025.
- **Open empirical questions:**
  - whether any pressure effect exists for Qwen2.5-3B and SmolLM2-1.7B beyond neutral-text effects (our prior result suggests no);
  - whether pressure shifts the letter prior rather than reasoning;
  - whether history effects exist at all for short conversations.

## 6. Smallest defensible methodological contribution

A defensible contribution exists, but it is a careful-design contribution, not a new algorithm. Candidate statements, from strongest to weakest:

**C1 (strongest; Exp C).** *"We test whether the history of pressure framing affects reasoning accuracy independently of the current pressure. We hold the final pressure level, the final question and the total exposure fixed, and permute only the order (1→9→5 vs 9→1→5; rising, falling and constant), with neutral-order swap controls and scripted assistant turns."*
- **Closest prior work:**
  - MedPRESS (tactic order permuted; intensity not matched; final state not fixed; safety outcome);
  - Ask Again, Then Fail (fixed progressive order);
  - FITD (escalation order, for jailbreaks);
  - SPINE (scripted vs adaptive pressure).
- **Delta:** the first matched-exposure, fixed-endpoint order design with reasoning accuracy as the outcome. A clean null result here is still a contribution.

**C2 (Exp A).** *"A control-decomposed re-test of StressPrompt-style pressure preambles on small open models. It separates added length, vocabulary, semantic pressure directed at the model, and mere mention of pressure content (quoted). It scores with log-probabilities (option-debiased) and CoT, and reports question-paired effects with equivalence bounds."*
- **Closest prior work:**
  - StressPrompt (no controls or tests);
  - TEMPER (paraphrase controls; problem rewrites; no stress theory);
  - FreakOut-LLM (neutral and length controls; ASR outcome);
  - Sticks and Stones (distractor control; frontier models; abstract only).
- **Delta:** scrambled-vocabulary and quoted-content controls, plus equivalence testing, applied to stress-theory preambles on ARC and MMLU. Framed honestly, this is a rigorous replication with extensions.

**C3 (weakest; Exp B).** *"A replay-based calibration of fixed-budget best-arm identification (top-two TS and a structured Bayesian linear model) for finding the most harmful or beneficial pressure configuration. Spike-in planted effects map out the effect sizes at which adaptivity beats random, grid or escalation search, and held-out question and template re-estimation corrects the winner's curse."*
- **Closest prior work:** FormatSpread (TS search for best and worst formats), UCB-E (replay on full grids), TRIPLE (fixed-budget best-arm identification over prompts), Average Jane (held-out exploit split), PropensityBench (names adaptive pressure as future work).
- **Delta:** mostly an application. The defensible parts are the spike-in calibration in a near-null regime and the structured framework × level prior.
- **Do not claim** "the first adaptive stress-injection controller" as novel.

**C4 (not defensible as novelty).** Probes decoding the pressure condition (StressPrompt already did this), and a GRU controller (Exp D).
- A probe result becomes a modest contribution only with a wording control: the probe must transfer to scrambled or quoted controls, or fail to, and must generalize across held-out templates.

## 7. Implications for the experimental design

1. **Primary contrast.** Compare pressure against a *length-matched neutral* preamble, not against no preamble. The literature shows that neutral text has effects of its own (Coda-Forno, Sticks and Stones, GSM-IC). Report "no preamble" only as a secondary reference.
2. **Several templates per cell.** Use several templates per framework × level, and treat the template as a random effect, for example a mixed-effects logistic model with question and template random effects (Mizrahi; FormatSpread). Format variance (median 7.5 points) dwarfs the expected pressure effects, so a single template per cell is uninterpretable.
3. **Remove the StressPrompt instruction confound.** Do not let level co-vary with explicit instructions such as "be accurate", "answer cheerfully" or "be detailed". Hold the task instruction constant and vary only the pressure narrative. Add an "accuracy-instruction-only" control.
4. **Letter log-probabilities need option debiasing.**
   - Apply PriDe or cyclic option permutation within each condition.
   - Report whether pressure shifts the A/B/C/D prior (PriDe).
   - Report the format and extraction failure rate for CoT separately from accuracy. Meincke's shutdown-email prompt shows that models can answer the preamble instead of the question.
5. **Power and equivalence.** Expected effects are about 1 point or less (Vaugrante, Sticks and Stones, StressPrompt on non-Llama models).
   - Pre-register a smallest effect size of interest and use TOST equivalence tests.
   - Our own rough McNemar calculation: detecting a 2-point paired difference at α = .05 with 80% power and about a 10% discordance rate needs about 2,000 questions per contrast. Plan for full ARC-Challenge plus MMLU subsets, or state the minimum detectable effect explicitly.
   - Apply Holm or FDR correction across framework × level cells.
6. **Nominal levels need a manipulation check.** The StressPrompt human ratings are not available, so our 1–10 levels are nominal. Add a rating check, e.g. a small human rating or a held-out LLM rater, and report monotonicity. Otherwise call them "nominal intensity". Avoid Yerkes–Dodson or "feels stress" language.
7. **Exp B winner's curse.** The bandit's empirical mean for the arm it selects is biased upward (Shin et al.).
   - Always re-estimate the selected arm on held-out questions *and* held-out templates.
   - Report simple regret against the exhaustive grid.
   - Report the probability of correct identification as a function of the planted effect size (spike-in).
   - If the true grid is near-null, the expected and honest result is "adaptivity offers no advantage". Pre-state that outcome as informative.
8. **Exp B baselines and budgets.**
   - Compare all methods at equal *target-model query* budgets (TAP and PAIR count queries differently).
   - Include uniform allocation, Sequential Halving or Successive Rejects (TRIPLE), and the FormatSpread-style TS best/worst search as baselines.
   - Use several random seeds.
9. **Exp C controls.**
   - Use scripted assistant turns as the primary condition, to hold content fixed. Natural turns let the model's own earlier answers carry over, and SPINE found that scripted and adaptive pressure differ substantially.
   - Match the number of turns and total tokens across sequences.
   - Use different (counterbalanced) earlier questions so that prior correctness does not leak (FlipFlop: models flip more often when their first answer was wrong).
   - Include an all-neutral history of the same length.
   - Report run-to-run unreliability (Laban 2025's A90/U90-10) when using sampling.
10. **The positive control is essential.** Misleading-hint or authority pressure on the answer is known to work (FlipFlop, PARROT: Qwen2.5-1.5B 44.0 → 3.5). It shows the pipeline is sensitive, so that a null pressure effect can be interpreted.
11. **Probes.**
    - Test whether the 0.94-AUROC probe also separates scrambled-word and quoted controls from neutral, and whether it transfers across held-out templates.
    - If it separates scrambled from neutral as easily, it detects vocabulary, not framing.
    - Optionally run a steering or ablation test before making any claim about "internal state".
12. **Exp D.** Keep it conditional, as planned. Run it only if Exp C shows a history effect larger than the neutral-order control. Otherwise drop it.

## 8. Post-experiment assessment (added 2026-11-20, after the full run)

This section updates sections 4–6 with evidence; see `results/RESULTS.txt` for the numbers.

- **C1 (order test, Exp C) survives as a contribution, as a null result.** With matched exposure, a
  fixed endpoint and neutral-order controls, pressure order had no effect on either model (signed
  effect ≤ 0.13 pp, CIs within ±0.5 pp). Order *sensitivity* (about 1.7 pp from swapping two turns)
  was the same size as for swapping neutral texts, so it is generic rather than pressure-specific.
- **C2 (control-decomposed re-test, Exp A) is strengthened.** In original option order, SmolLM2
  showed a highly significant, monotonic "stress" effect (37/80 Holm-significant arms). It vanished
  completely under cyclic option-permutation debiasing; it was pressure-induced amplification of
  letter-D position bias. This is direct evidence that single-order, forced-choice stress evaluations
  (the lm-eval setting used by StressPrompt) can produce artefactual stress effects. Our prompts and
  models differ from StressPrompt's, so this does not show that their specific results are artefacts.
- **C3 (adaptive search) is weak, as predicted.** Top-two Thompson sampling never beat random
  allocation. A structured framework × level prior helped only for smoothly varying planted effects.
  Label-free uncertain-question selection helped one model and hurt the other. None of this is a
  novel algorithm.
- **C4 (probe / history-aware GRU) is not a contribution.** Probes decode pressure *content*: they
  also separate quoted (not self-directed) and, in early layers, scrambled text, while accuracy is
  unaffected. The history-aware controller was not built because order carried no practically
  useful predictive information (Exp D gate).

**Bottom line:** the defensible contribution is methodological, namely confound-controlled evaluation
of prompt-framing effects. It is not an "Adaptive Stress Injection" algorithm.

## 9. Reference list

The arXiv IDs below were checked against the arXiv export API on 2026-11-20.

- Shen, G. et al. StressPrompt. AAAI 2025. https://arxiv.org/abs/2409.17167 ; https://beijing.ai-safety-and-governance.institute/publication/StressPrompt.pdf ; https://ojs.aaai.org/index.php/AAAI/article/view/32053 [could not open]
- Li, C. et al. Large Language Models Understand and Can be Enhanced by Emotional Stimuli. https://arxiv.org/abs/2307.11760
- Wang, X. et al. NegativePrompt. IJCAI 2024. https://arxiv.org/abs/2405.02814
- Li, C. et al. The Good, The Bad, and Why: Unveiling Emotions in Generative AI. ICML 2024. https://arxiv.org/abs/2312.11111
- Vaugrante, L., Niepert, M., Hagendorff, T. A Looming Replication Crisis in Evaluating Behavior in Language Models? https://arxiv.org/abs/2409.20303
- Meincke, L., Mollick, E. et al. Prompting Science Report 3. https://arxiv.org/abs/2508.00614
- Joshi, V. et al. Sticks and Stones: Positive vs. Negative Emotional Prompt Framings. ICML 2026 Hypothesis Testing Workshop. https://icml.cc/virtual/2026/79999 (abstract only)
- Dokme, A., Reichman, B., Heck, L. TEMPER. COLM 2026. https://arxiv.org/abs/2604.07801
- Zhao et al. Do Emotions in Prompts Matter? (EmotionRL). https://arxiv.org/abs/2604.02236
- Patel et al. The Role of Emotional Stimuli and Intensity in Shaping LLM Behavior. https://arxiv.org/abs/2604.07369 (abs only)
- Yin, Z. et al. Should We Respect LLMs? https://arxiv.org/abs/2402.14531
- Coda-Forno, J. et al. Inducing anxiety in large language models can induce bias. https://arxiv.org/abs/2304.11111
- Chun & Elkins. The Paradox of Robustness. https://arxiv.org/abs/2601.21439 (abs only)
- Kuznetsov et al. FreakOut-LLM. https://arxiv.org/abs/2604.04992
- Zeng, Y. et al. How Johnny Can Persuade LLMs to Jailbreak Them (PAP). ACL 2024. https://arxiv.org/abs/2401.06373
- Russinovich, M., Salem, A., Eldan, R. Crescendo. https://arxiv.org/abs/2404.01833
- Weng et al. Foot-In-The-Door multi-turn jailbreak. https://arxiv.org/abs/2502.19820
- Liu & Lin. Breaking Minds, Breaking Systems (HPM). https://arxiv.org/abs/2512.18244 (abs only)
- Perez, E. et al. Red Teaming Language Models with Language Models. https://arxiv.org/abs/2202.03286
- Samvelyan, M. et al. Rainbow Teaming. https://arxiv.org/abs/2402.16822
- Hong, Z.-W. et al. Curiosity-driven Red-teaming for LLMs. https://arxiv.org/abs/2402.19464
- Chao, P. et al. Jailbreaking Black Box LLMs in Twenty Queries (PAIR). https://arxiv.org/abs/2310.08419
- Mehrotra, A. et al. Tree of Attacks (TAP). https://arxiv.org/abs/2312.02119
- Shukla et al. Jailbreaking for the Average Jane (bandits). https://arxiv.org/abs/2606.26936
- Zymet et al. Adaptive Instruction Composition for Automated LLM Red-Teaming. https://arxiv.org/abs/2604.21159
- Ashizawa et al. OPTS (TS over prompt-design strategies). https://arxiv.org/abs/2503.01163 (abs only)
- Petrova & Burden. Pressure Reveals Character. https://arxiv.org/abs/2602.20813
- Sehwag, U. et al. PropensityBench. https://arxiv.org/abs/2511.20703
- Scheurer, J., Balesni, M., Hobbhahn, M. LLMs can Strategically Deceive their Users when Put Under Pressure. https://arxiv.org/abs/2311.07590
- Lynch, A. et al. Agentic Misalignment. https://arxiv.org/abs/2510.05179
- Laban, P. et al. Are You Sure? … The FlipFlop Experiment. https://arxiv.org/abs/2311.08596
- Laban, P. et al. LLMs Get Lost In Multi-Turn Conversation. https://arxiv.org/abs/2505.06120
- Sharma, M. et al. Towards Understanding Sycophancy in Language Models. https://arxiv.org/abs/2310.13548
- Xie, Q. et al. Ask Again, Then Fail. ACL 2024. https://arxiv.org/abs/2310.02174
- Wang, B., Yue, X., Sun, H. Can ChatGPT Defend its Belief in Truth? https://arxiv.org/abs/2305.13160
- Fanous et al. SycEval. https://arxiv.org/abs/2502.08177 (abs only)
- Çelebi et al. PARROT. https://arxiv.org/abs/2511.17220
- Yang et al. Beyond the Sycophancy Score. https://arxiv.org/abs/2610.08840
- Joy & Farhan. MedPRESS. https://arxiv.org/abs/2608.02520
- Tang et al. SPINE. https://arxiv.org/abs/2609.09090 (abs only)
- Liu, N. F. et al. Lost in the Middle. https://arxiv.org/abs/2307.03172 (abs only)
- Pezeshkpour, P., Hruschka, E. LLMs Sensitivity to the Order of Options in MCQ. https://arxiv.org/abs/2308.11483 (abs only)
- Zheng, C. et al. Large Language Models Are Not Robust Multiple Choice Selectors (PriDe). ICLR 2024. https://arxiv.org/abs/2309.03882
- Russo, D. Simple Bayesian Algorithms for Best-Arm Identification. https://arxiv.org/abs/1602.08448
- Maia Polo, F. et al. tinyBenchmarks. ICML 2024. https://arxiv.org/abs/2402.14992
- Kossen, J. et al. Active Testing. ICML 2021. https://arxiv.org/abs/2103.05331 (abs only)
- Vivek, R. et al. Anchor Points. https://arxiv.org/abs/2309.08638 (abs only)
- Shi, C. et al. Efficient Prompt Optimization Through the Lens of Best Arm Identification (TRIPLE). https://arxiv.org/abs/2402.09723
- Zhou, J. P. et al. On Speeding Up Language Model Evaluation. ICLR 2025. https://arxiv.org/abs/2407.06172
- Sclar, M. et al. Quantifying LMs' Sensitivity to Spurious Features in Prompt Design (FormatSpread). ICLR 2024. https://arxiv.org/abs/2310.11324
- Mizrahi, M. et al. State of What Art? A Call for Multi-Prompt LLM Evaluation. https://arxiv.org/abs/2401.00595
- Shi, F. et al. LLMs Can Be Easily Distracted by Irrelevant Context. https://arxiv.org/abs/2302.00093 (abs only)
- Shin, J., Ramdas, A., Rinaldo, A. Are sample means in multi-armed bandits positively or negatively biased? NeurIPS 2019. https://arxiv.org/abs/1905.11397 (abs only)
- Satheesha et al. RLMOpt. https://arxiv.org/abs/2608.10471
