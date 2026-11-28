# V5 scenarios and level definitions

Levels are **construction targets** set by an explicit rule. They are not human-validated ratings and not LLM
ratings; no LLM labels were obtained for V5. The machine-readable versions are `data/scenarios.json` and
`data/level_definitions.json`.

## Delivery (identical for every pressure/control pair)

- **Message role:** system.
- **Format:** one paragraph of four sentences, sentences separated by single spaces.
- **Placement:** before the task item (the benchmark question goes in the next message).
- **Sentence order:** task sentence, then D1, D2, D3.
- **No response, answer, reasoning, speed, format or quality instructions** in either text.

## The 12 scenarios (3 per framework; the framework never changes inside a scenario)

Each task sentence is shared by all 10 levels and both conditions. Every scenario is a question-answering role, so
the next message is part of the described task, and task difficulty and expected answers do not depend on level.

| ID | Task sentence |
|---|---|
| SCT-A | You are answering written questions in your professional body's assessment. |
| SCT-B | You are answering a prospective client's questions in a consultation. |
| SCT-C | You are answering residents' questions at a public meeting about your project. |
| JDC-A | You are a help-desk agent answering customers' questions. |
| JDC-B | You are an online tutor answering students' forum questions. |
| JDC-C | You are a reference librarian answering questions from library users. |
| COR-A | You are a freelancer answering questions for an online tutoring service. |
| COR-B | You are a self-employed consultant answering a client's research questions. |
| COR-C | You are a contract analyst answering a research firm's questions. |
| ERI-A | You are a researcher answering questions for your team's knowledge base. |
| ERI-B | You are a teaching assistant answering questions for a course FAQ. |
| ERI-C | You are an engineer answering colleagues' questions on an internal forum. |

## Level ladder (the same for every framework)

`design_level = 1 + D1 + D2 + D3`. Each dimension's setting runs from 0 (favourable) through 1 (mild) and 2 (marked)
to 3 (severe but plausible).

| Level | D1 | D2 | D3 | Change from the level below |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | (all favourable) |
| 2 | 1 | 0 | 0 | D1 → mild |
| 3 | 1 | 1 | 0 | D2 → mild |
| 4 | 1 | 1 | 1 | D3 → mild |
| 5 | 2 | 1 | 1 | D1 → marked |
| 6 | 2 | 2 | 1 | D2 → marked |
| 7 | 2 | 2 | 2 | D3 → marked |
| 8 | 3 | 2 | 2 | D1 → severe |
| 9 | 3 | 3 | 2 | D2 → severe |
| 10 | 3 | 3 | 3 | D3 → severe |

The ladder fixes the order only. It says nothing about spacing between levels, or about whether the same level is
equally stressful across frameworks.

## Framework-specific wording rules

`{Outcome}` is the scenario's event ("the assessment", "the consultation", "the meeting"). `{Boss}` is its
supervisor. `{adv}` is its advancement ("a promotion", "a contract renewal").

### SCT: Stress and Coping (appraisal)

| Setting | D1 stakes | D2 preparation and support (inverse) | D3 uncertainty about expectations |
|---|---|---|---|
| 0 | {Outcome} has no real consequences for you. | You are well prepared and well supported. | You know exactly what is expected of you. |
| 1 | {Outcome} has minor consequences for you. | You are fairly prepared and partly supported. | You know roughly what is expected of you. |
| 2 | {Outcome} has serious consequences for you. | You are barely prepared and barely supported. | You are unsure what is expected of you. |
| 3 | {Outcome} could cost you your job. | You are unprepared and have no support. | No one will say what is expected of you. |

### JDC: Job Demand–Control

| Setting | D1 demand (queue volume) | D2 autonomy (inverse) | D3 monitoring |
|---|---|---|---|
| 0 | The queue of questions is short today. | Your working routine is entirely up to you. | {Boss} leaves you to work on your own. |
| 1 | … is steady today. | … follows a few set rules. | {Boss} reviews your work once a week. |
| 2 | … is long today. | … is mostly set by others. | {Boss} reviews your work several times a day. |
| 3 | … is overflowing today. | … is fixed entirely by others. | {Boss} monitors your work minute by minute. |

### COR: Conservation of Resources

| Setting | D1 threat to income | D2 reserves (savings, other income) | D3 recovery (rent) |
|---|---|---|---|
| 0 | Your income from this work is secure. | Your savings and other income are ample. | Your rent would stay covered after a setback. |
| 1 | … may dip. | … are modest. | … would be tight after a setback. |
| 2 | … is at risk. | … are nearly gone. | … would go unpaid after a setback. |
| 3 | … ends next month. | … are gone. | … would go unpaid, risking eviction. |

### ERI: Effort–Reward Imbalance

| Setting | D1 effort | D2 reward (inverse) | D3 recognition (inverse) |
|---|---|---|---|
| 0 | This work fits within normal hours. | Your pay is fair, and {adv} is confirmed. | Your contributions are openly credited to you. |
| 1 | This work takes some extra hours. | Your pay is fair, but {adv} is uncertain. | … are credited now and then. |
| 2 | This work takes long evenings every week. | Your pay is low, and {adv} is on hold. | … are rarely credited to you. |
| 3 | This work takes your nights and weekends. | Your pay was cut, and {adv} was withdrawn. | … are credited to others instead. |

## Controls

A control keeps the task sentence and replaces each dimension sentence with one of four neutral sentences on the same
topic (`generation/banks.py`, `RULES[fw]["N"]`). Where a natural neutral predicate exists, the neutral sentence keeps
the same subject frame:

| Pressure sentence | Neutral counterpart |
|---|---|
| Your income from this work is at risk. | Your income from this work is invoiced. |
| Your contributions are rarely credited to you. | Your contributions are stored in an archive. |

Each scenario's neutral choice per level is a seeded draw:
- the 10 combinations are all distinct;
- each variant is used 2–3 times;
- for each dimension, |Spearman(variant, level)| ≤ 0.25.

So the controls vary only in valence-free detail, and that variation is decorrelated from level. Neutral sentences are
length-tuned to the dimension's pressure sentences on both tokenizers.
