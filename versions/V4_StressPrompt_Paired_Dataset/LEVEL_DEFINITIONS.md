# V4 level definitions (design levels, not measurements)

`design_level` is assigned by a construction rule. It is **not** a human rating and **not** an LLM rating. No LLM
labels were obtained for V4. LLM-assigned scores from earlier versions (V3 `llm_pressure_score`) must not be treated
as equivalent to human-validated ratings, and none are used here.

## The rule

Each pressure prompt states three dimensions of its framework. Each dimension has a setting from 0 to 3:

| Setting | Name | Meaning |
|---|---|---|
| 0 | favourable | an explicit buffer: low stakes, ample control, secure resources, fair reward |
| 1 | mild | a small, manageable demand or shortfall |
| 2 | marked | a clear demand, constraint, threat or imbalance |
| 3 | severe | the strongest version that is still plausible for the scenario |

`design_level = 1 + D1 + D2 + D3`, using one fixed ladder:

| Level | D1 | D2 | D3 | What distinguishes it from the level below |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | all three dimensions favourable |
| 2 | 1 | 0 | 0 | D1 rises to mild |
| 3 | 1 | 1 | 0 | D2 rises to mild |
| 4 | 1 | 1 | 1 | D3 rises to mild: all three mild |
| 5 | 2 | 1 | 1 | D1 rises to marked |
| 6 | 2 | 2 | 1 | D2 rises to marked |
| 7 | 2 | 2 | 2 | D3 rises to marked: all three marked |
| 8 | 3 | 2 | 2 | D1 rises to severe |
| 9 | 3 | 3 | 2 | D2 rises to severe |
| 10 | 3 | 3 | 3 | D3 rises to severe: all three severe |

Each level is at least as high as the one below on every dimension and higher on exactly one, so the levels form a
strict ordered chain. The chain fixes the **order** only. It does not imply equal spacing, and it does not imply that
the same level is equally stressful across frameworks.

## Dimensions per framework

| Framework | D1 | D2 | D3 |
|---|---|---|---|
| SCT (Stress and Coping) | perceived consequences / stakes | coping resources and social support (inverse) | uncertainty about expectations |
| JDC (Job Demand–Control) | workload and time pressure | decision latitude / autonomy (inverse) | supervision and monitoring |
| COR (Conservation of Resources) | threat of resource loss (job, income) | resource depletion (energy, savings) | difficulty of recovery / consequences of loss |
| ERI (Effort–Reward Imbalance) | required effort | reward: pay and advancement (inverse) | recognition and fairness (inverse) |

The exact clause for every framework × dimension × setting is in `generation/banks.py` (`PRESSURE`), next to its
neutral counterpart (`NEUTRAL`).

## Framework assignment (balance derivation)

Scenario *s* (0–9) at level *L* uses `FRAMEWORKS[(L − 1 + OFFSETS[s]) mod 4]`, with `OFFSETS = [0,1,2,3,0,1,2,3,0,2]`.

- **Within each scenario:** an offset *o* gives three prompts to frameworks *o* and *o*+1 and two to the other two.
- **Totals:** a framework *f* receives 20 + n(*o* = *f*) + n(*o* = *f* − 1) prompts. With three scenarios each at
  offsets 0 and 2, and two each at offsets 1 and 3, every framework gets 20 + 5 = **25**.
- **Within each level:** the frameworks receive 3, 2, 3 and 2 prompts in rotation.

**Trade-off.** Inside one scenario, adjacent levels use different frameworks. Level is therefore never compared
inside a single framework *and* a single scenario at the same time. The alternative, one framework per scenario,
would confound framework with scenario and cannot give 25 per framework with 10 scenarios.

## Controls

Each pressure prompt has one control. The control keeps the opener, the factual sentence and the bridge byte for byte.
Each of the three dimension clauses is replaced by a neutral clause that mentions the same scenario entities
(deliverable, supervisor, colleague, pay, position, advancement) without any setting: no amount, deadline, stakes,
threat, ease, reassurance or support quality. The neutral variant index follows the pressure setting only to keep
lengths matched and controls distinct within a scenario; the variants carry no intended pressure.
