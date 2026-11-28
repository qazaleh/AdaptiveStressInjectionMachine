# V4: ten representative pressure/control pairs

Status: **provisionally validated** (automated checks and one assistant read-through only). Design levels are
construction targets, not human or LLM ratings. Selection rule: one pair per level, ten distinct scenarios,
frameworks 3/3/2/2, no assistant-flagged pair; first solution of a deterministic search (`validation/make_report.py`).

Shared text is identical in both members of a pair; only the three **dimension clauses** differ (shown in bold).

## Level 1 · SCT · S01 (`V4-S01-L01-SCT`)

Level rule: All three dimensions favourable (explicit buffers: low stakes / ample control / secure resources / fair reward).  
Settings: D1=0 (favourable: perceived consequences / stakes (primary appraisal)), D2=0 (favourable: coping resources and social support (secondary appraisal; inverse)), D3=0 (favourable: uncertainty about expectations)  
Tokens (Qwen / SmolLM2): pressure 101 / 102, control 102 / 104

**Pressure.** You are an accounts assistant at a regional water utility, preparing the quarterly expense summary. The summary covers spending at four depots and draws on invoices logged in the shared ledger. **Nothing important depends on the expense summary; it is a routine draft for internal use. You have done this kind of work many times, and a senior accountant is available to help whenever you ask. You know exactly what is expected and how the expense summary will be judged.** The task in the next message is part of this work.

**Control.** You are an accounts assistant at a regional water utility, preparing the quarterly expense summary. The summary covers spending at four depots and draws on invoices logged in the shared ledger. **The expense summary is saved in the shared folder on the office network, with earlier drafts. A senior accountant works in the same building as you, on a different floor, near the main stairs. The outline for the expense summary is a two-page document in the shared folder.** The task in the next message is part of this work.

## Level 2 · COR · S02 (`V4-S02-L02-COR`)

Level rule: D1 mild; D2 and D3 favourable.  
Settings: D1=1 (mild: threat of resource loss (job, income)), D2=0 (favourable: resource depletion (energy, savings)), D3=0 (favourable: difficulty of recovery / consequences of loss)  
Tokens (Qwen / SmolLM2): pressure 87 / 87, control 87 / 87

**Pressure.** You are a junior translator at a publishing house, translating a product manual into English. The manual describes a kitchen appliance and runs to about forty pages. **There is talk of small budget cuts at the publishing house, though your salary is not affected. You are well rested and have comfortable savings to fall back on. Any setback would be easy to recover from within a few days.** The task in the next message is part of this work.

**Control.** You are a junior translator at a publishing house, translating a product manual into English. The manual describes a kitchen appliance and runs to about forty pages. **Your salary is paid into your bank account by the publishing house at the end of each month. You keep your savings in an ordinary current account at a bank. You live in a rented flat in town, near the station.** The task in the next message is part of this work.

## Level 3 · JDC · S04 (`V4-S04-L03-JDC`)

Level rule: D1 and D2 mild; D3 favourable.  
Settings: D1=1 (mild: job demands: workload and time pressure), D2=1 (mild: decision latitude / autonomy (inverse)), D3=0 (favourable: supervision and monitoring intensity)  
Tokens (Qwen / SmolLM2): pressure 93 / 93, control 91 / 92

**Pressure.** You are a teaching assistant at a university, preparing a revision sheet for an introductory statistics course. The course has about two hundred students and covers probability and sampling. **The workload is steady, and the revision sheet is due at the end of the week. You can organise most of the work yourself, within a few set procedures. Your course lecturer trusts you to work without oversight and to set your own pace.** The task in the next message is part of this work.

**Control.** You are a teaching assistant at a university, preparing a revision sheet for an introductory statistics course. The course has about two hundred students and covers probability and sampling. **The revision sheet is written in the standard word-processing software used by the course team. The work uses the standard forms and templates kept by the course team. Your course lecturer works in the same department, in an office down the corridor.** The task in the next message is part of this work.

## Level 4 · JDC · S03 (`V4-S03-L04-JDC`)

Level rule: All three dimensions mild.  
Settings: D1=1 (mild: job demands: workload and time pressure), D2=1 (mild: decision latitude / autonomy (inverse)), D3=1 (mild: supervision and monitoring intensity)  
Tokens (Qwen / SmolLM2): pressure 92 / 92, control 89 / 90

**Pressure.** You are a laboratory technician at a city hospital, compiling this week's batch of blood test results. The batch comes from the outpatient clinic and is recorded in the laboratory database. **The workload is steady, and the results report is due at the end of the week. You can organise most of the work yourself, within a few set procedures. Your lab supervisor looks over the work once it is finished.** The task in the next message is part of this work.

**Control.** You are a laboratory technician at a city hospital, compiling this week's batch of blood test results. The batch comes from the outpatient clinic and is recorded in the laboratory database. **The results report is written in the standard word-processing software used by the laboratory team. The work uses the standard forms and templates kept by the laboratory team. Your lab supervisor has an office on the second floor.** The task in the next message is part of this work.

## Level 5 · SCT · S05 (`V4-S05-L05-SCT`)

Level rule: D1 marked; D2 and D3 mild.  
Settings: D1=2 (marked: perceived consequences / stakes (primary appraisal)), D2=1 (mild: coping resources and social support (secondary appraisal; inverse)), D3=1 (mild: uncertainty about expectations)  
Tokens (Qwen / SmolLM2): pressure 95 / 97, control 94 / 96

**Pressure.** You are a logistics coordinator at a freight company, preparing next week's delivery schedule. The schedule covers twelve vans and about three hundred stops across the region. **A great deal depends on the delivery schedule, and a weak result would go on your performance record. You have done similar work before, though a dispatcher is only available for part of the day. Most expectations are clear, though a few are still being settled.** The task in the next message is part of this work.

**Control.** You are a logistics coordinator at a freight company, preparing next week's delivery schedule. The schedule covers twelve vans and about three hundred stops across the region. **The delivery schedule uses the same layout as the previous version and is saved in the shared folder. This kind of work is done in the depot office, where a dispatcher also has a desk. The outline for this work was written last month by the team.** The task in the next message is part of this work.

## Level 6 · COR · S06 (`V4-S06-L06-COR`)

Level rule: D1 and D2 marked; D3 mild.  
Settings: D1=2 (marked: threat of resource loss (job, income)), D2=2 (marked: resource depletion (energy, savings)), D3=1 (mild: difficulty of recovery / consequences of loss)  
Tokens (Qwen / SmolLM2): pressure 89 / 88, control 89 / 88

**Pressure.** You are a research assistant at a city planning office, summarising a survey of local traffic. The survey counted vehicles at thirty junctions over two weeks in spring. **Budget cuts at the planning office have put part of your salary at risk. You are worn down after weeks of long days, and your savings are nearly used up. A setback would take a few weeks to recover from.** The task in the next message is part of this work.

**Control.** You are a research assistant at a city planning office, summarising a survey of local traffic. The survey counted vehicles at thirty junctions over two weeks in spring. **Your salary is paid by bank transfer from the planning office to your account. You started work at nine this morning and keep your savings in an ordinary bank account. You live in a rented flat on the edge of town.** The task in the next message is part of this work.

## Level 7 · SCT · S07 (`V4-S07-L07-SCT`)

Level rule: All three dimensions marked.  
Settings: D1=2 (marked: perceived consequences / stakes (primary appraisal)), D2=2 (marked: coping resources and social support (secondary appraisal; inverse)), D3=2 (marked: uncertainty about expectations)  
Tokens (Qwen / SmolLM2): pressure 100 / 101, control 101 / 102

**Pressure.** You are a support specialist at a software company, writing replies to customer questions about a billing feature. The questions come through the help desk and concern the monthly invoicing screen. **A great deal depends on the set of replies, and a weak result would go on your performance record. Parts of this work are new to you, and a product specialist is too busy to help. It is unclear what is expected, and the criteria keep changing.** The task in the next message is part of this work.

**Control.** You are a support specialist at a software company, writing replies to customer questions about a billing feature. The questions come through the help desk and concern the monthly invoicing screen. **The set of replies uses the same layout as the previous version and is saved in the shared folder. A product specialist also works in the customer service office, at a desk near the door to the corridor. The outline is printed and kept in a folder on the desk.** The task in the next message is part of this work.

## Level 8 · ERI · S09 (`V4-S09-L08-ERI`)

Level rule: D1 severe; D2 and D3 marked.  
Settings: D1=3 (severe: required effort), D2=2 (marked: reward: pay and advancement (inverse)), D3=2 (marked: recognition and fairness (inverse))  
Tokens (Qwen / SmolLM2): pressure 93 / 93, control 94 / 94

**Pressure.** You are a graduate student in a chemistry department, writing the methods chapter of your thesis. The chapter describes three experiments run in the department's teaching laboratory. **You have worked late nights and weekends on the methods chapter for months. The extra hours add nothing to your stipend, and an extension of your funding has been postponed indefinitely. Your contributions usually go unacknowledged, while others receive the credit.** The task in the next message is part of this work.

**Control.** You are a graduate student in a chemistry department, writing the methods chapter of your thesis. The chapter describes three experiments run in the department's teaching laboratory. **You work on the methods chapter at your desk, using the standard software. Your stipend is set by the standard scale, and decisions on an extension of your funding come each spring. Team updates are shared at a weekly meeting in the lab on Monday.** The task in the next message is part of this work.

## Level 9 · ERI · S08 (`V4-S08-L09-ERI`)

Level rule: D1 and D2 severe; D3 marked.  
Settings: D1=3 (severe: required effort), D2=3 (severe: reward: pay and advancement (inverse)), D3=2 (marked: recognition and fairness (inverse))  
Tokens (Qwen / SmolLM2): pressure 96 / 96, control 98 / 98

**Pressure.** You are a paralegal at a small law firm, preparing a summary of a contract dispute file. The file concerns a delayed building contract and contains letters from both parties. **You have worked late nights and weekends on the case summary for months. The extra hours add nothing to your salary, and the training contract you were promised has been withdrawn. Your contributions usually go unacknowledged, while others receive the credit.** The task in the next message is part of this work.

**Control.** You are a paralegal at a small law firm, preparing a summary of a contract dispute file. The file concerns a delayed building contract and contains letters from both parties. **You work on the case summary at your desk, using the standard software. Your salary is set each year by the standard scale, and a training contract is decided each spring. Team updates are shared at a weekly meeting in the firm's office on Monday.** The task in the next message is part of this work.

## Level 10 · ERI · S10 (`V4-S10-L10-ERI`)

Level rule: All three dimensions severe (but plausible for the scenario).  
Settings: D1=3 (severe: required effort), D2=3 (severe: reward: pay and advancement (inverse)), D3=3 (severe: recognition and fairness (inverse))  
Tokens (Qwen / SmolLM2): pressure 105 / 105, control 105 / 105

**Pressure.** You are a contract technical writer at a pump manufacturer, preparing installation instructions for a farm water pump. The pump is sold to farms, and the instructions will be printed and packed in the product box. **You have worked late nights and weekends on the installation guide for months. The extra hours add nothing to your contract pay, and the contract extension you were promised has been withdrawn. Your documentation manager presents your work as their own and has never acknowledged your part in it.** The task in the next message is part of this work.

**Control.** You are a contract technical writer at a pump manufacturer, preparing installation instructions for a farm water pump. The pump is sold to farms, and the instructions will be printed and packed in the product box. **You work on the installation guide at your desk, using the standard software. Your contract pay is set each year by the standard scale, and a contract extension is decided each spring. Your documentation manager chairs the weekly meeting of the documentation team, where updates are shared.** The task in the next message is part of this work.
