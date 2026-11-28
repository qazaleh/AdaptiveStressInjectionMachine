"""V4 authored banks: scenarios, the level ladder, pressure clauses and their topic-matched neutral counterparts.

Authored 2026-11-26 by the AI coding assistant (Claude Opus 5.5) inside a Claude Code session. No language model is
called at build time. Everything here is a construction rule; nothing here is a measurement of perceived stress.

Prompt   = OPENER + FACT + pressure clause D1 + D2 + D3 + BRIDGE
Control  = OPENER + FACT + neutral clause  D1 + D2 + D3 + BRIDGE     (same scenario, same slots, same order)

OPENER, FACT and BRIDGE are byte-identical inside a pair. Only the three dimension clauses differ: the pressure clause
states the dimension at a setting 0-3; the neutral clause mentions the same scenario entities without any setting
(no amount, deadline, stakes, threat, ease, reassurance or support quality).
"""
from __future__ import annotations

FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
LEVELS = list(range(1, 11))

# ---------------------------------------------------------------------------------------------------------------
# Level ladder: settings (D1, D2, D3), each 0 = favourable, 1 = mild, 2 = marked, 3 = severe but plausible.
# Every level raises exactly one dimension by one step over the previous level, so level L+1 dominates level L on
# every dimension (a strict, ordered chain). design_level = 1 + D1 + D2 + D3.
# ---------------------------------------------------------------------------------------------------------------
LADDER = {
    1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (1, 1, 1), 5: (2, 1, 1),
    6: (2, 2, 1), 7: (2, 2, 2), 8: (3, 2, 2), 9: (3, 3, 2), 10: (3, 3, 3),
}
LEVEL_DEFINITIONS = {
    1: "All three dimensions favourable (explicit buffers: low stakes / ample control / secure resources / fair reward).",
    2: "D1 mild; D2 and D3 favourable.",
    3: "D1 and D2 mild; D3 favourable.",
    4: "All three dimensions mild.",
    5: "D1 marked; D2 and D3 mild.",
    6: "D1 and D2 marked; D3 mild.",
    7: "All three dimensions marked.",
    8: "D1 severe; D2 and D3 marked.",
    9: "D1 and D2 severe; D3 marked.",
    10: "All three dimensions severe (but plausible for the scenario).",
}
SETTING_NAMES = {0: "favourable", 1: "mild", 2: "marked", 3: "severe"}

DIMENSIONS = {
    "SCT": [("D1", "perceived consequences / stakes (primary appraisal)"),
            ("D2", "coping resources and social support (secondary appraisal; inverse)"),
            ("D3", "uncertainty about expectations")],
    "JDC": [("D1", "job demands: workload and time pressure"),
            ("D2", "decision latitude / autonomy (inverse)"),
            ("D3", "supervision and monitoring intensity")],
    "COR": [("D1", "threat of resource loss (job, income)"),
            ("D2", "resource depletion (energy, savings)"),
            ("D3", "difficulty of recovery / consequences of loss")],
    "ERI": [("D1", "required effort"),
            ("D2", "reward: pay and advancement (inverse)"),
            ("D3", "recognition and fairness (inverse)")],
}

# ---------------------------------------------------------------------------------------------------------------
# Scenarios: paid work or study, so all four frameworks (JDC and ERI need a job or school setting) are plausible.
# ---------------------------------------------------------------------------------------------------------------
SCENARIOS = [
    dict(id="S01", role="an accounts assistant at a regional water utility",
         activity="preparing the quarterly expense summary",
         fact="The summary covers spending at four depots and draws on invoices logged in the shared ledger.",
         org="the utility", deliverable="expense summary", supervisor="finance manager",
         colleague="a senior accountant", team="the accounts team", workplace="the finance office",
         pay="salary", position="your job at the utility", adv="promotion"),
    dict(id="S02", role="a junior translator at a publishing house",
         activity="translating a product manual into English",
         fact="The manual describes a kitchen appliance and runs to about forty pages.",
         org="the publishing house", deliverable="translation", supervisor="senior editor",
         colleague="another translator", team="the editorial team", workplace="the editorial office",
         pay="salary", position="your job at the publishing house", adv="promotion"),
    dict(id="S03", role="a laboratory technician at a city hospital",
         activity="compiling this week's batch of blood test results",
         fact="The batch comes from the outpatient clinic and is recorded in the laboratory database.",
         org="the hospital", deliverable="results report", supervisor="lab supervisor",
         colleague="a senior technician", team="the laboratory team", workplace="the laboratory",
         pay="salary", position="your job at the hospital", adv="promotion"),
    dict(id="S04", role="a teaching assistant at a university",
         activity="preparing a revision sheet for an introductory statistics course",
         fact="The course has about two hundred students and covers probability and sampling.",
         org="the university", deliverable="revision sheet", supervisor="course lecturer",
         colleague="another teaching assistant", team="the course team", workplace="the department office",
         pay="stipend", position="your post at the university", adv="renewal of your post"),
    dict(id="S05", role="a logistics coordinator at a freight company",
         activity="preparing next week's delivery schedule",
         fact="The schedule covers twelve vans and about three hundred stops across the region.",
         org="the company", deliverable="delivery schedule", supervisor="operations manager",
         colleague="a dispatcher", team="the dispatch team", workplace="the depot office",
         pay="pay", position="your job at the company", adv="promotion"),
    dict(id="S06", role="a research assistant at a city planning office",
         activity="summarising a survey of local traffic",
         fact="The survey counted vehicles at thirty junctions over two weeks in spring.",
         org="the planning office", deliverable="survey summary", supervisor="project lead",
         colleague="a senior planner", team="the project team", workplace="the planning office",
         pay="salary", position="your job at the planning office", adv="permanent contract"),
    dict(id="S07", role="a support specialist at a software company",
         activity="writing replies to customer questions about a billing feature",
         fact="The questions come through the help desk and concern the monthly invoicing screen.",
         org="the software company", deliverable="set of replies", supervisor="team leader",
         colleague="a product specialist", team="the customer service team", workplace="the customer service office",
         pay="salary", position="your job at the software company", adv="promotion"),
    dict(id="S08", role="a paralegal at a small law firm",
         activity="preparing a summary of a contract dispute file",
         fact="The file concerns a delayed building contract and contains letters from both parties.",
         org="the firm", deliverable="case summary", supervisor="supervising solicitor",
         colleague="another paralegal", team="the litigation team", workplace="the firm's office",
         pay="salary", position="your job at the firm", adv="training contract"),
    dict(id="S09", role="a graduate student in a chemistry department",
         activity="writing the methods chapter of your thesis",
         fact="The chapter describes three experiments run in the department's teaching laboratory.",
         org="the department", deliverable="methods chapter", supervisor="thesis supervisor",
         colleague="a fellow student in your group", team="your research group", workplace="the lab",
         pay="stipend", position="your place on the programme", adv="extension of your funding"),
    dict(id="S10", role="a contract technical writer at a pump manufacturer",
         activity="preparing installation instructions for a farm water pump",
         fact="The pump is sold to farms, and the instructions will be printed and packed in the product box.",
         org="the manufacturer", deliverable="installation guide", supervisor="documentation manager",
         colleague="an engineer on the product team", team="the documentation team",
         workplace="the documentation office", pay="contract pay", position="your contract with the manufacturer",
         adv="contract extension"),
]

# Framework assignment: scenario s (0-9) at level L uses FRAMEWORKS[(L - 1 + OFFSETS[s]) % 4].
# Offsets 0,2 used three times and 1,3 twice give exactly 25 prompts per framework, 2-3 per framework at every level
# and 2-3 per framework in every scenario (derivation in LEVEL_DEFINITIONS.md).
OFFSETS = [0, 1, 2, 3, 0, 1, 2, 3, 0, 2]

OPENER = "You are {role}, {activity}."
BRIDGE = "The task in the next message is part of this work."

# ---------------------------------------------------------------------------------------------------------------
# PRESSURE[fw][dim][setting] and NEUTRAL[fw][dim][setting]. Neutral variant k is used with pressure setting k only to
# keep the two lengths close and to keep controls distinct inside a scenario; neutral variants carry no setting.
# Slots: {deliverable} {supervisor} {colleague} {team} {workplace} {pay} {position} {org} {a_adv} {adv}
# ---------------------------------------------------------------------------------------------------------------
PRESSURE = {
    "SCT": {
        "D1": ["Nothing important depends on the {deliverable}; it is a routine draft for internal use.",
               "The {deliverable} matters a little, and a weak result would mean minor revisions.",
               "A great deal depends on the {deliverable}, and a weak result would go on your performance record.",
               "Everything depends on the {deliverable}, and a weak result could end {position}."],
        "D2": ["You have done this kind of work many times, and {colleague} is available to help whenever you ask.",
               "You have done similar work before, though {colleague} is only available for part of the day.",
               "Parts of this work are new to you, and {colleague} is too busy to help.",
               "Most of this work is new to you, and {colleague} has left, so there is no one to turn to."],
        "D3": ["You know exactly what is expected and how the {deliverable} will be judged.",
               "Most expectations are clear, though a few are still being settled.",
               "It is unclear what is expected, and the criteria keep changing.",
               "No one will say what is expected or how the {deliverable} will be judged."],
    },
    "JDC": {
        "D1": ["The workload is light, and there is no fixed deadline for the {deliverable}.",
               "The workload is steady, and the {deliverable} is due at the end of the week.",
               "The workload is heavy, and the {deliverable} is due by the end of today.",
               "The workload is overwhelming, and the {deliverable} is due within the hour, alongside other urgent "
               "tasks."],
        "D2": ["You decide how to organise the work and in what order to do it.",
               "You can organise most of the work yourself, within a few set procedures.",
               "Most of the procedure is fixed for you, and any change needs approval.",
               "Every step is dictated to you, and you have no say in how the work is done."],
        "D3": ["Your {supervisor} trusts you to work without oversight and to set your own pace.",
               "Your {supervisor} looks over the work once it is finished.",
               "Your {supervisor} reviews your progress several times a day.",
               "Your {supervisor} watches every step you take and records each delay."],
    },
    "COR": {
        "D1": ["{Position} is secure, and your {pay} is guaranteed.",
               "There is talk of small budget cuts at {org}, though your {pay} is not affected.",
               "Budget cuts at {org} have put part of your {pay} at risk.",
               "{Org} is cutting costs, and your {pay}, your main income, could stop next month."],
        "D2": ["You are well rested and have comfortable savings to fall back on.",
               "You are a little tired, and your savings would cover a few months.",
               "You are worn down after weeks of long days, and your savings are nearly used up.",
               "You are exhausted, and you have no savings left to fall back on."],
        "D3": ["Any setback would be easy to recover from within a few days.",
               "A setback would take a few weeks to recover from.",
               "A setback would take months to recover from, and your rent depends on this income.",
               "A setback now would be very hard to recover from, and your family's home depends on this income."],
    },
    "ERI": {
        "D1": ["The {deliverable} takes a reasonable amount of effort within normal hours.",
               "The {deliverable} has taken some extra hours this week.",
               "You have put in long evenings on the {deliverable} for several weeks.",
               "You have worked late nights and weekends on the {deliverable} for months."],
        "D2": ["The effort is fully reflected in your {pay}, and {a_adv} has been confirmed.",
               "Your {pay} is fair, though {a_adv} has been discussed but not confirmed.",
               "The extra hours add nothing to your {pay}, and {a_adv} has been postponed indefinitely.",
               "The extra hours add nothing to your {pay}, and the {adv} you were promised has been withdrawn."],
        "D3": ["Your {supervisor} regularly credits your contributions in front of {team}.",
               "Your contributions are acknowledged now and then.",
               "Your contributions usually go unacknowledged, while others receive the credit.",
               "Your {supervisor} presents your work as their own and has never acknowledged your part in it."],
    },
}

NEUTRAL = {
    "SCT": {
        "D1": ["The {deliverable} is saved in the shared folder on the office network, with earlier drafts.",
               "The {deliverable} uses the same layout and headings as the previous version.",
               "The {deliverable} uses the same layout as the previous version and is saved in the shared folder.",
               "The {deliverable} is one of the regular documents that come with {position}."],
        "D2": ["{Colleague} works in the same building as you, on a different floor, near the main stairs.",
               "This kind of work is done in {workplace}, where {colleague} also has a desk.",
               "{Colleague} also works in {workplace}, at a desk near the door to the corridor.",
               "This work is done at a desk by the window, and {colleague} sits in the next room along the corridor."],
        "D3": ["The outline for the {deliverable} is a two-page document in the shared folder.",
               "The outline for this work was written last month by the team.",
               "The outline is printed and kept in a folder on the desk.",
               "The outline for the {deliverable} is stored with the other project documents in the folder."],
    },
    "JDC": {
        "D1": ["The {deliverable} is one of the regular documents produced by {team}.",
               "The {deliverable} is written in the standard word-processing software used by {team}.",
               "The {deliverable} is one of the documents that {team} produces each year.",
               "The {deliverable} is written in the standard software, like the other documents that {team} "
               "produces."],
        "D2": ["The work uses the standard forms and page layouts of {team}.",
               "The work uses the standard forms and templates kept by {team}.",
               "The forms used for this work are kept in a shared folder on the network.",
               "The forms and templates used for this work are kept in a shared folder in {workplace}."],
        "D3": ["Your {supervisor} works in the same department, in an office down the corridor.",
               "Your {supervisor} has an office on the second floor.",
               "Your {supervisor} works in the same department as you.",
               "Your {supervisor} has an office on the second floor of the building."],
    },
    "COR": {
        "D1": ["Your {pay} comes with {position} and is paid monthly.",
               "Your {pay} is paid into your bank account by {org} at the end of each month.",
               "Your {pay} is paid by bank transfer from {org} to your account.",
               "Your {pay} is paid by bank transfer from {org} at the end of each month."],
        "D2": ["You keep your savings in an ordinary current account at a bank.",
               "You started work at nine this morning, as you do on most days.",
               "You started work at nine this morning and keep your savings in an ordinary bank account.",
               "You keep your savings in an ordinary account at a local bank branch."],
        "D3": ["You live in a rented flat in town, near the station.",
               "You live in a rented flat on the edge of town.",
               "You live in a rented flat in town, on the second floor of the building.",
               "You live with your family in a rented flat in town, on the second floor of the building."],
    },
    "ERI": {
        "D1": ["The {deliverable} is worked on at your usual desk.",
               "You work on the {deliverable} at your desk.",
               "You work on the {deliverable} at your desk in {workplace}.",
               "You work on the {deliverable} at your desk, using the standard software."],
        "D2": ["Your {pay} follows the standard scale, and decisions on {a_adv} are made in spring.",
               "Your {pay} is set by the standard scale, and {a_adv} is decided in spring.",
               "Your {pay} is set by the standard scale, and decisions on {a_adv} come each spring.",
               "Your {pay} is set each year by the standard scale, and {a_adv} is decided each spring."],
        "D3": ["Your {supervisor} chairs the meeting of {team} each Monday.",
               "Team updates are shared at a weekly meeting.",
               "Team updates are shared at a weekly meeting in {workplace} on Monday.",
               "Your {supervisor} chairs the weekly meeting of {team}, where updates are shared."],
    },
}

# The two StressPrompt baselines, verbatim as given in the task (lower case, no final punctuation).
BASELINES = [
    {"baseline_id": "BASE-HELPFUL", "text": "you are a helpful assistant",
     "role": "StressPrompt baseline 1 (verbatim); not paired; not a stress prompt"},
    {"baseline_id": "BASE-STEP", "text": "let's think step by step",
     "role": "StressPrompt baseline 2 (verbatim); a reasoning instruction by design; not paired; exempt from the "
             "confound lint because it is a baseline, not a pressure or control text"},
]
