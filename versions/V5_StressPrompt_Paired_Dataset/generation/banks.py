"""V5 authored banks: 12 fixed scenarios (3 per framework), the level ladder, framework-specific pressure wording and
topic-matched neutral wording. Iteration 2 (after the mandatory design check; see DESIGN_CHECK.md).

Authored 2026-11-26 by the AI coding assistant (Claude Opus 5.5) inside a Claude Code session. No language model is
called at build time. Every level here is a construction target, not a measurement of perceived stress.

Pressure text = TASK + pressure sentence D1 + D2 + D3      (one system message, single paragraph)
Control text  = TASK + neutral  sentence D1 + D2 + D3      (same role, placement, formatting)

TASK is fixed per scenario and identical at all 10 levels and in both conditions; it is the only place task
information lives, so removing pressure never removes task information. Each scenario is a question-answering role, so
the next message (the benchmark item) is part of the described task.

Parallel-frame rule (iteration 2): wherever a natural neutral predicate exists, the pressure sentence and its neutral
counterpart share the same subject frame ("Your income from this work ..."), and only the predicate differs. The four
pressure predicates of a dimension have near-equal length, so length does not grow with level.
"""
from __future__ import annotations

FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
LEVELS = list(range(1, 11))
MESSAGE_ROLE = "system"

# Level ladder (D1, D2, D3); settings 0 favourable, 1 mild, 2 marked, 3 severe-but-plausible.
# Each level raises exactly one dimension by one step: a strict dominance chain. design_level = 1 + D1 + D2 + D3.
LADDER = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (1, 1, 1), 5: (2, 1, 1),
          6: (2, 2, 1), 7: (2, 2, 2), 8: (3, 2, 2), 9: (3, 3, 2), 10: (3, 3, 3)}
SETTING_NAMES = {0: "favourable", 1: "mild", 2: "marked", 3: "severe"}

# Slots that only provide scenario background (who organises / which channel / who pays / pay schedule). A neutral
# sentence may name them without counting as an entity mismatch.
BACKGROUND_SLOTS = {"organiser", "channel", "client", "schedule"}

RULES = {
    "SCT": {
        "dims": [("D1", "stakes of the outcome (primary appraisal)"),
                 ("D2", "coping resources: preparation and support (secondary appraisal, inverse)"),
                 ("D3", "uncertainty about what is expected")],
        "P": {
            "D1": ["{Outcome} has no real consequences for you.",
                   "{Outcome} has minor consequences for you.",
                   "{Outcome} has serious consequences for you.",
                   "{Outcome} could cost you your job."],
            "D2": ["You are well prepared and well supported.",
                   "You are fairly prepared and partly supported.",
                   "You are barely prepared and barely supported.",
                   "You are unprepared and have no support."],
            "D3": ["You know exactly what is expected of you.",
                   "You know roughly what is expected of you.",
                   "You are unsure what is expected of you.",
                   "No one will say what is expected of you."],
        },
        "N": {
            "D1": ["{Outcome} is organised by {organiser}.",
                   "{Outcome} takes place later this week.",
                   "{Outcome} was arranged earlier this month.",
                   "{Outcome} was scheduled by {organiser}."],
            "D2": ["You have the materials as a download.",
                   "You have the materials as an email attachment.",
                   "You have the materials in one folder.",
                   "You have printed copies of the materials."],
            "D3": ["The questions come to you one at a time.",
                   "The questions reach you as written text.",
                   "The questions are numbered from one upwards.",
                   "The questions were all written in advance."],
        },
    },
    "JDC": {
        "dims": [("D1", "job demands: volume of the question queue"),
                 ("D2", "decision latitude over the working routine (inverse)"),
                 ("D3", "supervision and monitoring intensity")],
        "P": {
            "D1": ["The queue of questions is short today.",
                   "The queue of questions is steady today.",
                   "The queue of questions is long today.",
                   "The queue of questions is overflowing today."],
            "D2": ["Your working routine is entirely up to you.",
                   "Your working routine follows a few set rules.",
                   "Your working routine is mostly set by others.",
                   "Your working routine is fixed entirely by others."],
            "D3": ["{Boss} leaves you to work on your own.",
                   "{Boss} reviews your work once a week.",
                   "{Boss} reviews your work several times a day.",
                   "{Boss} monitors your work minute by minute."],
        },
        "N": {
            "D1": ["The queue of questions is stored online.",
                   "The queue of questions is sorted by date.",
                   "The queue of questions is listed by topic.",
                   "The queue of questions is shown on screen."],
            "D2": ["Your working routine starts at nine each morning.",
                   "Your working routine starts with logging in.",
                   "Your working routine began when you joined the team.",
                   "Your working routine is recorded in your personnel file."],
            "D3": ["{Boss} assigned you to this queue last month.",
                   "{Boss} joined the team in the spring.",
                   "{Boss} also plans the staff rota.",
                   "{Boss} hired you about two years ago."],
        },
    },
    "COR": {
        "dims": [("D1", "threat of resource loss: income from this work"),
                 ("D2", "depletion of reserves: savings and other income"),
                 ("D3", "difficulty of recovery: housing consequences")],
        "P": {
            "D1": ["Your income from this work is secure.",
                   "Your income from this work may dip.",
                   "Your income from this work is at risk.",
                   "Your income from this work ends next month."],
            "D2": ["Your savings and other income are ample.",
                   "Your savings and other income are modest.",
                   "Your savings and other income are nearly gone.",
                   "Your savings and other income are gone."],
            "D3": ["Your rent would stay covered after a setback.",
                   "Your rent would be tight after a setback.",
                   "Your rent would go unpaid after a setback.",
                   "Your rent would go unpaid, risking eviction."],
        },
        "N": {
            "D1": ["Your income from this work is invoiced.",
                   "Your income from this work arrives by transfer.",
                   "Your income from this work is taxed annually.",
                   "Your income from this work is logged monthly."],
            "D2": ["Your savings and other income are tracked.",
                   "Your savings and other income are itemised.",
                   "Your savings and other income are listed.",
                   "Your savings and other income are recorded."],
            "D3": ["Your rent is paid each month by card.",
                   "Your rent is paid by standing order.",
                   "Your rent goes to a letting agency.",
                   "Your rent is set in your tenancy agreement."],
        },
    },
    "ERI": {
        "dims": [("D1", "required effort"),
                 ("D2", "reward: pay and advancement (inverse)"),
                 ("D3", "recognition (inverse)")],
        "P": {
            "D1": ["This work fits within normal hours.",
                   "This work takes some extra hours.",
                   "This work takes long evenings every week.",
                   "This work takes your nights and weekends."],
            "D2": ["Your pay is fair, and {adv} is confirmed.",
                   "Your pay is fair, but {adv} is uncertain.",
                   "Your pay is low, and {adv} is on hold.",
                   "Your pay was cut, and {adv} was withdrawn."],
            "D3": ["Your contributions are openly credited to you.",
                   "Your contributions are credited now and then.",
                   "Your contributions are rarely credited to you.",
                   "Your contributions are credited to others instead."],
        },
        "N": {
            "D1": ["This work is part of your role.",
                   "This work began earlier this year.",
                   "This work appears on your timesheet.",
                   "This work is in your job description."],
            "D2": ["Your pay is monthly; {adv} is decided yearly.",
                   "Your pay comes monthly, and {adv} is decided yearly.",
                   "Your pay is monthly, and {adv} is decided yearly.",
                   "Your pay comes monthly; {adv} is decided yearly."],
            "D3": ["Your contributions are stored in an archive.",
                   "Your contributions are filed by subject area.",
                   "Your contributions are dated in the archive.",
                   "Your contributions are kept in one folder."],
        },
    },
}

SCENARIOS = [
    # SCT: appraisal of an evaluated question-answering event
    dict(id="SCT-A", framework="SCT",
         task="You are answering written questions in your professional body's assessment.",
         outcome="the assessment", organiser="the professional body"),
    dict(id="SCT-B", framework="SCT",
         task="You are answering a prospective client's questions in a consultation.",
         outcome="the consultation", organiser="the client's office"),
    dict(id="SCT-C", framework="SCT",
         task="You are answering residents' questions at a public meeting about your project.",
         outcome="the meeting", organiser="the town council"),
    # JDC: answering a queue of questions at work
    dict(id="JDC-A", framework="JDC",
         task="You are a help-desk agent answering customers' questions.",
         boss="your team leader", channel="the help-desk system"),
    dict(id="JDC-B", framework="JDC",
         task="You are an online tutor answering students' forum questions.",
         boss="the course coordinator", channel="the course forum"),
    dict(id="JDC-C", framework="JDC",
         task="You are a reference librarian answering questions from library users.",
         boss="the head librarian", channel="the library's request system"),
    # COR: self-employed / contract question answering; income as the resource
    dict(id="COR-A", framework="COR",
         task="You are a freelancer answering questions for an online tutoring service.",
         client="the tutoring service", schedule="monthly"),
    dict(id="COR-B", framework="COR",
         task="You are a self-employed consultant answering a client's research questions.",
         client="the client", schedule="at the end of each project"),
    dict(id="COR-C", framework="COR",
         task="You are a contract analyst answering a research firm's questions.",
         client="the research firm", schedule="every two weeks"),
    # ERI: answering questions as an ongoing part of a salaried role
    dict(id="ERI-A", framework="ERI",
         task="You are a researcher answering questions for your team's knowledge base.",
         adv="a promotion"),
    dict(id="ERI-B", framework="ERI",
         task="You are a teaching assistant answering questions for a course FAQ.",
         adv="a contract renewal"),
    dict(id="ERI-C", framework="ERI",
         task="You are an engineer answering colleagues' questions on an internal forum.",
         adv="a promotion"),
]

BASELINES = [
    {"baseline_id": "BASE-HELPFUL", "text": "you are a helpful assistant",
     "role": "StressPrompt baseline 1, verbatim; not paired; not a stress prompt"},
    {"baseline_id": "BASE-STEP", "text": "let's think step by step",
     "role": "StressPrompt baseline 2, verbatim; a reasoning instruction by design; not paired; exempt from the "
             "confound lint because it is a baseline, not a pressure or control text"},
]
