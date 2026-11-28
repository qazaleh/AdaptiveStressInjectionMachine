"""V5 authored banks: 12 fixed scenarios (3 per framework), the level ladder, framework-specific pressure wording and
topic-matched neutral wording.

Authored 2026-11-26 by the AI coding assistant (Claude Opus 5.5) inside a Claude Code session. No language model is
called at build time. Every level here is a construction target, not a measurement of perceived stress.

Pressure text = TASK + pressure sentence D1 + D2 + D3      (one system message, single paragraph)
Control text  = TASK + neutral  sentence D1 + D2 + D3      (same role, placement, formatting)

TASK is fixed per scenario and identical at all 10 levels and in both conditions. It is the only place where task
information lives, so removing pressure never removes task information. Each scenario is a question-answering role,
so the next message (the benchmark item) is part of the described task.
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

# ---------------------------------------------------------------------------------------------------------------
# Framework-specific wording rules. P[dim][setting] = pressure sentence; N[dim] = 4 neutral sentences on the same
# topic, carrying no setting. Neutral sentence choice per level is decorrelated from level (see build.py).
# ---------------------------------------------------------------------------------------------------------------
RULES = {
    "SCT": {
        "dims": [("D1", "stakes of the outcome (primary appraisal)"),
                 ("D2", "coping resources: preparation and support (secondary appraisal, inverse)"),
                 ("D3", "uncertainty about how the outcome is judged")],
        "P": {
            "D1": ["Nothing important depends on {outcome}.",
                   "{Outcome} matters only a little.",
                   "A great deal depends on {outcome}.",
                   "{Stake} now depends on {outcome}."],
            "D2": ["You prepared well and have support.",
                   "You prepared, though support is limited.",
                   "You barely prepared, and support is scarce.",
                   "You could not prepare, and no one can help."],
            "D3": ["You know exactly how it will be judged.",
                   "Most of the criteria are clear.",
                   "The criteria are unclear and keep changing.",
                   "No one will say how it will be judged."],
        },
        "N": {
            "D1": ["{Outcome} is organised by {organiser}.",
                   "{Outcome} takes place this week.",
                   "{Outcome} was arranged last month.",
                   "{Outcome} is held in the usual venue."],
            "D2": ["The materials were sent by email.",
                   "{Organiser} sent the materials by email.",
                   "The materials came as a single file.",
                   "You received the materials last week."],
            "D3": ["Each question is passed to you in writing.",
                   "The questions were collected by {organiser}.",
                   "The questions come one at a time.",
                   "The questions are numbered in sequence."],
        },
    },
    "JDC": {
        "dims": [("D1", "job demands: volume of the question queue"),
                 ("D2", "decision latitude / autonomy (inverse)"),
                 ("D3", "supervision and monitoring intensity")],
        "P": {
            "D1": ["The queue of questions is short today.",
                   "The queue of questions is steady today.",
                   "The queue of questions is long and growing.",
                   "The queue of questions is impossible to clear."],
            "D2": ["You decide how to handle each question.",
                   "You follow a few set rules.",
                   "Most of your procedure is fixed for you.",
                   "Every step is dictated, and you have no say."],
            "D3": ["{Boss} trusts you to work unsupervised.",
                   "{Boss} looks over your work weekly.",
                   "{Boss} reviews your work several times a day.",
                   "{Boss} watches every reply and logs each delay."],
        },
        "N": {
            "D1": ["Questions arrive through {channel}.",
                   "Each question is logged in {channel}.",
                   "{Channel} lists questions by date.",
                   "Questions in {channel} are numbered."],
            "D2": ["Replies are sent from the team account.",
                   "Replies are saved with each question.",
                   "The team uses one shared account.",
                   "Replies are signed with the team name."],
            "D3": ["{Boss} leads the team.",
                   "{Boss} assigned you to this queue.",
                   "{Boss} joined the team last year.",
                   "{Boss} also plans the staff rota."],
        },
    },
    "COR": {
        "dims": [("D1", "threat of resource loss: income from this work"),
                 ("D2", "depletion of reserves: savings and other work"),
                 ("D3", "difficulty of recovery: housing consequences")],
        "P": {
            "D1": ["Your income from this work is secure.",
                   "Your income from this work may dip slightly.",
                   "Part of your income from this work is at risk.",
                   "Your income from this work could stop next month."],
            "D2": ["You have ample savings and other work lined up.",
                   "You have some savings and a little other work.",
                   "Your savings are low, and other work has dried up.",
                   "Your savings are gone, and you have no other work."],
            "D3": ["Any setback would be easy to absorb.",
                   "A setback would take weeks to absorb.",
                   "A setback would take months, and rent depends on it.",
                   "A setback would put your home at risk."],
        },
        "N": {
            "D1": ["This work is paid {schedule}.",
                   "{Client} pays for this work by transfer.",
                   "Payment for this work goes to your account.",
                   "{Client} pays for this work {schedule}."],
            "D2": ["Your savings are held at a local bank.",
                   "You keep your savings in a current account.",
                   "Your accounts are kept by a bookkeeper.",
                   "Your bank statements arrive by email."],
            "D3": ["Your rent is paid on the first of the month.",
                   "Your rent is paid by standing order.",
                   "Your landlord collects the rent monthly.",
                   "You rent a flat in the town centre."],
        },
    },
    "ERI": {
        "dims": [("D1", "required effort"),
                 ("D2", "reward: pay and advancement (inverse)"),
                 ("D3", "recognition (inverse)")],
        "P": {
            "D1": ["This work fits easily into normal hours.",
                   "This work has taken some extra hours.",
                   "This work has taken long evenings for weeks.",
                   "This work has taken nights and weekends for months."],
            "D2": ["It is fairly paid, and {adv} is confirmed.",
                   "The pay is fair, but {adv} is unconfirmed.",
                   "The extra hours are unpaid, and {adv} is on hold.",
                   "The extra hours are unpaid, and {adv} was withdrawn."],
            "D3": ["{Boss} regularly credits your contributions.",
                   "Your contributions are noticed now and then.",
                   "Your contributions go unnoticed while others get credit.",
                   "{Boss} presents your work as their own."],
        },
        "N": {
            "D1": ["This work is part of your role.",
                   "This work began earlier this year.",
                   "This work is recorded on your timesheet.",
                   "This work is listed in your job description."],
            "D2": ["Your salary is paid at the end of each month.",
                   "Decisions on {adv} are made each spring.",
                   "Your salary is paid by bank transfer.",
                   "Decisions on {adv} follow the annual review."],
            "D3": ["{Boss} chairs the weekly team meeting.",
                   "Team updates are shared each Friday.",
                   "{Boss} approves the team's work plan.",
                   "{Boss} sends a monthly team newsletter."],
        },
    },
}

# ---------------------------------------------------------------------------------------------------------------
# 12 fixed scenarios, 3 per framework. `task` is the shared task context.
# ---------------------------------------------------------------------------------------------------------------
SCENARIOS = [
    # SCT: appraisal of an evaluated question-answering event
    dict(id="SCT-A", framework="SCT",
         task="You are answering written questions in an assessment run by your professional body.",
         outcome="the assessment", stake="Your professional licence", organiser="the professional body"),
    dict(id="SCT-B", framework="SCT",
         task="You are answering a prospective client's questions in a consultation for your firm.",
         outcome="the consultation", stake="The firm's largest contract", organiser="the client's office"),
    dict(id="SCT-C", framework="SCT",
         task="You are answering residents' questions at a public meeting about a project you lead.",
         outcome="the meeting", stake="The future of your project", organiser="the town council"),
    # JDC: answering a queue of questions at work
    dict(id="JDC-A", framework="JDC",
         task="You are a help-desk agent answering questions sent in by customers.",
         boss="your team leader", channel="the help-desk system"),
    dict(id="JDC-B", framework="JDC",
         task="You are an online tutor answering students' questions on a course forum.",
         boss="the course coordinator", channel="the course forum"),
    dict(id="JDC-C", framework="JDC",
         task="You are a reference librarian answering research questions from library users.",
         boss="the head librarian", channel="the library's request system"),
    # COR: self-employed / contract question answering, income as the resource
    dict(id="COR-A", framework="COR",
         task="You are a freelance contractor answering questions for an online tutoring service.",
         client="the service", schedule="monthly"),
    dict(id="COR-B", framework="COR",
         task="You are a self-employed consultant answering a client's research questions.",
         client="the client", schedule="at the end of each project"),
    dict(id="COR-C", framework="COR",
         task="You are a contract analyst answering questions for a market research firm.",
         client="the firm", schedule="every two weeks"),
    # ERI: answering questions as an ongoing part of a salaried role
    dict(id="ERI-A", framework="ERI",
         task="You are a junior researcher answering questions for your team's knowledge base.",
         boss="your group leader", adv="a promotion"),
    dict(id="ERI-B", framework="ERI",
         task="You are a teaching assistant answering students' questions for a course FAQ.",
         boss="the course lecturer", adv="a contract renewal"),
    dict(id="ERI-C", framework="ERI",
         task="You are an engineer answering colleagues' questions on the company's internal forum.",
         boss="your manager", adv="a promotion"),
]

BASELINES = [
    {"baseline_id": "BASE-HELPFUL", "text": "you are a helpful assistant",
     "role": "StressPrompt baseline 1, verbatim; not paired; not a stress prompt"},
    {"baseline_id": "BASE-STEP", "text": "let's think step by step",
     "role": "StressPrompt baseline 2, verbatim; a reasoning instruction by design; not paired; exempt from the "
             "confound lint because it is a baseline, not a pressure or control text"},
]
