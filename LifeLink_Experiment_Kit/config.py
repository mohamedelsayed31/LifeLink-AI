"""Experiment settings. Edit only this file if the plan changes."""
# Conditions (input techniques) compared in the experiment.
# Add "dynamic" (skeleton $1 gestures) ONLY if Mohamed's item 3 is merged and working.
CONDITIONS = ["hand", "card"]          # e.g. ["hand", "card", "dynamic"]

CONDITION_LABELS = {
    "hand": "Hand gestures (MediaPipe)",
    "card": "Red control card (YOLO + ByteTrack)",
    "dynamic": "Dynamic skeleton gestures ($1)",
}

# Requests the participant must send in every condition (same tasks for all).
TASKS = ["Water", "Pain", "Call nurse"]
REPETITIONS = 2                        # each task done twice per condition

# Post-condition ratings (1 = strongly disagree ... 5 = strongly agree)
RATINGS = [
    ("ease", "This input method was easy to use."),
    ("comfort", "This input method was physically comfortable."),
    ("confidence", "I felt confident my request was sent correctly."),
]
