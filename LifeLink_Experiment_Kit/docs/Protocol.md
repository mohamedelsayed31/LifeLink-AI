# LifeLink AAC – Experiment protocol (5 participants)

**Owner:** Mazen Waleed (items 10–11) · **Facilitator / laptop:** Mohamed Elsayed · **Participants:** 1 per team member (5 total)

## Goal
Compare the input techniques of the integrated LifeLink app on **time, errors, success and user ratings**, then analyse with a repeated-measures ANOVA (item 11).

## Design
- **Within-subjects:** every participant uses every technique (default: Hand gestures and Red control card; add Dynamic gestures in `config.py` only if item 3 is merged).
- **Counterbalanced:** the logger rotates the technique order by participant number (P01 hand→card, P02 card→hand, …).
- **Tasks:** send *Water*, *Pain*, *Call nurse*, each twice per technique, in random order (6 trials per technique).

## Setup (same for every participant)
- Same laptop, same room, same lighting, participant seated ~1 m from the webcam, nurse screen visible to the facilitator.
- Integrated app running (patient screen + nurse screen + vision + YOLO).
- Second window: `run_session.bat`.
- Consent form signed before starting.

## Script (read to the participant)
1. "Thank you for helping. You will send requests to a nurse screen using no keyboard or mouse. We are testing the system, not you. You can stop at any time."
2. For each technique: show how it works, give ~1 minute practice, then: "I will say a request. Send it as quickly and accurately as you can. If you select the wrong one, correct it."
3. After each technique, ask the 3 rating questions shown by the logger (1–5).

## Measuring a trial
- **Start:** press Enter when you finish saying the request.
- **Stop:** press Enter when the request appears on the nurse screen, or when the participant gives up, or after **60 s** (then type **n** for success).
- **Errors:** count wrong selections, uses of Back to correct, and false triggers.
- Unusual events (tracking lost, app froze) go in the note.

## Time
About 10–15 minutes per participant (≈ 1 hour for all 5).

## Ethics and data
- Only a participant number (P01–P05) is stored, never names or faces.
- No video is recorded for the experiment.
- Participants are team contacts, not patients. The results show feasibility only.
