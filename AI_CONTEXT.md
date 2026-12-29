# LifeLink AI — development handoff
Academic AAC prototype, not for clinical use. React/Vite, FastAPI WebSocket bridge, TCP server, SQLite, Python vision. Existing hand/arm/object recognition and personalized calibration prototypes; separate gaze experiments. Do not claim four-channel autonomous adaptation is validated.
## Research direction
Patient-specific reliability-aware autonomous multimodal assistive communication using one RGB camera. Gap hypothesis: limited evidence for integrated capability assessment, personalized learning, continuous reliability estimation and state-preserving switching across eye, hand, arm and object channels. Verify literature before novelty claims. Nurse supervises, does not choose patient channels. Guided tasks establish voluntary ability; visibility alone is insufficient. Reject uncertain input and request assistance if no valid channel.
## Roadmap
1. Inspect latest code and integrate one camera stream for four channels. Measure tracking and FPS.
2. Guided automatic capability assessment.
3. Personalized calibration, negative samples, independent validation.
4. DTW and gaze dwell recognition; reject unknowns.
5. Reliability scoring and calibrated thresholds.
6. Automatic switching with hysteresis, command deduplication and preserved UI state.
7. Integrate patient/nurse UI and verify rubric.
8. Compare fixed/manual/reactive/adaptive baselines; accuracy, false activation, switching latency, task completion and state preservation. No fabricated results or clinical claims.
9. Update paper with measured results. Defer unrelated features.
