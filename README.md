# LifeLink AI

**Adaptive, camera-based assistive communication for patients and caregivers.**

![LifeLink AI — portfolio showcase, conceptual illustration](assets/lifelink/cover.png)

LifeLink is a university research prototype for **Augmentative and Alternative Communication (AAC)**. It brings hand, arm, object and eye-gaze interaction, individualized movement profiles, facial analysis and a responsive nurse station into one local communication system.

**MSA University · CS484 Human–Computer Interaction · Academic research prototype**

[Multimodal interaction](#multimodal-interaction) · [Interface showcase](#interface-showcase) · [Architecture](#system-architecture) · [Run locally](#getting-started) · [Evaluation](#research-and-evaluation)

## The problem

A single, fixed input method can make communication inaccessible when a patient's available movement is limited or varies over time. LifeLink provides alternative ways to navigate care requests and reduces the movement required to reach a desired option. The research direction is to learn individual capabilities and select reliable modalities automatically, rather than relying exclusively on a fixed control method.

## Multimodal interaction

### Single-camera vision pipeline

The patient-mode camera runtime uses **MediaPipe Holistic with refined facial landmarks** and **YOLO + ByteTrack** to process the same RGB camera frames. The gesture engine produces navigation commands while the face analyzer provides eye and expression features to the patient interface.

| Input | Implemented interaction |
| --- | --- |
| Hand and finger | Static signs and directional trajectories for navigation and confirmation |
| Arm | Palm, wrist and elbow trajectories, including individual movement templates |
| Handheld object | YOLO object detection, persistent ByteTrack identity and motion recognition |
| Eye gaze | Calibrated gaze cursor and dwell-based card selection |
| Air cursor | Point-and-hold interaction and continuous two-finger scrolling for welcome and caregiver screens |
| Manual input | Mouse and keyboard fallback |

Directional gesture recognition combines personalized templates, displacement/direction checks, the **$1 recognizer and Dynamic Time Warping (DTW)**. The runtime can resolve competing observations from configured movement channels and reject uncertain matches.

### Eye tracking — integrated into the patient portal

Eye tracking is a real module of the latest application, not only a separate laboratory script.

- **Nine-point screen calibration:** the patient follows on-screen targets. The browser collects valid eye and facial feature vectors, uses robust medians and fits a ridge-regularized mapping to screen coordinates.
- **Gaze estimation:** pupil offsets, eyelid openness and head-direction features are derived from the existing MediaPipe stream.
- **Cursor stabilization:** exponential smoothing reduces sudden jumps; closed eyes and absent faces are excluded from usable gaze samples.
- **Dwell selection:** approximately 900 ms on a card changes the highlighted selection, with tolerance for short tracking fluctuations. Gesture input takes priority for three seconds after an intentional movement.
- **Adaptive interface:** the two most-viewed care categories can be highlighted based on accumulated gaze time.
- **Live heatmap:** an optional translucent gaze-density overlay helps illustrate attention distribution.
- **Research export:** the user can download timestamped CSV data containing expression label, heuristic confidence, gaze coordinates and blink events. An offline Python tool renders heatmaps over interface screenshots.

**Important:** the currently implemented gaze interaction selects/highlights cards. A separate confirmation gesture or manual action is required to enter a selection or submit a request. Gaze alone does not send a request.

Start it from **Patient portal → Eye tracking → Start eye tracking**, follow the nine targets, and then look at a card before confirming. The same menu offers **Show / hide heatmap**, **Save results** and **Stop eye tracking**.

Implementation: [FacePanel.tsx](LifeLink_WebApp/web/src/FacePanel.tsx), [gazeMap.ts](LifeLink_WebApp/web/src/face/gazeMap.ts), [faceStream.ts](LifeLink_WebApp/web/src/face/faceStream.ts), [gaze_heatmap.py](LifeLink_WebApp/vision/gaze_heatmap.py).

### Facial-expression monitoring and adaptive assistance

The shared vision runtime derives normalized facial geometry from MediaPipe landmarks. A personal neutral baseline, learned from 30 suitable frames, is used with temporal voting to estimate neutral, happy, sad, surprised and possible distress expressions.

The system also records eye openness and blink events. A sustained distress-like expression (approximately three seconds) can bring the **Call nurse** option into focus and offer help through text and speech. The patient decides whether to accept or dismiss the offer; it does not automatically send a care request.

These are rule-based facial-pattern estimates, not validated emotion recognition, clinical pain assessment or medical diagnosis.

Implementation: [face_analysis.py](LifeLink_WebApp/vision/face_analysis.py), [FacePanel.tsx](LifeLink_WebApp/web/src/FacePanel.tsx), [App.tsx](LifeLink_WebApp/web/src/App.tsx).

### Face identification and enrollment

The **Identify by face** action on the welcome screen uses a local OpenCV Haar cascade and LBPH recognizer. The camera supervisor temporarily lends the device to the identity scanner, checks for a stable match (10 frames, default distance threshold 55) and restores the prior camera mode. The recognized user is mapped to a LifeLink profile; unknown faces fall back to manual selection.

The nurse's Patient Management screen also supports optional face-photo enrollment, linking the captured images to a new profile and retraining the local recognizer. The target is 30 crops, with a minimum of 20 accepted for the enrollment flow.

Face recognition is a convenient demo profile selector, **not authentication or identity verification**. Local image crops and trained biometric models must not be published.

Implementation: [face_id](LifeLink_WebApp/face_id), [face_api.py](LifeLink_WebApp/backend/face_api.py), [FACE_ID_INTEGRATION.md](LifeLink_WebApp/FACE_ID_INTEGRATION.md).

### Personalized controls

The Patient Management studio presents a 3D capability model, selectable movement channels, physical-direction-to-action mapping and an individual calibration wizard. It collects **five samples per enabled channel/direction pair**, validates the calibration and stores an active profile revision. Optional static and complex gestures provide shortcuts to confirmation, back, emergency review and call-nurse review.

At present the patient/caregiver configures the candidate channels and mapping; fully automated discovery of a patient's usable movements remains a research extension.

## Interface showcase

<table>
  <tr>
    <td width="50%"><strong>Face-enabled welcome screen</strong><br><img src="assets/lifelink/welcome-face-id.png" alt="Latest welcome interface with Identify by face" width="100%"></td>
    <td width="50%"><strong>Patient communication</strong><br><img src="assets/lifelink/patient-portal.png" alt="Latest patient portal including Eye tracking" width="100%"></td>
  </tr>
  <tr>
    <td><strong>Eye tracking controls</strong><br><img src="assets/lifelink/eye-tracking-options.png" alt="Start gaze tracking, show heatmap and save results" width="100%"></td>
    <td><strong>Nine-point gaze calibration (simulated UI preview)</strong><br><img src="assets/lifelink/eye-calibration-ui.png" alt="On-screen gaze calibration target using simulated numerical input" width="100%"></td>
  </tr>
  <tr>
    <td><strong>Face enrollment in Patient Management</strong><br><img src="assets/lifelink/face-enrollment.png" alt="New patient profile with optional face enrollment" width="100%"></td>
    <td><strong>Arabic interface (earlier demo)</strong><br><img src="assets/lifelink/arabic-portal.png" alt="Arabic patient communication interface" width="100%"></td>
  </tr>
  <tr>
    <td><strong>3D capability assessment</strong><br><img src="assets/lifelink/capability-assessment.png" alt="Interactive capability assessment with body model" width="100%"></td>
    <td><strong>Individual gesture calibration</strong><br><img src="assets/lifelink/calibration.png" alt="Personalized movement recording wizard" width="100%"></td>
  </tr>
  <tr>
    <td><strong>Nurse station</strong><br><img src="assets/lifelink/nurse-dashboard.png" alt="Ward map and care-request dashboard" width="100%"></td>
    <td><strong>Request status feedback</strong><br><img src="assets/lifelink/request-resolved.png" alt="Resolved request feedback in patient portal" width="100%"></td>
  </tr>
</table>

*The cover is a conceptual illustration. Six interface captures come from the supplied final application with a fictional local database, a test-only Bluetooth stub and no physical camera. The gaze-calibration preview uses simulated numerical face features solely to demonstrate the interface. The Arabic, capability, movement-calibration and resolved-request screenshots are from an earlier working demo. None of these images is a hardware performance measurement.*

## Patient and nurse workflow

1. Select a demo profile manually or use local face identification.
2. On the patient portal, navigate the care-need categories using a configured gesture, handheld object, calibrated gaze selection or manual controls.
3. Review and explicitly confirm a request.
4. On the nurse station, inspect the ward map and request priority, acknowledge the request and mark it resolved.
5. The patient receives the updated status and optional bilingual speech feedback.

Additional implemented supporting modules include:

- **Care requests:** emergency, nurse assistance, pain location, breathing, comfort and water, positioning, family, feelings and other basic AAC categories.
- **Emergency shortcuts:** a raised index gesture opens emergency review; an optional bilateral cross-arm gesture opens call-nurse review. No shortcut submits a request by itself. Urgent requests require two confirmations.
- **Caregiver controls:** air cursor, continuous scrolling, large touchless targets, patient registration and an on-screen name keyboard.
- **Voice feedback:** browser text-to-speech for request events and assistance prompts, in English or Arabic.
- **Context awareness:** local Windows Bluetooth phone registration and proximity checks.
- **AR companion workflow:** optional Android/AR room signage and read-only room-information API for demo requests.

The provided source has no integrated free-form LLM chat, automatic fall detection or IoT room-control module. These may be considered for future work.

## System architecture

```mermaid
flowchart LR
    C["Single RGB camera"] --> H["MediaPipe Holistic<br/>Hands · Pose · Face"]
    C --> Y["YOLO + ByteTrack<br/>Object tracking"]
    H --> G["Gesture engine<br/>$1 + DTW"]
    Y --> G
    H --> F["Facial features<br/>Gaze + expression"]
    G -->|TCP commands| S["Request server"]
    F --> R["Camera supervisor"]
    R -->|Local face stream| B["FastAPI bridge"]
    B <-->|WebSocket / REST| P["Patient portal<br/>Gaze mapping · dwell"]
    B <-->|WebSocket / REST| N["Nurse station"]
    B <-->|TCP| S
    S <--> DB[("SQLite")]
    DB -.-> AR["Optional AR API"]
    B -.->|Exclusive camera ownership| I["Face ID<br/>Haar + LBPH"]
```

The face-identification scanner borrows the camera; it is not a second simultaneous camera feed. Hand/arm/object and facial analysis share the patient-mode stream. Face telemetry is sent as numerical features via the local `/ws/face` endpoint; the application's optional local camera preview is separate.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, TypeScript, Vite, CSS, HTML Canvas, browser speech synthesis |
| API and transport | Python, FastAPI, WebSocket, TCP sockets, SQLite |
| Computer vision | OpenCV, MediaPipe Holistic / refined face landmarks, YOLO, ByteTrack |
| Recognition | $1 recognizer, DTW, individual templates, temporal filtering |
| Gaze | Landmark and iris features, ridge regression, exponential smoothing, dwell |
| Face identification | Haar cascade, CLAHE preprocessing, Local Binary Pattern Histograms (LBPH) |
| Context / evaluation | Windows Bluetooth API, AR companion API, NumPy, Matplotlib, CSV analysis and ANOVA |

## Research and evaluation

### Research direction

**Patient-specific reliability-aware multimodal AAC using a single RGB camera.**

The research aims to support reliable communication when a patient's available movement changes. The current prototype provides an integrated foundation and personalized gesture training, with gaze-assisted selection and priority rules. The next stage is to evaluate automatic, patient-specific capability discovery, reliability estimation and state-preserving modality switching.

| Component | Current status |
| --- | --- |
| Shared camera frames for gesture, object and face analysis | Integrated patient-mode runtime |
| Individual gesture templates, action mapping and validity checks | Implemented |
| Eye gaze calibration, dwell highlighting, heatmap and face features | Integrated into patient portal |
| Gaze-driven frequently-viewed category highlighting | Implemented |
| Face-ID enrollment / profile selection | Implemented local demo flow |
| Fully automatic capability discovery and per-channel reliability learning | Proposed extension |
| Validated autonomous cross-modal switching without interaction interruption | Proposed extension |

### Preliminary component results

| Experiment | Observed result |
| --- | --- |
| DTW, same-session leave-one-out on demo templates | 59/60 correct (98.33%) |
| Fresh guided object-focused development test, as reported in project manuscript | 15/16 correct (93.75%) |
| Standalone gaze calibration, five independent validation targets | Mean normalized positional error 0.0675 (FAIR) |

The five-target validation was a separate development experiment, not part of the current in-browser nine-point calibration. These are not clinical accuracy rates and do not demonstrate autonomous four-channel switching.

### HCI participant experiment

The project also contains a within-subjects comparison of **Hand gestures (MediaPipe)** and **Red control card (YOLO + ByteTrack)**: three participants, six trials per technique, 36 trials in total.

| Metric | Hand | Object card | ANOVA p-value |
| --- | ---: | ---: | ---: |
| Mean task completion time | 31.34 s | 33.34 s | .771 |
| Mean errors per trial | 0.33 | 0.56 | .270 |
| Success rate | 83.33% | 83.33% | 1.000 |
| Mean subjective rating / 5 | 4.33 | 4.22 | .423 |

None of the differences reached statistical significance. The sample is small, participants were team contacts rather than patients, and some trial-cleaning decisions were made after collection. This is a feasibility experiment, not a claim that the two techniques are equivalent or clinically effective.

See [HCI experiment report](Documents/LifeLink_Experiment_ANOVA_Results.pdf) and [experiment protocol](LifeLink_Experiment_Kit/docs/Protocol.md). The project archive also includes a revised research manuscript; share the manuscript publicly only if its publication rights permit it.

## Getting started

### Requirements

- Windows, Python 3.12, Git and a recent Node.js LTS version compatible with Vite.
- One RGB webcam for camera input.
- Bluetooth-capable hardware for the optional phone context workflow.
- Internet access for the initial dependency installation.

### Clone and launch

```powershell
git clone https://github.com/mohamedelsayed31/LifeLink-AI.git
cd LifeLink-AI
cd LifeLink_WebApp
.\START_LIFELINK.bat
```

The portable launcher is designed to create the required local virtual environments, install missing libraries, start the TCP server (5050), FastAPI bridge (8000), Vite frontend (8443) and optional AR service. Keep `LifeLink_WebApp` and `LifeLink_MediaPipe_Test` side by side. Open **http://localhost:8443**.

Stop the managed local services:

```powershell
.\STOP_LIFELINK.bat
```

Do not copy virtual environments from another computer. The included requirements lists and launcher can recreate them. See [backend requirements](LifeLink_WebApp/backend/requirements.txt), [classic vision requirements](LifeLink_MediaPipe_Test/requirements_classic.txt), and [YOLO requirements](LifeLink_MediaPipe_Test/requirements_yolo.txt).

<details>
<summary>Optional: face enrollment on a clean checkout</summary>

Personal face data and identity mappings should not be included in a public clone. The current mapping functions expect a local `face_id/users.json` file. If that file was excluded, initialize an empty demo mapping before enrollment (without replacing an existing file):

```powershell
# Run from LifeLink_WebApp
if (-not (Test-Path .\face_id\users.json)) {
    '{}' | Set-Content -Encoding ASCII .\face_id\users.json
}
```

Once the launcher and OpenCV-contrib environment are ready, use **Patient management → Register patient → Face recognition (optional)** to capture, register and link a fictional demo profile. See [Face ID setup](LifeLink_WebApp/FACE_ID_INTEGRATION.md) for the standalone enrollment/training flow.

</details>

<details>
<summary>Optional: eye-gaze CSV and offline heatmap</summary>

Start eye tracking and complete the on-screen calibration. Choose **Save results** from the Eye tracking menu to download a CSV. Save a screenshot of the corresponding viewport and generate an offline heatmap with the vision environment (OpenCV, NumPy and Matplotlib):

```powershell
# Run from LifeLink_WebApp\vision; replace filenames with your own demo export
& "..\..\LifeLink_MediaPipe_Test\.venv_yolo\Scripts\python.exe" .\gaze_heatmap.py --csv gaze-session.csv --image screenshot.png --viewport 1600x900 --out heatmap.png
```

</details>

The optional mobile AR package requires its authorized companion archive, room signage and local hotspot/API configuration. See [AR setup](LifeLink_WebApp/START_HERE_AR.md) and [automatic AR startup](LifeLink_WebApp/START_AUTOMATIC_AR.md).

### Verification of the supplied final source

- TypeScript typecheck and Vite production build: **passed**.
- Facial-analysis synthetic landmark tests: **10/10 passed**.
- Six core TCP request tests: **6/6 passed**, including emergency confirmation and room isolation.
- $1/DTW component test: **passed**; the 60-recording DTW result above was reproduced.
- The legacy complex-gesture test uses old single-arm wave fixtures that are incompatible with the newer bilateral cross-arm interface (10 errors in 11 tests). The current shortcut requires an updated test suite and live verification.
- Full bridge tests cannot run unmodified in the Linux review environment because the current Bluetooth module imports Windows-specific DLLs. The Windows launcher, camera, Bluetooth, face enrollment and physical AR hardware were not retested here.

## Repository map

```text
LifeLink-AI/
├── LifeLink_WebApp/
│   ├── backend/             # Request service, bridge, profiles, face and AR APIs
│   ├── vision/              # Multimodal recognition, face analysis and heatmaps
│   ├── face_id/             # Local enrollment, training and identification
│   ├── web/src/face/        # Face stream and gaze calibration model
│   ├── web/src/             # Patient and nurse React interfaces
│   └── START_LIFELINK.bat   # Windows startup
├── LifeLink_MediaPipe_Test/  # Vision experiments and supporting models
├── LifeLink_Experiment_Kit/  # Experiment protocol and analysis scripts
├── Documents/               # HCI analysis and aggregate results
├── assets/lifelink/         # Portfolio showcase and demo screenshots
└── README.md
```

## Documentation

- [PACT analysis](Documents/PACT_LifeLink.pdf)
- [Interaction scenario](Documents/LifeLink_Scenario.pdf)
- [Context awareness](Documents/LifeLink_Context_Awareness.pdf)
- [Heuristic evaluation](Documents/Heuristic_Evaluation/HE_Analysis_LifeLink.pdf)
- [HCI experiment report](Documents/LifeLink_Experiment_ANOVA_Results.pdf)
- [Experiment protocol](LifeLink_Experiment_Kit/docs/Protocol.md)

## Team

Developed as a collaborative HCI project at **October University for Modern Sciences and Arts (MSA University)**.

**Mohamed Elsayed · Hafez Abdelghaffar · Mazen Waleed · Saifaldin Kamel · Malak Hussien · Basant Shawki**

See the project research manuscript for full authorship.

## Privacy and limitations

This is an academic, supervised prototype, not a clinically validated medical device or emergency-call replacement. Use fictional demo profiles and obtain consent before any recording. Do not publish face crops, trained identity models, personal calibration files, phone identifiers, credentials, local databases or private participant records. Do not use camera-derived expression labels as medical findings.

---

**LifeLink AI — Accessible communication, designed around the patient.**
