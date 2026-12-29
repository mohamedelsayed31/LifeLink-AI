# LifeLink AI

**Adaptive multimodal assistive communication for patients and caregivers.**

![LifeLink AI — project showcase concept](assets/lifelink/cover.png)

An accessibility-focused research prototype that helps patients communicate care needs through alternative input methods and gives nursing staff a dedicated interface for responding to requests.

**MSA University · CS484 Human–Computer Interaction · Academic research prototype**

[Explore the interface](#interface-showcase) · [Architecture](#system-architecture) · [Run locally](#getting-started) · [Research paper](LifeLink_AI_Revised_Paper.pdf)

---

## The problem

Conventional assistive interfaces can be difficult to use when a patient has limited or changing motor control. A control method that works reliably for one person may require too much movement from another person.

LifeLink combines camera-based interaction, individualized gesture calibration and a shared patient–nurse communication workflow. Our research direction is to move beyond manually configured control toward **patient-specific, reliability-aware selection of usable input channels** using a single RGB camera.

## Interface showcase

<table>
  <tr>
    <td width="50%"><strong>Patient communication</strong><br><img src="assets/lifelink/patient-portal.png" alt="Accessible patient portal with large request cards" width="100%"></td>
    <td width="50%"><strong>Nurse station</strong><br><img src="assets/lifelink/nurse-dashboard.png" alt="Nurse station showing ward map and care requests" width="100%"></td>
  </tr>
  <tr>
    <td><strong>3D capability assessment</strong><br><img src="assets/lifelink/capability-assessment.png" alt="Interactive capability assessment with body model" width="100%"></td>
    <td><strong>Personalized gesture calibration</strong><br><img src="assets/lifelink/calibration.png" alt="Calibration wizard with sample recording controls" width="100%"></td>
  </tr>
  <tr>
    <td><strong>Arabic interface</strong><br><img src="assets/lifelink/arabic-portal.png" alt="Arabic patient communication interface" width="100%"></td>
    <td><strong>Request status feedback</strong><br><img src="assets/lifelink/request-resolved.png" alt="Patient feedback confirming a resolved request" width="100%"></td>
  </tr>
</table>

*The cover is a conceptual illustration. Screenshots are from an earlier working demo with fictional patient data; the camera was paused during capture. They are not screenshots of a completed eye-tracking or biometric evaluation.*

## Key features

| Module | Purpose |
| --- | --- |
| Patient portal | Large, accessible care-request options with confirmation and status feedback. |
| Nurse station | Ward overview, incoming requests, acknowledgement and resolution. |
| Gesture recognition | Camera-based hand, arm and finger movements; directional navigation and confirmation. |
| Object control | YOLO detection and ByteTrack tracking of a physical object as an alternative input. |
| Personalized controls | Individual patient profiles, capability assessment, action mapping and gesture samples. |
| Touchless caregiver interaction | Air cursor, dwell selection, two-finger scrolling and on-screen name entry. |
| Eye gaze and facial analysis | Prototype modules and development tests for additional visual inputs, including gaze calibration and heatmap analysis. |
| Face identification | Experimental local face enrollment and recognition for demo profile selection. |
| Context-aware extensions | Bluetooth integration and a companion AR room-information workflow. |

## Demo workflow

1. Open LifeLink, select a demo patient profile and enter the patient portal.
2. Navigate to a care need, review the request and confirm it.
3. Open a nurse session, view the incoming request, acknowledge it and mark it resolved.
4. Return to the patient portal to see the updated request status.
5. Open **Patient Management** from the nurse station to configure and calibrate personalized controls.

Manual controls can be used to demonstrate the communication workflow without camera tracking. Camera-based input requires its corresponding dependencies, local device access and calibration.

## System architecture

The diagram summarizes the core request and gesture pipeline. Face identification, gaze analysis and Bluetooth are additional prototype modules; it does not imply that every input channel is already evaluated together in a single autonomous runtime.

```mermaid
flowchart LR
    CAMERA["RGB camera"] --> VISION["Vision runtime<br/>MediaPipe + YOLO / ByteTrack"]
    VISION --> GESTURE["Gesture recognition<br/>$1 + DTW + patient templates"]
    GESTURE -->|TCP commands| SERVER["Request server"]
    BRIDGE["FastAPI bridge"] -.->|manages runtime| VISION
    PATIENT["Patient portal"] <-->|WebSocket / REST| BRIDGE
    NURSE["Nurse station"] <-->|WebSocket / REST| BRIDGE
    BRIDGE <-->|TCP| SERVER
    SERVER <--> DB[("SQLite")]
    DB -.-> AR["Optional AR API"]
```

## Technology stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, TypeScript, Vite, CSS |
| Backend | Python, FastAPI, WebSocket, TCP sockets, SQLite |
| Computer vision | OpenCV, MediaPipe Hands / Pose / Face Mesh, YOLO, ByteTrack |
| Recognition | $1 gesture recognizer, Dynamic Time Warping (DTW), patient-specific templates |
| Face identification | Haar cascade and LBPH |
| Context and extensions | Bluetooth Low Energy, AR companion API |
| Evaluation | Python experiment scripts, CSV-based analysis, HCI evaluation documents |

## Research contribution

Our proposed contribution is a **patient-specific, reliability-aware multimodal assistive communication framework**. The intended system would assess candidate movements, learn usable movement ranges, compare channels by observed reliability and preserve the current interaction state when a channel changes.

| Research component | Status |
| --- | --- |
| Camera-based hand/arm/object recognition and individual gesture calibration | Implemented prototype |
| Patient-specific thresholds and gesture templates | Implemented prototype |
| Gaze calibration, stabilization and facial modules | Prototype and component-level tests |
| Fully automated capability discovery without nurse-selected channels | Proposed research extension |
| Validated autonomous cross-modal switching with uninterrupted interaction | Proposed research extension |

### Preliminary development evidence

The revised paper reports the following component-level results:

| Experiment | Preliminary result |
| --- | --- |
| Gesture DTW, same-session leave-one-out evaluation | 59/60 correct classifications (98.33%) |
| Fresh guided object-focused development trial | 15/16 correct classifications (93.75%) |
| Standalone gaze calibration, five independent validation targets | Mean normalized positional error: 0.0675 |

These are limited development tests, not clinical accuracy estimates or evidence that autonomous switching has been validated. The gaze error is a normalized distance, not an accuracy percentage. Broader participant testing and comparison against manual modality selection remain important next steps.

**Paper:** [LifeLink AI — Revised Research Paper (PDF)](LifeLink_AI_Revised_Paper.pdf)

## Getting started

### Prerequisites

- Windows with Python 3.12 and a recent Node.js version compatible with the included frontend.
- Git and npm.
- A webcam for camera-based controls; Bluetooth hardware is optional.
- Internet access to install missing dependencies.

### 1. Clone

```powershell
git clone https://github.com/mohamedelsayed31/LifeLink-AI.git
cd LifeLink-AI
```

### 2. Launch

Keep `LifeLink_WebApp` and `LifeLink_MediaPipe_Test` side by side, as provided by the repository. Run the included Windows launcher:

```powershell
cd LifeLink_WebApp
.\START_LIFELINK.bat
```

The portable launcher is designed to create missing Python environments and install missing packages on first startup, including the frontend dependencies. An internet connection is required for initial setup.

Open **http://localhost:8443** when startup completes. The local request server and WebSocket bridge use ports 5050 and 8000 respectively. If a port is occupied, close the previous instance before restarting.

Stop the services with:

```powershell
.\STOP_LIFELINK.bat
```

<details>
<summary>Manual dependency setup (optional)</summary>

From the repository root, the exported dependency lists can be used to prepare the corresponding local environments:

```powershell
py -3.12 -m venv LifeLink_WebApp\.venv
& ".\LifeLink_WebApp\.venv\Scripts\python.exe" -m pip install -r LifeLink_WebApp\backend\requirements.txt

py -3.12 -m venv LifeLink_MediaPipe_Test\.venv
& ".\LifeLink_MediaPipe_Test\.venv\Scripts\python.exe" -m pip install -r LifeLink_MediaPipe_Test\requirements_classic.txt

py -3.12 -m venv LifeLink_MediaPipe_Test\.venv_yolo
& ".\LifeLink_MediaPipe_Test\.venv_yolo\Scripts\python.exe" -m pip install -r LifeLink_MediaPipe_Test\requirements_yolo.txt

cd LifeLink_WebApp\web
npm ci
cd ..
.\START_LIFELINK.bat
```

Additional dependency lists are available in [LifeLink_WebApp/requirements.txt](LifeLink_WebApp/requirements.txt) and [face_id/requirements.txt](LifeLink_WebApp/face_id/requirements.txt). Consult the module-specific instructions before face enrollment or AR setup.

</details>

**Setup note:** these instructions follow the portable launcher and documented project layout. Startup and hardware integration have not been independently verified from a fresh clone of the final repository.

### Optional modules

- **Face ID:** follow [FACE_ID_INTEGRATION.md](LifeLink_WebApp/FACE_ID_INTEGRATION.md). Enroll consenting demo participants and train local face data as needed.
- **AR:** follow [START_HERE_AR.md](LifeLink_WebApp/START_HERE_AR.md) and [START_AUTOMATIC_AR.md](LifeLink_WebApp/START_AUTOMATIC_AR.md). The separate mobile AR package, local API configuration and phone setup are required for the full AR demonstration.
- **Experiment kit:** follow [Protocol.md](LifeLink_Experiment_Kit/docs/Protocol.md) to prepare a supervised comparison session.

## Repository structure

```text
LifeLink-AI/
├── LifeLink_WebApp/
│   ├── backend/            # Request service, bridge and APIs
│   ├── vision/             # Gesture recognition and camera runtime
│   ├── face_id/            # Face enrollment, training and identification
│   ├── web/                # React interface
│   └── START_LIFELINK.bat  # Windows launcher
├── LifeLink_MediaPipe_Test/ # Computer-vision experiments and models
├── LifeLink_Experiment_Kit/ # HCI experiment scripts and protocol
├── Documents/              # HCI analysis and supporting reports
├── assets/lifelink/        # Project showcase and demo screenshots
├── LifeLink_AI_Revised_Paper.pdf
└── README.md
```

## Documentation and evaluation

- [Research paper](LifeLink_AI_Revised_Paper.pdf)
- [PACT analysis](Documents/PACT_LifeLink.pdf)
- [Interaction scenario](Documents/LifeLink_Scenario.pdf)
- [Context awareness](Documents/LifeLink_Context_Awareness.pdf)
- [Heuristic evaluation](Documents/Heuristic_Evaluation/HE_Analysis_LifeLink.pdf)
- [Experiment analysis](Documents/LifeLink_Experiment_ANOVA_Results.pdf)
- [Experiment protocol](LifeLink_Experiment_Kit/docs/Protocol.md)

## Project team

Developed as a collaborative HCI research project at **October University for Modern Sciences and Arts (MSA University)**.

**Mohamed Elsayed · Hafez Abdelghaffar · Mazen Waleed · Saifaldin Kamel · Malak Hussien · Basant Shawki**

See the [research paper](LifeLink_AI_Revised_Paper.pdf) for full authorship.

## Privacy and limitations

LifeLink is an academic, supervised demonstration prototype, not a clinically validated medical device or replacement for normal patient monitoring. Do not use it with real medical records or rely on its emergency features for real-world care.

Keep local databases, credentials, enrolled faces, personal gesture profiles, phone registration details and private experiment recordings out of public repositories. Generate your own fictional demo data and obtain consent before collecting biometric data. The optional private AR mobile archive is distributed separately, where authorized.

---

**LifeLink AI — Accessible communication, designed around the patient.**
