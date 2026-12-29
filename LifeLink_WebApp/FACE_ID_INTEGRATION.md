# Face ID integration (Mazen) – Phase IV item 1: "Capture user ID using Face Identification"

## What it does
On the **Welcome screen**, the new **Identify by face** button:
1. Briefly lends the single camera to `face_id/identify.py`. The gesture or air-cursor camera pauses for up to about 8 seconds, then comes back automatically.
2. Recognises the face with an OpenCV Haar cascade plus LBPH. A match is accepted only if the distance stays ≤ 55 for 10 stable frames.
3. Maps the recognised user ID to a LifeLink profile through `face_id/users.json` → `profile_id`, and opens that profile.
4. Treats an unknown face as **Guest**: it shows a message, and the user selects a profile manually as before.

Identification only selects a profile; it is not authentication. Manual selection, keyboard and gestures still work as before.

## Files changed or added (everything else is Mohamed's handoff, unchanged)
| File | Change |
|---|---|
| `face_id/` (new) | enroll / train / identify + Haar model file; `identify.py` gained `--once --headless --timeout` |
| `face_id/users.json` | user ID → name, room, language, **profile_id** |
| `backend/face_api.py` (new) | `POST /api/profiles/face` (local only) |
| `backend/vision_runtime.py` | `scan_face()`: pause camera → run identify → restore camera; `start()` refuses while a scan is running |
| `backend/bridge.py` | registers the face router (3 lines after the profile router) |
| `web/src/api/profiles.ts` | `resolveFaceProfile()` |
| `web/src/WelcomeScreen.tsx` | "Identify by face" button + status message |

## One-time setup on the demo laptop (~3 min)
Run `START_LIFELINK.bat` once first, so `LifeLink_MediaPipe_Test\.venv` exists (it contains opencv-contrib). Close the app, then:
1. `face_id\1_ENROLL.bat` → type `Patient_001` → look at the camera until 30 photos are saved. Repeat for `Nurse_01` with another person if you want a nurse demo.
2. `face_id\2_TRAIN.bat`
3. Optional test: `face_id\3_TEST_IDENTIFY.bat` (window; press q to quit).
4. Start the app → Welcome → **Identify by face**.

To link a face to another profile (e.g. a patient created in Patient management), set its `profile_id` in `face_id/users.json` to that profile's id.

## Tested
- Backend tests pass (6/6).
- `POST /api/profiles/face` was tested with a simulated scan: recognised → profile, Guest → manual, face not linked → message, broken Python environment → 503 with reason, missing model → "enroll and train first", remote client → 403, camera locked during a scan.
- Frontend: `tsc` and `vite build` pass.
- **Not tested here:** the real webcam on Windows. Do one live run with steps 1–4 before the discussion.

## Privacy
`faces/` and `model/` contain real face data. They are in `.gitignore`, are not included in this zip, and are created on the demo laptop only, with the person's permission.
