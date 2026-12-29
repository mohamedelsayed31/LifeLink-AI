"""LifeLink Gaze Cursor Stability Test.

Loads gaze_calibration_test_v2.json and measures:
- Raw vs exponentially smoothed cursor jitter while fixating targets.
- Tracking availability / dropouts.
- Cursor hiding and reacquisition after brief face/eye occlusion.

This is a development test only:
- One camera stream.
- No OS cursor, clicks, dwell selection, network calls, or patient data.
- Calibration JSON is read-only and never overwritten.

Run:
    & ".\\.venv_yolo\\Scripts\\python.exe" .\\gaze_cursor_stability_test.py

Keys:
    SPACE = start guided stability test
    R = restart
    Q / ESC = quit
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
CALIBRATION_PATH = ROOT / "gaze_calibration_test_v2.json"
OUTPUT_PATH = ROOT / "gaze_cursor_stability_test.json"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW = "LifeLink Gaze Cursor Stability - TEST ONLY"

# Five fixation targets within the calibrated region.
TEST_TARGETS = [
    (0.30, 0.22, "TOP-LEFT"),
    (0.70, 0.22, "TOP-RIGHT"),
    (0.50, 0.50, "CENTER"),
    (0.30, 0.78, "BOTTOM-LEFT"),
    (0.70, 0.78, "BOTTOM-RIGHT"),
]
SETTLE_SECONDS = 1.0
SAMPLE_SECONDS = 4.0
MIN_VALID_SAMPLES = 35
SMOOTH_ALPHA = 0.22
REACQUIRE_SECONDS = 5.0
OCCLUSION_SECONDS = 2.0
MAX_CURSOR_STEP_PX = 100.0


def point_xy(landmark):
    return float(landmark.x), float(landmark.y)


def eye_ratio(iris, corner_a, corner_b, upper, lower):
    x1, _ = point_xy(corner_a)
    x2, _ = point_xy(corner_b)
    ix, iy = point_xy(iris)
    top_y = min(float(upper.y), float(lower.y))
    bottom_y = max(float(upper.y), float(lower.y))
    left_x, right_x = min(x1, x2), max(x1, x2)
    if right_x - left_x < 1e-6 or bottom_y - top_y < 1e-6:
        return None
    return (
        (ix - left_x) / (right_x - left_x),
        (iy - top_y) / (bottom_y - top_y),
    )


def eye_features(face_landmarks):
    p = face_landmarks.landmark
    if len(p) < 478:
        return None
    left = eye_ratio(p[468], p[33], p[133], p[159], p[145])
    right = eye_ratio(p[473], p[362], p[263], p[386], p[374])
    if left is None or right is None:
        return None
    values = np.asarray(
        [left[0], left[1], right[0], right[1]], dtype=np.float64
    )
    if not np.all(np.isfinite(values)):
        return None
    return values


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def eye_openness(face_landmarks):
    p = face_landmarks.landmark
    if len(p) < 478:
        return None
    left = (
        distance(p[160], p[144]) + distance(p[158], p[153])
    ) / max(2 * distance(p[33], p[133]), 1e-6)
    right = (
        distance(p[385], p[380]) + distance(p[387], p[373])
    ) / max(2 * distance(p[362], p[263]), 1e-6)
    return float((left + right) / 2.0)


def load_model(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {path}\n"
            "Run gaze_calibration_test_v2.py first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("type") != "experimental_gaze_calibration_v2":
        raise ValueError("Unsupported calibration file. Expected V2 JSON.")
    m = payload["model"]
    mean = np.asarray(m["feature_mean"], dtype=np.float64)
    scale = np.asarray(m["feature_scale"], dtype=np.float64)
    coeff = np.asarray(m["coefficients"], dtype=np.float64)
    if mean.shape != (4,) or scale.shape != (4,) or coeff.shape != (5, 2):
        raise ValueError("Calibration model has unexpected dimensions.")
    scale[scale < 1e-4] = 1e-4
    return payload, {"mean": mean, "scale": scale, "coefficients": coeff}


def predict(features, model):
    z = (np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"]
    row = np.concatenate([[1.0], z])
    return np.clip(row @ model["coefficients"], 0.0, 1.0)


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable. Close other camera apps and retry.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def draw_text(frame, text, y, scale=0.48, color=(245, 245, 245), thickness=1):
    cv2.putText(frame, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_target(frame, xy, label):
    h, w = frame.shape[:2]
    x, y = int(xy[0] * w), int(xy[1] * h)
    color = (0, 220, 255)
    cv2.circle(frame, (x, y), 24, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 17, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)
    cv2.line(frame, (x - 32, y), (x + 32, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 32), (x, y + 32), color, 1, cv2.LINE_AA)
    cv2.putText(frame, label, (max(8, x - 68), min(h - 8, y + 48)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)


def draw_cursor(frame, xy, color=(0, 255, 120), radius=10):
    h, w = frame.shape[:2]
    x = int(np.clip(xy[0], 0, 1) * (w - 1))
    y = int(np.clip(xy[1], 0, 1) * (h - 1))
    cv2.circle(frame, (x, y), radius + 5, (10, 10, 10), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 3, color, -1, cv2.LINE_AA)


def px_jitter(points, width, height):
    arr = np.asarray(points, dtype=np.float64)
    if len(arr) < 2:
        return None
    px = arr.copy()
    px[:, 0] *= width
    px[:, 1] *= height
    center = np.median(px, axis=0)
    radial = np.linalg.norm(px - center, axis=1)
    # RMS radial deviation from median position.
    rms = float(np.sqrt(np.mean(radial ** 2)))
    p95 = float(np.percentile(radial, 95))
    return {"rms_px": rms, "p95_radius_px": p95,
            "median_x_px": float(center[0]), "median_y_px": float(center[1])}


def classify_jitter(rms):
    if rms is None:
        return "INSUFFICIENT"
    if rms <= 8:
        return "GOOD"
    if rms <= 15:
        return "ACCEPTABLE"
    return "UNSTABLE"


def save_results(rows, reacquisition, total_frames, valid_frames, fps_mean):
    valid_ratio = valid_frames / max(total_frames, 1)
    jitter_values = [r["smoothed_jitter"]["rms_px"] for r in rows
                     if r.get("smoothed_jitter")]
    overall_jitter = float(np.mean(jitter_values)) if jitter_values else None
    payload = {
        "type": "experimental_gaze_cursor_stability_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_source": CALIBRATION_PATH.name,
        "camera_index": CAMERA_INDEX,
        "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "smoothing_alpha": SMOOTH_ALPHA,
        "test_targets": [list(t) for t in TEST_TARGETS],
        "fixation_results": rows,
        "overall_mean_smoothed_rms_jitter_px": overall_jitter,
        "overall_jitter_grade": classify_jitter(overall_jitter),
        "tracking_valid_ratio": valid_ratio,
        "reacquisition_test": reacquisition,
        "average_fps_approx": fps_mean,
        "limitations": [
            "Development prototype only; not a clinical accuracy result.",
            "Jitter thresholds are initial engineering thresholds for a 640x480 preview.",
            "This test measures cursor stability, not absolute gaze accuracy.",
            "No OS cursor, click, dwell selection, patient ID, or raw video is used.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    calibration_payload, model = load_model(CALIBRATION_PATH)
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print("[INFO] Loaded calibration:", CALIBRATION_PATH.name)
    print("[INFO] Previous validation quality:", calibration_payload.get("quality"))
    print("[INFO] One camera stream | cursor stability only")
    print("[INFO] No OS cursor, no clicks, no dwell, no network, no patient data.")
    print("[READY] Press SPACE in the camera window to start; Q to quit.", flush=True)

    cap = open_camera()
    state = "intro"
    target_index = 0
    phase_started = 0.0
    target_samples_raw = []
    target_samples_smooth = []
    smoothed = None
    results = []
    reacquisition = {"tested": False, "hidden_during_occlusion": None,
                     "reacquired": None, "reacquisition_seconds": None}
    reacq_phase = "not_started"
    reacq_started = None
    reacq_deadline = None
    total_frames = 0
    valid_frames = 0
    fps_values = []
    fps = 0.0
    last_valid = False
    loss_count = 0
    cursor_visible = False

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except cv2.error:
        pass

    try:
        with mp.solutions.holistic.Holistic(
            model_complexity=0,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while True:
                tick = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    print("[CAMERA ERROR] Failed to read frame.", flush=True)
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                rgb.flags.writeable = True

                face = result.face_landmarks
                features = eye_features(face) if face is not None else None
                ear = eye_openness(face) if face is not None else None
                valid = features is not None and (ear is None or ear >= 0.13)
                raw_prediction = predict(features, model) if valid else None

                total_frames += 1
                if valid:
                    valid_frames += 1
                    if smoothed is None:
                        smoothed = raw_prediction.copy()
                    else:
                        smoothed = SMOOTH_ALPHA * raw_prediction + (1.0 - SMOOTH_ALPHA) * smoothed
                    cursor_visible = True
                else:
                    cursor_visible = False
                    if last_valid:
                        loss_count += 1
                    # Reset smoothing after loss so reacquisition doesn't jump from stale state.
                    smoothed = None
                last_valid = valid

                now = time.perf_counter()
                h, w = frame.shape[:2]
                status = "Press SPACE to start"

                if state == "fixation":
                    tx, ty, label = TEST_TARGETS[target_index]
                    elapsed = now - phase_started
                    if elapsed >= SETTLE_SECONDS and valid and raw_prediction is not None:
                        target_samples_raw.append(raw_prediction.copy())
                        target_samples_smooth.append(smoothed.copy())
                    status = (
                        f"Look at {label}; keep head still."
                        if elapsed < SETTLE_SECONDS
                        else f"Hold gaze: {len(target_samples_raw)} samples"
                    )
                    if elapsed >= SETTLE_SECONDS + SAMPLE_SECONDS:
                        if len(target_samples_raw) >= MIN_VALID_SAMPLES:
                            raw_metrics = px_jitter(target_samples_raw, w, h)
                            smooth_metrics = px_jitter(target_samples_smooth, w, h)
                            row = {
                                "target": label,
                                "target_xy": [tx, ty],
                                "valid_samples": len(target_samples_raw),
                                "raw_jitter": raw_metrics,
                                "smoothed_jitter": smooth_metrics,
                                "smoothed_grade": classify_jitter(
                                    smooth_metrics["rms_px"] if smooth_metrics else None
                                ),
                            }
                            results.append(row)
                            print(
                                f"[FIXATION {target_index + 1}/{len(TEST_TARGETS)}] {label}: "
                                f"raw RMS={raw_metrics['rms_px']:.1f}px, "
                                f"smoothed RMS={smooth_metrics['rms_px']:.1f}px "
                                f"({row['smoothed_grade']}), n={len(target_samples_raw)}",
                                flush=True,
                            )
                        else:
                            print(
                                f"[FIXATION RETRY] {label}: only {len(target_samples_raw)} "
                                f"valid samples. Press R to restart test.",
                                flush=True,
                            )
                            state = "failed"
                            status = f"Insufficient eye tracking samples at {label}. Press R."
                        if state != "failed":
                            target_index += 1
                            target_samples_raw = []
                            target_samples_smooth = []
                            if target_index >= len(TEST_TARGETS):
                                state = "reacquisition_prompt"
                                status = "Fixations complete. Next: brief eye occlusion test."
                                print("[FIXATIONS COMPLETE] Starting reacquisition test.", flush=True)
                            else:
                                phase_started = now
                elif state == "reacquisition":
                    elapsed = now - reacq_started
                    if reacq_phase == "occlusion":
                        status = "Turn your face away from the camera for 2 seconds."
                        if elapsed >= OCCLUSION_SECONDS:
                            reacquisition["hidden_during_occlusion"] = not cursor_visible
                            reacq_phase = "restore"
                            reacq_started = now
                            status = "Uncover eyes and look at CENTER."
                            print(f"[OCCLUSION] Cursor hidden: {reacquisition['hidden_during_occlusion']}", flush=True)
                    elif reacq_phase == "restore":
                        status = "Look at CENTER; waiting for tracking to return."
                        if valid:
                            reacquisition["reacquired"] = True
                            reacquisition["reacquisition_seconds"] = round(now - reacq_started, 3)
                            reacq_phase = "done"
                            reacquisition["tested"] = True
                            state = "complete"
                            status = "Reacquisition complete. Press Q to exit."
                            print(
                                f"[REACQUISITION] Restored in "
                                f"{reacquisition['reacquisition_seconds']} seconds.",
                                flush=True,
                            )
                        elif now - reacq_started > REACQUIRE_SECONDS:
                            reacquisition["reacquired"] = False
                            reacquisition["tested"] = True
                            reacq_phase = "done"
                            state = "complete"
                            status = "Tracking did not return within 5 seconds. Press Q."
                            print("[REACQUISITION] FAILED: no tracking within 5 seconds.", flush=True)

                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 78), (18, 22, 30), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

                if state == "intro":
                    draw_text(frame, "LifeLink | Gaze Cursor Stability Test", 26, 0.58, (255, 255, 255), 2)
                    draw_text(frame, "Fixate each target for 5 seconds. Keep your head still.", 51, 0.43)
                    draw_text(frame, "SPACE = start | R = restart | Q / ESC = quit", 72, 0.40, (100, 220, 255))
                elif state == "fixation":
                    tx, ty, label = TEST_TARGETS[target_index]
                    draw_text(frame, f"FIXATION {target_index + 1}/{len(TEST_TARGETS)}: {label}", 26, 0.56, (255, 255, 255), 2)
                    draw_text(frame, status, 52, 0.43, (100, 230, 255))
                    draw_text(frame, "Yellow = target | Green = gaze cursor | no selection", 73, 0.39)
                    draw_target(frame, (tx, ty), label)
                elif state == "reacquisition_prompt":
                    draw_text(frame, "FIXATION TEST COMPLETE", 28, 0.60, (255, 255, 255), 2)
                    draw_text(frame, "Next: turn your face away for 2 seconds, then look back.", 54, 0.43)
                    draw_text(frame, "SPACE = start reacquisition test | R = restart", 75, 0.40, (100, 220, 255))
                elif state == "reacquisition":
                    draw_text(frame, "TRACKING LOSS / REACQUISITION TEST", 28, 0.55, (255, 255, 255), 2)
                    draw_text(frame, status, 55, 0.44, (100, 230, 255))
                elif state == "complete":
                    mean_vals = [r["smoothed_jitter"]["rms_px"] for r in results if r.get("smoothed_jitter")]
                    mean_jitter = float(np.mean(mean_vals)) if mean_vals else None
                    grade = classify_jitter(mean_jitter)
                    draw_text(frame, f"COMPLETE | Mean smoothed jitter: {mean_jitter:.1f}px ({grade})" if mean_jitter is not None else "COMPLETE", 28, 0.52, (255, 255, 255), 2)
                    draw_text(frame, f"Tracking valid: {valid_frames / max(total_frames, 1) * 100:.1f}% | Loss events: {loss_count}", 54, 0.43)
                    draw_text(frame, "Results saved to gaze_cursor_stability_test.json | Q = quit", 75, 0.39, (100, 220, 255))
                elif state == "failed":
                    draw_text(frame, "TEST INCOMPLETE", 28, 0.60, (0, 100, 255), 2)
                    draw_text(frame, status, 55, 0.44)
                    draw_text(frame, "R = restart | Q = quit", 76, 0.40)
                elif state == "preview":
                    draw_text(frame, "Preview only - no selection", 28, 0.56, (255, 255, 255), 2)

                # Cursor must disappear immediately when face/eyes are unavailable.
                if cursor_visible and smoothed is not None:
                    draw_cursor(frame, smoothed)
                else:
                    draw_text(frame, "GAZE LOST - CURSOR HIDDEN", h - 48, 0.47, (0, 100, 255), 2)

                face_state = "FACE OK" if face is not None else "FACE LOST"
                eye_state = "EYES OK" if valid else "EYES LOST / BLINK"
                cv2.putText(
                    frame, f"{face_state} | {eye_state} | FPS {fps:.1f}",
                    (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (235, 235, 235), 1, cv2.LINE_AA
                )
                cv2.imshow(WINDOW, frame)

                frame_time = time.perf_counter() - tick
                inst = 1.0 / max(frame_time, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                fps_values.append(fps)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    state = "intro"
                    target_index = 0
                    phase_started = 0.0
                    target_samples_raw = []
                    target_samples_smooth = []
                    smoothed = None
                    results = []
                    reacquisition = {"tested": False, "hidden_during_occlusion": None,
                                     "reacquired": None, "reacquisition_seconds": None}
                    reacq_phase = "not_started"
                    reacq_started = None
                    total_frames = 0
                    valid_frames = 0
                    fps_values = []
                    loss_count = 0
                    status = "Press SPACE to start"
                    print("[RESET] Test reset.", flush=True)
                elif key == 32 and state == "intro":
                    state = "fixation"
                    target_index = 0
                    phase_started = time.perf_counter()
                    target_samples_raw = []
                    target_samples_smooth = []
                    results = []
                    print("[START] Five-target fixation stability test.", flush=True)
                elif key == 32 and state == "reacquisition_prompt":
                    state = "reacquisition"
                    reacq_phase = "occlusion"
                    reacq_started = time.perf_counter()
                    print("[REACQUISITION START] Turn your face away from the camera.", flush=True)

        if results:
            fps_mean = float(np.mean(fps_values)) if fps_values else None
            save_results(results, reacquisition, total_frames, valid_frames, fps_mean)
            mean_vals = [r["smoothed_jitter"]["rms_px"] for r in results if r.get("smoothed_jitter")]
            mean_jitter = float(np.mean(mean_vals)) if mean_vals else None
            print(f"[SUMMARY] Mean smoothed jitter={mean_jitter:.2f}px ({classify_jitter(mean_jitter)})", flush=True)
            print(f"[SUMMARY] Tracking valid ratio={valid_frames / max(total_frames, 1):.3f}", flush=True)
            print(f"[SAVED] {OUTPUT_PATH}", flush=True)
        else:
            print("[INFO] No completed fixation results; no report saved.", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
