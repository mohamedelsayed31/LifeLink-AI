"""LifeLink experimental 9-point gaze calibration v2.

Improvements over v1:
- Full-screen calibration targets (same single camera stream).
- Separate left/right eye iris features instead of averaging both eyes.
- Feature standardization + ridge regression.
- Independent 5-point validation after calibration.
- Saves to gaze_calibration_test_v2.json; does not overwrite v1.

Development test only. No OS cursor, clicks, network calls, or patient data.
Run:
    & ".\\.venv_yolo\\Scripts\\python.exe" .\\gaze_calibration_test_v2.py

Keys:
    SPACE = start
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
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW = "LifeLink Gaze Calibration V2 - TEST ONLY"
OUTPUT_PATH = ROOT / "gaze_calibration_test_v2.json"

GRID = (0.22, 0.50, 0.78)
CALIBRATION_TARGETS = [
    (x, y, f"{row}-{col}")
    for y, row in zip(GRID, ("TOP", "MIDDLE", "BOTTOM"))
    for x, col in zip(GRID, ("LEFT", "CENTER", "RIGHT"))
]
VALIDATION_TARGETS = [
    (0.30, 0.22, "VALIDATE-TOP-LEFT"),
    (0.70, 0.22, "VALIDATE-TOP-RIGHT"),
    (0.50, 0.50, "VALIDATE-CENTER"),
    (0.30, 0.78, "VALIDATE-BOTTOM-LEFT"),
    (0.70, 0.78, "VALIDATE-BOTTOM-RIGHT"),
]

SETTLE_SECONDS = 0.75
CAPTURE_SECONDS = 2.4
MIN_SAMPLES = 22
MAX_CAPTURE_SECONDS = 4.5
RIDGE_ALPHA = 0.05
EAR_MIN = 0.13


def point_xy(landmark):
    return float(landmark.x), float(landmark.y)


def eye_ratio(iris, corner_a, corner_b, upper, lower):
    """Return iris position normalized within one eye; robust to point order."""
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
    """Four features: left-eye x/y and right-eye x/y iris ratios."""
    p = face_landmarks.landmark
    if len(p) < 478:
        return None
    left = eye_ratio(p[468], p[33], p[133], p[159], p[145])
    right = eye_ratio(p[473], p[362], p[263], p[386], p[374])
    if left is None or right is None:
        return None
    values = np.asarray([left[0], left[1], right[0], right[1]], dtype=np.float64)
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


def fit_model(features, targets):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-4] = 1e-4
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1], dtype=np.float64) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"mean": mean, "scale": scale, "coefficients": coefficients}


def predict(features, model):
    f = np.asarray(features, dtype=np.float64)
    z = (f - model["mean"]) / model["scale"]
    row = np.concatenate([[1.0], z])
    result = row @ model["coefficients"]
    return np.clip(result, 0.0, 1.0)


def loo_errors(features, targets):
    errors = []
    for i in range(len(features)):
        train_x = [v for j, v in enumerate(features) if j != i]
        train_y = [v for j, v in enumerate(targets) if j != i]
        model = fit_model(train_x, train_y)
        predicted = predict(features[i], model)
        errors.append(float(np.linalg.norm(predicted - np.asarray(targets[i]))))
    return float(np.mean(errors)), errors


def draw_text(frame, text, y, scale=0.52, color=(245, 245, 245), thickness=1):
    cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_target(frame, xy, label, color=(0, 220, 255)):
    h, w = frame.shape[:2]
    x, y = int(xy[0] * w), int(xy[1] * h)
    cv2.circle(frame, (x, y), 27, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 18, color, 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 5, color, -1, cv2.LINE_AA)
    cv2.line(frame, (x - 38, y), (x + 38, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 38), (x, y + 38), color, 1, cv2.LINE_AA)
    cv2.putText(frame, label, (max(8, x - 75), min(h - 12, y + 55)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def draw_iris(frame, face_landmarks):
    h, w = frame.shape[:2]
    p = face_landmarks.landmark
    if len(p) < 478:
        return
    for idx in (468, 473):
        x, y = int(p[idx].x * w), int(p[idx].y * h)
        cv2.circle(frame, (x, y), 6, (0, 255, 120), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 11, (0, 0, 0), 1, cv2.LINE_AA)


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


def save_result(calibration_features, calibration_targets, model,
                loo_mean, loo_values, validation_rows, validation_mean):
    payload = {
        "type": "experimental_gaze_calibration_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "camera_index": CAMERA_INDEX,
        "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "display_mode": "fullscreen_camera_preview_targets",
        "features": [
            "left_iris_horizontal_ratio",
            "left_iris_vertical_ratio",
            "right_iris_horizontal_ratio",
            "right_iris_vertical_ratio",
        ],
        "mapping": "standardized_ridge_regression_to_normalized_preview_coordinates",
        "model": {
            "feature_mean": model["mean"].tolist(),
            "feature_scale": model["scale"].tolist(),
            "coefficients": model["coefficients"].tolist(),
            "ridge_alpha": RIDGE_ALPHA,
        },
        "calibration_features_median": [np.asarray(v).tolist() for v in calibration_features],
        "calibration_targets_normalized": calibration_targets,
        "leave_one_out_mean_error_normalized": loo_mean,
        "leave_one_out_errors_normalized": loo_values,
        "validation": validation_rows,
        "validation_mean_error_normalized": validation_mean,
        "quality": (
            "GOOD" if validation_mean is not None and validation_mean <= 0.04
            else "FAIR" if validation_mean is not None and validation_mean <= 0.08
            else "WEAK"
        ),
        "limitations": [
            "Development prototype only; not a clinical accuracy result.",
            "Coordinates refer to the full-screen calibration preview, not the OS desktop.",
            "Accuracy depends on camera placement, head stability, lighting, glasses, and individual eye anatomy.",
            "No patient identifier or raw video is stored.",
            "Do not enable dwell selection when quality is WEAK.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print("[INFO] One camera stream | full-screen 9-point gaze calibration v2")
    print("[INFO] Separate left/right iris features + independent validation.")
    print("[INFO] Test only: no OS cursor, clicks, network calls, or patient data.")
    print("[READY] Press SPACE in the camera window to start; Q to quit.", flush=True)

    cap = open_camera()
    state = "intro"
    target_phase = "calibration"
    target_index = 0
    target_started = 0.0
    samples = []
    retries = 0
    calibration_features = []
    calibration_targets = [(x, y) for x, y, _ in CALIBRATION_TARGETS]
    validation_rows = []
    model = None
    loo_mean = None
    loo_values = []
    validation_mean = None
    current_features = None
    fps = 0.0
    status = "Press SPACE to start"
    frame_count = 0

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
                valid = features is not None and (ear is None or ear >= EAR_MIN)
                current_features = features if valid else None
                if face is not None:
                    draw_iris(frame, face)

                now = time.perf_counter()
                target_list = CALIBRATION_TARGETS if target_phase == "calibration" else VALIDATION_TARGETS

                if state in ("calibrating", "validating"):
                    elapsed = now - target_started
                    x, y, label = target_list[target_index]
                    if elapsed >= SETTLE_SECONDS and valid:
                        samples.append(features.copy())

                    if elapsed >= CAPTURE_SECONDS and len(samples) >= MIN_SAMPLES:
                        median = np.median(np.asarray(samples), axis=0)
                        if target_phase == "calibration":
                            calibration_features.append(median)
                            print(f"[CAL {target_index + 1}/9] {label}: n={len(samples)} features={median.round(4).tolist()}", flush=True)
                        else:
                            predicted = predict(median, model)
                            error = float(np.linalg.norm(predicted - np.asarray([x, y])))
                            validation_rows.append({
                                "target": label,
                                "expected": [x, y],
                                "predicted": predicted.tolist(),
                                "error_normalized": error,
                            })
                            print(f"[VALIDATE {target_index + 1}/5] {label}: predicted={predicted.round(3).tolist()} error={error:.4f}", flush=True)

                        target_index += 1
                        samples = []
                        retries = 0
                        target_started = now + 0.45
                        if target_index >= len(target_list):
                            if target_phase == "calibration":
                                model = fit_model(calibration_features, calibration_targets)
                                loo_mean, loo_values = loo_errors(calibration_features, calibration_targets)
                                target_phase = "validation"
                                target_index = 0
                                target_started = now + 0.8
                                state = "validating"
                                print(f"[CALIBRATION FIT] LOO mean error={loo_mean:.4f}", flush=True)
                                status = "Calibration done. Starting independent validation."
                            else:
                                validation_mean = float(np.mean([r["error_normalized"] for r in validation_rows]))
                                save_result(
                                    calibration_features, calibration_targets, model,
                                    loo_mean, loo_values, validation_rows, validation_mean
                                )
                                state = "preview"
                                quality = "GOOD" if validation_mean <= 0.04 else "FAIR" if validation_mean <= 0.08 else "WEAK"
                                status = f"Validation {quality}: mean error {validation_mean:.3f}. R = retry."
                                print(f"[RESULT] Validation mean error={validation_mean:.4f} | {quality}", flush=True)
                                print(f"[SAVED] {OUTPUT_PATH}", flush=True)
                    elif elapsed >= MAX_CAPTURE_SECONDS and len(samples) < MIN_SAMPLES:
                        retries += 1
                        if retries > 2:
                            state = "failed"
                            status = f"Not enough stable eye samples at {label}. Press R to retry."
                            print(f"[FAILED] Insufficient samples at {label}.", flush=True)
                        else:
                            samples = []
                            target_started = now
                            status = f"Hold gaze on {label}; retry {retries}/2"

                h, w = frame.shape[:2]
                # Header is translucent to avoid hiding the face.
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 70), (18, 22, 30), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

                if state == "intro":
                    draw_text(frame, "LifeLink | Gaze Calibration V2 | TEST ONLY", 28, 0.62, (255, 255, 255), 2)
                    draw_text(frame, "Keep head still; look at each dot. Camera should be near screen center.", 55, 0.46)
                    draw_text(frame, "SPACE = start | R = restart | Q / ESC = quit", 78, 0.44, (100, 220, 255))
                elif state in ("calibrating", "validating"):
                    x, y, label = target_list[target_index]
                    phase_name = "CALIBRATION" if state == "calibrating" else "VALIDATION"
                    elapsed = now - target_started
                    if now < target_started:
                        status = "Next target..."
                    elif elapsed < SETTLE_SECONDS:
                        status = f"Look at {label}; keep your head still."
                    else:
                        status = f"Recording {label}: {len(samples)}/{MIN_SAMPLES} samples"
                    draw_text(frame, f"{phase_name} | Point {target_index + 1}/{len(target_list)}: {label}", 24, 0.54, (255, 255, 255), 2)
                    draw_text(frame, status, 47, 0.42, (100, 230, 255))
                    draw_text(frame, "Keep your head still; move your eyes only.", 66, 0.39)
                    draw_target(frame, (x, y), label)
                    progress = min(1.0, len(samples) / MIN_SAMPLES)
                    cv2.rectangle(frame, (16, h - 18), (w - 16, h - 10), (65, 65, 65), -1)
                    cv2.rectangle(frame, (16, h - 18), (16 + int((w - 32) * progress), h - 10), (0, 210, 160), -1)
                elif state == "preview" and model is not None:
                    quality = "GOOD" if validation_mean <= 0.04 else "FAIR" if validation_mean <= 0.08 else "WEAK"
                    draw_text(frame, f"VALIDATION: {quality} | mean error={validation_mean:.3f}", 28, 0.60, (255, 255, 255), 2)
                    draw_text(frame, "Preview only - no selection. R = recalibrate | Q = quit", 56, 0.45, (100, 230, 255))
                    if current_features is not None:
                        pred = predict(current_features, model)
                        cx, cy = int(pred[0] * w), int(pred[1] * h)
                        cv2.circle(frame, (cx, cy), 18, (20, 20, 20), 3, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 12, (0, 220, 255), 3, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 130), -1, cv2.LINE_AA)
                    else:
                        draw_text(frame, "Eyes unavailable - cursor hidden", h - 24, 0.48, (0, 120, 255), 2)
                elif state == "failed":
                    draw_text(frame, "Calibration failed", 30, 0.65, (0, 100, 255), 2)
                    draw_text(frame, status, 60, 0.46)
                    draw_text(frame, "R = retry | Q = quit", 82, 0.44)
                face_status = "FACE OK" if face is not None else "FACE LOST"
                eye_status = "EYES OK" if valid else "EYES LOST / BLINK"
                cv2.putText(frame, f"{face_status} | {eye_status} | FPS {fps:.1f}",
                            (12, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                            (235, 235, 235), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, frame)

                frame_time = time.perf_counter() - tick
                inst = 1.0 / max(frame_time, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    state = "intro"
                    target_phase = "calibration"
                    target_index = 0
                    target_started = 0.0
                    samples = []
                    retries = 0
                    calibration_features = []
                    validation_rows = []
                    model = None
                    loo_mean = None
                    loo_values = []
                    validation_mean = None
                    status = "Press SPACE to start"
                    print("[RESET] Press SPACE to start again.", flush=True)
                if key == 32 and state in ("intro", "failed"):
                    state = "calibrating"
                    target_phase = "calibration"
                    target_index = 0
                    target_started = time.perf_counter()
                    samples = []
                    retries = 0
                    calibration_features = []
                    validation_rows = []
                    model = None
                    loo_mean = None
                    loo_values = []
                    validation_mean = None
                    print("[START] 9-point calibration started.", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
