"""LifeLink experimental 9-point gaze calibration test.

Uses ONE webcam stream and MediaPipe Holistic with refined iris landmarks.
This is a development test only: it does not move the OS cursor, trigger clicks,
write patient records, or send data over the network.

Run from LifeLink_MediaPipe_Test with the existing .venv_yolo environment:
    & ".\\.venv_yolo\\Scripts\\python.exe" .\\gaze_calibration_test.py

Keys:
    SPACE = start calibration (or retry after a failed run)
    R     = restart calibration
    Q/ESC = quit

Calibration targets are shown inside the mirrored camera preview. Keep your
head reasonably still and look directly at each target until it advances.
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
OUTPUT_PATH = ROOT / "gaze_calibration_test.json"

# Targets are inset from the edge to avoid difficult extreme eye rotations.
GRID = (0.12, 0.50, 0.88)
TARGETS = [
    (x, y, name)
    for y, row in zip(GRID, ("TOP", "MIDDLE", "BOTTOM"))
    for x, col in zip(GRID, ("LEFT", "CENTER", "RIGHT"))
    for name in (f"{row}-{col}",)
]

LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
SETTLE_SECONDS = 0.75
MIN_SAMPLES = 16
CAPTURE_SECONDS = 2.2
MAX_CAPTURE_SECONDS = 4.0
MAX_RETRIES = 2


def distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def ratio_between(value: float, edge_a: float, edge_b: float) -> float | None:
    span = abs(edge_b - edge_a)
    if span < 1e-6:
        return None
    low = min(edge_a, edge_b)
    return max(0.0, min(1.0, (value - low) / span))


def estimate_gaze(face_landmarks):
    """Return averaged eye-relative iris ratios (not screen coordinates)."""
    points = face_landmarks.landmark
    if len(points) <= RIGHT_IRIS_CENTER:
        return None

    eye_specs = (
        (LEFT_IRIS_CENTER, 33, 133, 159, 145),
        (RIGHT_IRIS_CENTER, 362, 263, 386, 374),
    )
    xs, ys = [], []
    for iris_i, corner_a, corner_b, upper_i, lower_i in eye_specs:
        iris = points[iris_i]
        x_ratio = ratio_between(iris.x, points[corner_a].x, points[corner_b].x)
        y_ratio = ratio_between(iris.y, points[upper_i].y, points[lower_i].y)
        if x_ratio is not None and math.isfinite(x_ratio):
            xs.append(x_ratio)
        if y_ratio is not None and math.isfinite(y_ratio):
            ys.append(y_ratio)

    if not xs or not ys:
        return None
    return float(np.median(xs)), float(np.median(ys))


def eye_openness(face_landmarks) -> float | None:
    """Approximate EAR, used only to reject obvious blink frames."""
    p = face_landmarks.landmark
    if len(p) < 478:
        return None
    left = (distance(p[160], p[144]) + distance(p[158], p[153])) / max(2 * distance(p[33], p[133]), 1e-6)
    right = (distance(p[385], p[380]) + distance(p[387], p[373])) / max(2 * distance(p[362], p[263]), 1e-6)
    return float((left + right) / 2.0)


def feature_row(gaze_xy):
    gx, gy = gaze_xy
    # A compact affine mapping: [bias, horizontal iris ratio, vertical iris ratio].
    return [1.0, gx, gy]


def fit_mapper(gaze_points, screen_points):
    features = np.asarray([feature_row(p) for p in gaze_points], dtype=np.float64)
    targets = np.asarray(screen_points, dtype=np.float64)
    coefficients, _, _, _ = np.linalg.lstsq(features, targets, rcond=None)
    return coefficients


def predict_screen(gaze_xy, coefficients):
    pred = np.asarray(feature_row(gaze_xy), dtype=np.float64) @ coefficients
    return float(np.clip(pred[0], 0.0, 1.0)), float(np.clip(pred[1], 0.0, 1.0))


def leave_one_out_error(gaze_points, screen_points):
    """Return mean normalized LOO error as a rough prototype quality check."""
    errors = []
    for i in range(len(gaze_points)):
        train_gaze = [p for j, p in enumerate(gaze_points) if j != i]
        train_screen = [p for j, p in enumerate(screen_points) if j != i]
        model = fit_mapper(train_gaze, train_screen)
        estimate = predict_screen(gaze_points[i], model)
        errors.append(math.dist(estimate, screen_points[i]))
    return float(np.mean(errors)), [float(e) for e in errors]


def draw_text(frame, text, y, scale=0.52, color=(245, 245, 245), thickness=1):
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_target(frame, normalized_xy, label, radius=17, color=(0, 210, 255)):
    h, w = frame.shape[:2]
    x = int(normalized_xy[0] * w)
    y = int(normalized_xy[1] * h)
    cv2.circle(frame, (x, y), radius + 8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)
    cv2.line(frame, (x - 28, y), (x + 28, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 28), (x, y + 28), color, 1, cv2.LINE_AA)
    cv2.putText(frame, label, (max(8, x - 42), min(h - 10, y + 43)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return x, y


def draw_iris(frame, face_landmarks):
    h, w = frame.shape[:2]
    p = face_landmarks.landmark
    if len(p) <= RIGHT_IRIS_CENTER:
        return
    for iris_i in (LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER):
        point = p[iris_i]
        center = (int(point.x * w), int(point.y * h))
        cv2.circle(frame, center, 5, (0, 255, 120), -1, cv2.LINE_AA)
        cv2.circle(frame, center, 9, (0, 0, 0), 1, cv2.LINE_AA)


def save_calibration(gaze_points, screen_points, coefficients, loo_mean, loo_errors):
    payload = {
        "type": "experimental_gaze_calibration",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "camera_index": CAMERA_INDEX,
        "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "mapping": "affine_iris_ratio_to_preview_coordinates",
        "coefficients": coefficients.tolist(),
        "gaze_samples_median": gaze_points,
        "target_coordinates_normalized": screen_points,
        "leave_one_out_mean_error_normalized": loo_mean,
        "leave_one_out_errors_normalized": loo_errors,
        "limitations": [
            "Development calibration only; not a clinical accuracy result.",
            "Coordinates refer to the calibration preview window, not the OS desktop.",
            "Head pose, camera placement, lighting, glasses, and individual eye anatomy affect accuracy.",
            "No patient identifier or raw video is stored.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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


def main():
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print("[INFO] One camera stream | experimental 9-point gaze calibration")
    print("[INFO] No OS cursor, no clicks, no network calls, no patient data.")
    print("[READY] Press SPACE in the camera window to start; Q to quit.", flush=True)

    cap = open_camera()
    holistic_api = mp.solutions.holistic
    state = "intro"
    target_index = 0
    target_started = 0.0
    target_samples = []
    target_retry = 0
    gaze_points = []
    screen_points = [(x, y) for x, y, _ in TARGETS]
    coefficients = None
    loo_mean = None
    loo_errors = []
    fps = 0.0
    smoothed_gaze = None
    last_valid_gaze = None
    status_message = "Press SPACE to begin 9-point calibration"

    try:
        with holistic_api.Holistic(
            model_complexity=0,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while True:
                frame_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    print("[CAMERA ERROR] Failed to read frame.", flush=True)
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                rgb.flags.writeable = True

                face_detected = result.face_landmarks is not None
                raw_gaze = estimate_gaze(result.face_landmarks) if face_detected else None
                ear = eye_openness(result.face_landmarks) if face_detected else None
                gaze_valid = raw_gaze is not None and (ear is None or ear >= 0.13)

                if gaze_valid:
                    if smoothed_gaze is None:
                        smoothed_gaze = raw_gaze
                    else:
                        alpha = 0.28
                        smoothed_gaze = (
                            (1 - alpha) * smoothed_gaze[0] + alpha * raw_gaze[0],
                            (1 - alpha) * smoothed_gaze[1] + alpha * raw_gaze[1],
                        )
                    last_valid_gaze = smoothed_gaze
                else:
                    # Do not reuse stale gaze coordinates after a blink or tracking loss.
                    smoothed_gaze = None
                    last_valid_gaze = None

                if face_detected:
                    draw_iris(frame, result.face_landmarks)

                now = time.perf_counter()
                if state == "calibrating":
                    elapsed = now - target_started
                    target_x, target_y, target_name = TARGETS[target_index]
                    if elapsed >= SETTLE_SECONDS and gaze_valid and raw_gaze is not None:
                        target_samples.append(raw_gaze)

                    if elapsed >= CAPTURE_SECONDS and len(target_samples) >= MIN_SAMPLES:
                        median = np.median(np.asarray(target_samples, dtype=np.float64), axis=0)
                        gaze_points.append((float(median[0]), float(median[1])))
                        print(f"[POINT {target_index + 1}/9] {target_name}: samples={len(target_samples)} median={median.round(4).tolist()}", flush=True)
                        target_index += 1
                        target_samples = []
                        target_retry = 0
                        target_started = now + 0.45
                        if target_index >= len(TARGETS):
                            coefficients = fit_mapper(gaze_points, screen_points)
                            loo_mean, loo_errors = leave_one_out_error(gaze_points, screen_points)
                            save_calibration(gaze_points, screen_points, coefficients, loo_mean, loo_errors)
                            state = "tracking"
                            status_message = "Calibration saved. Move eyes to move preview cursor. R = recalibrate"
                            print(f"[CALIBRATION COMPLETE] LOO mean error={loo_mean:.4f} normalized | saved: {OUTPUT_PATH}", flush=True)
                    elif elapsed >= MAX_CAPTURE_SECONDS and len(target_samples) < MIN_SAMPLES:
                        target_retry += 1
                        if target_retry > MAX_RETRIES:
                            state = "failed"
                            status_message = f"Not enough stable samples at {target_name}. Press R to retry."
                            print(f"[CALIBRATION FAILED] Insufficient samples at {target_name}.", flush=True)
                        else:
                            target_samples = []
                            target_started = now
                            status_message = f"Hold your gaze on {target_name}; retry {target_retry}/{MAX_RETRIES}"

                h, w = frame.shape[:2]
                # Status strip is kept clear of the target locations.
                cv2.rectangle(frame, (0, 0), (w, 78), (22, 25, 32), -1)
                if state == "intro":
                    draw_text(frame, "LifeLink | Gaze calibration test | TEST ONLY", 25, 0.58, (255, 255, 255), 2)
                    draw_text(frame, "Keep your head still. Look at each dot as it appears.", 50, 0.47)
                    draw_text(frame, "Press SPACE to start 9 points | R = restart | Q = quit", 70, 0.42, (100, 220, 255))
                elif state == "calibrating":
                    target_x, target_y, target_name = TARGETS[target_index]
                    if now < target_started:
                        status_message = "Next target..."
                    else:
                        elapsed = now - target_started
                        if elapsed < SETTLE_SECONDS:
                            status_message = f"Look at {target_name} and hold still..."
                        else:
                            status_message = f"Recording {target_name}: {len(target_samples)}/{MIN_SAMPLES} stable samples"
                    draw_text(frame, f"Gaze calibration | Point {target_index + 1}/9: {target_name}", 25, 0.55, (255, 255, 255), 2)
                    draw_text(frame, status_message, 53, 0.46, (100, 230, 255))
                    draw_text(frame, "Keep head still; move eyes to the target", 72, 0.40)
                    draw_target(frame, (target_x, target_y), target_name)
                    # Progress bar for the current point.
                    progress = min(1.0, len(target_samples) / MIN_SAMPLES)
                    cv2.rectangle(frame, (12, h - 18), (w - 12, h - 10), (70, 70, 70), -1)
                    cv2.rectangle(frame, (12, h - 18), (12 + int((w - 24) * progress), h - 10), (0, 210, 160), -1)
                elif state == "tracking" and coefficients is not None:
                    draw_text(frame, "Gaze calibration | PREVIEW CURSOR | TEST ONLY", 25, 0.55, (255, 255, 255), 2)
                    draw_text(frame, "Move eyes to move the preview cursor. R = recalibrate | Q = quit", 52, 0.43, (100, 230, 255))
                    error_px = loo_mean * math.hypot(w, h) if loo_mean is not None else 0.0
                    quality = "GOOD" if loo_mean is not None and loo_mean <= 0.08 else "FAIR" if loo_mean is not None and loo_mean <= 0.14 else "WEAK"
                    draw_text(frame, f"LOO prototype error: {error_px:.0f}px | {quality} (not clinical accuracy)", 72, 0.40, (170, 240, 180) if quality == "GOOD" else (100, 220, 255))
                    if last_valid_gaze is not None:
                        sx, sy = predict_screen(last_valid_gaze, coefficients)
                        cx, cy = int(sx * w), int(sy * h)
                        cv2.circle(frame, (cx, cy), 18, (20, 20, 20), 3, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 12, (0, 220, 255), 3, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 130), -1, cv2.LINE_AA)
                        cv2.putText(frame, f"Preview X={sx:.2f} Y={sy:.2f}", (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 170), 1, cv2.LINE_AA)
                    else:
                        draw_text(frame, "Face / iris temporarily unavailable", h - 18, 0.48, (0, 120, 255), 2)
                elif state == "failed":
                    draw_text(frame, "Gaze calibration could not collect enough stable samples", 25, 0.50, (255, 255, 255), 2)
                    draw_text(frame, status_message, 53, 0.45, (100, 220, 255))
                    draw_text(frame, "Press R to restart | Q to quit", 72, 0.43)
                elif state == "ready_to_start":
                    draw_text(frame, "Ready | Press SPACE to start", 30, 0.58, (255, 255, 255), 2)

                # Small live diagnostics, independent of the calibration state.
                face_status = "FACE OK" if face_detected else "FACE LOST"
                iris_status = "IRIS OK" if raw_gaze is not None else "IRIS LOST"
                cv2.putText(frame, f"{face_status} | {iris_status} | FPS {fps:.1f}", (w - 300, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 230, 230), 1, cv2.LINE_AA)
                cv2.imshow("LifeLink Gaze Calibration Test", frame)

                frame_time = time.perf_counter() - frame_start
                instant_fps = 1.0 / max(frame_time, 1e-6)
                fps = instant_fps if fps == 0 else 0.90 * fps + 0.10 * instant_fps

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    state = "intro"
                    target_index = 0
                    target_started = 0.0
                    target_samples = []
                    target_retry = 0
                    gaze_points = []
                    coefficients = None
                    loo_mean = None
                    loo_errors = []
                    last_valid_gaze = None
                    status_message = "Press SPACE to begin 9-point calibration"
                    print("[RESET] Calibration state cleared. Press SPACE to start.", flush=True)
                if key == 32 and state in ("intro", "failed", "ready_to_start"):
                    state = "calibrating"
                    target_index = 0
                    target_started = time.perf_counter()
                    target_samples = []
                    target_retry = 0
                    gaze_points = []
                    coefficients = None
                    loo_mean = None
                    loo_errors = []
                    status_message = "Look at the first target"
                    print("[START] 9-point calibration started.", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
