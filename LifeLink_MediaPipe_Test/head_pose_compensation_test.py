"""LifeLink experimental Head Pose Compensation test.

Purpose:
- Keep the user's gaze on the fixed center target.
- Record eye-derived cursor position and head pose together.
- Learn a small experimental mapping from head-pose change to gaze drift.
- Evaluate the candidate correction on a separate validation round.

This is a TEST ONLY. It does not modify the calibration file or LifeLink app.
No OS cursor, clicks, dwell selection, network, raw video, or patient data.

Required:
    gaze_calibration_test_v2.json
    OpenCV, MediaPipe, NumPy in the existing .venv_yolo environment.

Run:
    & ".\\.venv_yolo\\Scripts\\python.exe" .\\head_pose_compensation_test.py

Keys:
    SPACE = start / continue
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
OUTPUT_PATH = ROOT / "head_pose_compensation_test.json"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW = "LifeLink | Head Pose Compensation Test"

SETTLE_SECONDS = 0.7
RECORD_SECONDS = 2.8
MIN_VALID_SAMPLES = 35
SMOOTH_ALPHA = 0.20
EYE_OPENNESS_MIN = 0.13
RIDGE_LAMBDA = 0.01

# Keep the movements small and comfortable. Keep looking at the center cross.
POSES = [
    ("NEUTRAL", "Head naturally straight; keep eyes on CENTER."),
    ("YAW_LEFT", "Turn your head slightly LEFT; keep eyes on CENTER."),
    ("YAW_RIGHT", "Turn your head slightly RIGHT; keep eyes on CENTER."),
    ("PITCH_UP", "Raise your chin slightly; keep eyes on CENTER."),
    ("PITCH_DOWN", "Lower your chin slightly; keep eyes on CENTER."),
    ("ROLL_LEFT", "Tilt your head slightly LEFT; keep eyes on CENTER."),
    ("ROLL_RIGHT", "Tilt your head slightly RIGHT; keep eyes on CENTER."),
]


def eye_ratio(iris, corner_a, corner_b, upper, lower):
    x1, x2 = float(corner_a.x), float(corner_b.x)
    ix, iy = float(iris.x), float(iris.y)
    top_y = min(float(upper.y), float(lower.y))
    bottom_y = max(float(upper.y), float(lower.y))
    left_x, right_x = min(x1, x2), max(x1, x2)
    if right_x - left_x < 1e-6 or bottom_y - top_y < 1e-6:
        return None
    return ((ix - left_x) / (right_x - left_x),
            (iy - top_y) / (bottom_y - top_y))


def eye_features(face):
    p = face.landmark
    if len(p) < 478:
        return None
    left = eye_ratio(p[468], p[33], p[133], p[159], p[145])
    right = eye_ratio(p[473], p[362], p[263], p[386], p[374])
    if left is None or right is None:
        return None
    values = np.asarray([left[0], left[1], right[0], right[1]], dtype=np.float64)
    return values if np.all(np.isfinite(values)) else None


def eye_openness(face):
    p = face.landmark

    def d(i, j):
        return math.hypot(p[i].x - p[j].x, p[i].y - p[j].y)

    left = (d(160, 144) + d(158, 153)) / max(2 * d(33, 133), 1e-6)
    right = (d(385, 380) + d(387, 373)) / max(2 * d(362, 263), 1e-6)
    return float((left + right) / 2.0)


def estimate_head_pose(face, width, height):
    """Approximate yaw, pitch and roll using FaceMesh landmarks."""
    p = face.landmark
    indices = [1, 152, 33, 263, 61, 291]
    image_points = np.asarray(
        [[p[i].x * width, p[i].y * height] for i in indices],
        dtype=np.float64,
    )
    model_points = np.asarray([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ], dtype=np.float64)
    focal = float(width)
    camera = np.asarray([
        [focal, 0.0, width / 2.0],
        [0.0, focal, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        model_points, image_points, camera, dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(rotation)[0]
    return np.asarray([angles[1], angles[0], angles[2]], dtype=np.float64)


def unwrap_pose(raw_pose, previous_raw, previous_unwrapped):
    """Continuously unwrap Euler angles to avoid artificial +/-180 jumps."""
    raw = np.asarray(raw_pose, dtype=np.float64)
    if previous_raw is None or previous_unwrapped is None:
        return raw.copy()
    delta = (raw - previous_raw + 180.0) % 360.0 - 180.0
    return previous_unwrapped + delta


def load_gaze_model():
    if not CALIBRATION_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CALIBRATION_PATH.name}. Run gaze_calibration_test_v2.py first."
        )
    data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    if data.get("type") != "experimental_gaze_calibration_v2":
        raise ValueError("Unsupported calibration file; expected V2.")
    m = data["model"]
    mean = np.asarray(m["feature_mean"], dtype=np.float64)
    scale = np.asarray(m["feature_scale"], dtype=np.float64)
    coeff = np.asarray(m["coefficients"], dtype=np.float64)
    if mean.shape != (4,) or scale.shape != (4,) or coeff.shape != (5, 2):
        raise ValueError("Unexpected V2 calibration model dimensions.")
    scale[scale < 1e-4] = 1e-4
    return data, {"mean": mean, "scale": scale, "coeff": coeff}


def predict_gaze(features, model):
    z = (np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"]
    row = np.concatenate([[1.0], z])
    return np.clip(row @ model["coeff"], 0.0, 1.0)


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable. Close other camera applications.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def median_vector(samples):
    return np.median(np.asarray(samples, dtype=np.float64), axis=0)


def pixel_distance(normalized_delta):
    delta = np.asarray(normalized_delta, dtype=np.float64)
    return float(np.linalg.norm(delta * np.asarray([FRAME_WIDTH, FRAME_HEIGHT])))


def pose_delta_degrees(pose, baseline_pose):
    """Shortest signed Euler-angle difference, robust to +/-180/360 wrapping."""
    pose = np.asarray(pose, dtype=np.float64)
    baseline = np.asarray(baseline_pose, dtype=np.float64)
    return (pose - baseline + 180.0) % 360.0 - 180.0


def fit_compensation(training_rows, baseline_pose, baseline_gaze):
    """Fit pose-delta (degrees) -> gaze-drift (normalized screen coordinates)."""
    x_rows = []
    y_rows = []
    for row in training_rows:
        pose_delta = pose_delta_degrees(row["median_head_pose_deg"], baseline_pose)
        gaze_delta = np.asarray(row["median_gaze_xy"]) - baseline_gaze
        x_rows.append(pose_delta)
        y_rows.append(gaze_delta)

    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    regularizer = RIDGE_LAMBDA * np.eye(3, dtype=np.float64)
    coefficients = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    return coefficients


def evaluate_validation(validation_rows, baseline_pose, baseline_gaze, coefficients):
    results = []
    raw_errors = []
    corrected_errors = []

    for row in validation_rows:
        pose_delta = pose_delta_degrees(row["median_head_pose_deg"], baseline_pose)
        gaze_delta = np.asarray(row["median_gaze_xy"]) - baseline_gaze
        predicted_drift = pose_delta @ coefficients
        corrected_delta = gaze_delta - predicted_drift

        raw_px = pixel_distance(gaze_delta)
        corrected_px = pixel_distance(corrected_delta)
        raw_errors.append(raw_px)
        corrected_errors.append(corrected_px)

        results.append({
            "pose": row["pose"],
            "valid_samples": row["valid_samples"],
            "head_pose_delta_deg": pose_delta.tolist(),
            "raw_drift_from_neutral_px": raw_px,
            "predicted_head_induced_drift_px": pixel_distance(predicted_drift),
            "corrected_residual_drift_px": corrected_px,
        })

    # Exclude neutral from the headline compensation score.
    non_neutral = [r for r in results if r["pose"] != "NEUTRAL"]
    raw_non_neutral = [r["raw_drift_from_neutral_px"] for r in non_neutral]
    corrected_non_neutral = [r["corrected_residual_drift_px"] for r in non_neutral]

    mean_raw = float(np.mean(raw_non_neutral)) if raw_non_neutral else None
    mean_corrected = float(np.mean(corrected_non_neutral)) if corrected_non_neutral else None
    improvement = None
    if mean_raw is not None and mean_raw > 1e-6 and mean_corrected is not None:
        improvement = float((mean_raw - mean_corrected) / mean_raw * 100.0)

    return {
        "per_pose": results,
        "mean_raw_drift_non_neutral_px": mean_raw,
        "mean_corrected_residual_non_neutral_px": mean_corrected,
        "improvement_percent": improvement,
        "candidate_improves_validation": bool(
            improvement is not None and improvement >= 10.0
        ),
    }


def draw_text(frame, text, y, scale=0.48, color=(245, 245, 245), thickness=1):
    cv2.putText(frame, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_center_target(frame):
    h, w = frame.shape[:2]
    x, y = w // 2, h // 2
    color = (0, 220, 255)
    cv2.circle(frame, (x, y), 24, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 16, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)
    cv2.line(frame, (x - 34, y), (x + 34, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 34), (x, y + 34), color, 1, cv2.LINE_AA)


def draw_cursor(frame, pos, color=(0, 255, 120), label="RAW"):
    h, w = frame.shape[:2]
    x = int(np.clip(pos[0], 0, 1) * (w - 1))
    y = int(np.clip(pos[1], 0, 1) * (h - 1))
    cv2.circle(frame, (x, y), 12, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, label, (min(w - 70, x + 12), max(15, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)


def make_segment_row(phase, pose_name, gaze_samples, pose_samples):
    if len(gaze_samples) < MIN_VALID_SAMPLES or len(pose_samples) < MIN_VALID_SAMPLES:
        return None
    return {
        "phase": phase,
        "pose": pose_name,
        "valid_samples": min(len(gaze_samples), len(pose_samples)),
        "median_gaze_xy": median_vector(gaze_samples).tolist(),
        "median_head_pose_deg": median_vector(pose_samples).tolist(),
    }


def save_report(calibration, training_rows, validation_rows, baseline_pose,
                baseline_gaze, coefficients, evaluation, fps_values):
    report = {
        "type": "experimental_head_pose_compensation_test_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_calibration": CALIBRATION_PATH.name,
        "source_calibration_quality": calibration.get("quality"),
        "camera_index": CAMERA_INDEX,
        "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "target": "Fixed center gaze; compensation measured relative to neutral-head baseline.",
        "training_segments": training_rows,
        "validation_segments": validation_rows,
        "neutral_baseline": {
            "head_pose_deg": baseline_pose.tolist(),
            "gaze_xy_normalized": baseline_gaze.tolist(),
        },
        "candidate_model": {
            "status": "EXPERIMENTAL_NOT_INTEGRATED",
            "input_order": ["yaw_delta_deg", "pitch_delta_deg", "roll_delta_deg"],
            "output_order": ["gaze_x_drift_normalized", "gaze_y_drift_normalized"],
            "coefficients_rows_yaw_pitch_roll": coefficients.tolist(),
            "ridge_lambda": RIDGE_LAMBDA,
        },
        "validation": evaluation,
        "average_fps_approx": float(np.mean(fps_values)) if fps_values else None,
        "limitations": [
            "This estimates head-induced cursor drift while the user fixates the center target.",
            "It does not repair absolute gaze calibration accuracy or screen-edge mapping.",
            "Head pose is an approximate PnP estimate from FaceMesh landmarks.",
            "A candidate is not integrated automatically; validation must be reviewed first.",
            "Development test only; not a clinical accuracy or safety validation.",
            "No OS cursor, click, dwell selection, network, raw video, or patient identifier.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    calibration, gaze_model = load_gaze_model()
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print(f"[INFO] Loaded {CALIBRATION_PATH.name} | quality={calibration.get('quality')}")
    print("[INFO] Training and validation are separate rounds.")
    print("[INFO] Keep your eyes on the center target during every head pose.")
    print("[INFO] Small, comfortable movements only; do not force your neck.")
    print("[INFO] Test only: no OS cursor, clicks, dwell, network, or patient data.")
    print("[READY] Press SPACE in camera window to start; Q to quit.", flush=True)

    cap = open_camera()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except cv2.error:
        pass

    state = "intro"
    phase = "training"
    pose_index = 0
    segment_started = 0.0
    gaze_samples = []
    pose_samples = []
    training_rows = []
    validation_rows = []
    baseline_pose = None
    baseline_gaze = None
    coefficients = None
    evaluation = None

    previous_raw_pose = None
    previous_unwrapped_pose = None
    display_smooth = None
    fps = 0.0
    fps_values = []
    report_saved = False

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
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                rgb.flags.writeable = True

                face = result.face_landmarks
                face_detected = face is not None
                features = eye_features(face) if face_detected else None
                valid = (
                    features is not None
                    and eye_openness(face) >= EYE_OPENNESS_MIN
                )
                raw_pose = estimate_head_pose(face, w, h) if face_detected else None

                if raw_pose is not None:
                    current_unwrapped = unwrap_pose(
                        raw_pose, previous_raw_pose, previous_unwrapped_pose
                    )
                    previous_raw_pose = raw_pose.copy()
                    previous_unwrapped_pose = current_unwrapped.copy()
                else:
                    current_unwrapped = None

                gaze = predict_gaze(features, gaze_model) if valid else None
                if gaze is not None:
                    display_smooth = (
                        gaze.copy() if display_smooth is None
                        else SMOOTH_ALPHA * gaze + (1.0 - SMOOTH_ALPHA) * display_smooth
                    )
                else:
                    display_smooth = None

                now = time.perf_counter()

                if state in ("training", "validation"):
                    pose_name, _ = POSES[pose_index]
                    elapsed = now - segment_started

                    if elapsed >= SETTLE_SECONDS and valid and gaze is not None and current_unwrapped is not None:
                        gaze_samples.append(gaze.copy())
                        pose_samples.append(current_unwrapped.copy())

                    if elapsed >= SETTLE_SECONDS + RECORD_SECONDS:
                        row = make_segment_row(
                            phase, pose_name, gaze_samples, pose_samples
                        )
                        if row is None:
                            state = "failed"
                            print(
                                f"[FAILED] {phase.upper()} {pose_name}: "
                                f"only {len(gaze_samples)} valid samples. "
                                "Improve lighting/face visibility and restart.",
                                flush=True,
                            )
                        else:
                            if phase == "training":
                                training_rows.append(row)
                            else:
                                validation_rows.append(row)

                            print(
                                f"[{phase.upper()} {pose_index + 1}/{len(POSES)}] "
                                f"{pose_name}: n={row['valid_samples']} "
                                f"gaze={np.round(row['median_gaze_xy'], 4).tolist()} "
                                f"pose={np.round(row['median_head_pose_deg'], 2).tolist()}",
                                flush=True,
                            )

                            pose_index += 1
                            gaze_samples, pose_samples = [], []
                            display_smooth = None

                            if pose_index >= len(POSES):
                                if phase == "training":
                                    neutral = next(r for r in training_rows if r["pose"] == "NEUTRAL")
                                    baseline_pose = np.asarray(neutral["median_head_pose_deg"], dtype=np.float64)
                                    baseline_gaze = np.asarray(neutral["median_gaze_xy"], dtype=np.float64)
                                    coefficients = fit_compensation(
                                        training_rows, baseline_pose, baseline_gaze
                                    )
                                    phase = "validation"
                                    pose_index = 0
                                    state = "validation_prompt"
                                    print("[TRAINING COMPLETE] Candidate fitted. Press SPACE for independent validation.", flush=True)
                                else:
                                    evaluation = evaluate_validation(
                                        validation_rows, baseline_pose,
                                        baseline_gaze, coefficients
                                    )
                                    state = "complete"
                                    print(
                                        "[VALIDATION COMPLETE] "
                                        f"raw={evaluation['mean_raw_drift_non_neutral_px']:.2f}px "
                                        f"corrected={evaluation['mean_corrected_residual_non_neutral_px']:.2f}px "
                                        f"improvement={evaluation['improvement_percent']:.1f}%",
                                        flush=True,
                                    )
                                    save_report(
                                        calibration, training_rows, validation_rows,
                                        baseline_pose, baseline_gaze, coefficients,
                                        evaluation, fps_values
                                    )
                                    report_saved = True
                                    print(f"[SAVED] {OUTPUT_PATH}", flush=True)
                            else:
                                segment_started = now

                # Draw status and fixed center target.
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 105), (18, 22, 30), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

                if state == "intro":
                    draw_text(frame, "LifeLink | Head Pose Compensation | TEST ONLY", 26, 0.54, (255, 255, 255), 2)
                    draw_text(frame, "Training: 7 comfortable head poses, eyes stay on CENTER.", 53, 0.41)
                    draw_text(frame, "Validation: repeat the same 7 poses; no clicks or dwell.", 77, 0.41)
                    draw_text(frame, "Press SPACE to begin.", 98, 0.40, (100, 220, 255))
                elif state in ("training", "validation"):
                    pose_name, instruction = POSES[pose_index]
                    label = "TRAINING" if phase == "training" else "VALIDATION"
                    elapsed = now - segment_started
                    if elapsed < SETTLE_SECONDS:
                        status = "Move gently into position..."
                    else:
                        status = f"Recording {len(gaze_samples)} valid samples"
                    draw_text(frame, f"{label} | {pose_index + 1}/{len(POSES)} | {pose_name}", 27, 0.54, (255, 255, 255), 2)
                    draw_text(frame, instruction, 55, 0.40, (100, 230, 255))
                    draw_text(frame, status, 79, 0.40)
                    draw_text(frame, "Do not move your eyes away from the center cross.", 100, 0.38)
                elif state == "validation_prompt":
                    draw_text(frame, "TRAINING COMPLETE", 28, 0.60, (255, 255, 255), 2)
                    draw_text(frame, "Candidate compensation model fitted from training round.", 57, 0.42)
                    draw_text(frame, "Press SPACE to run a separate validation round.", 82, 0.42, (100, 220, 255))
                elif state == "complete":
                    draw_text(frame, "HEAD POSE COMPENSATION TEST COMPLETE", 28, 0.49, (255, 255, 255), 2)
                    draw_text(frame, "Report: head_pose_compensation_test.json", 57, 0.42)
                    if evaluation:
                        draw_text(
                            frame,
                            f"Validation improvement: {evaluation['improvement_percent']:.1f}%",
                            82, 0.42, (100, 220, 255)
                        )
                    draw_text(frame, "Candidate is NOT integrated. Press Q to exit.", 103, 0.38)
                elif state == "failed":
                    draw_text(frame, "TEST INCOMPLETE", 28, 0.62, (0, 100, 255), 2)
                    draw_text(frame, "Press R to restart or Q to exit.", 58, 0.42)

                draw_center_target(frame)
                if valid and display_smooth is not None:
                    draw_cursor(frame, display_smooth)
                else:
                    draw_text(frame, "GAZE LOST - CURSOR HIDDEN", h - 45, 0.44, (0, 100, 255), 2)

                face_text = "FACE OK" if face_detected else "FACE LOST"
                eye_text = "EYES OK" if valid else "EYES LOST / BLINK"
                cv2.putText(
                    frame, f"{face_text} | {eye_text} | FPS {fps:.1f}",
                    (12, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (235, 235, 235), 1, cv2.LINE_AA
                )
                cv2.imshow(WINDOW, frame)

                dt = time.perf_counter() - tick
                instant = 1.0 / max(dt, 1e-6)
                fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
                fps_values.append(fps)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    state = "intro"
                    phase = "training"
                    pose_index = 0
                    segment_started = 0.0
                    gaze_samples, pose_samples = [], []
                    training_rows, validation_rows = [], []
                    baseline_pose = baseline_gaze = coefficients = evaluation = None
                    previous_raw_pose = previous_unwrapped_pose = None
                    display_smooth = None
                    fps_values = []
                    report_saved = False
                    print("[RESET] Press SPACE to begin again.", flush=True)
                elif key == 32 and state == "intro":
                    state = "training"
                    phase = "training"
                    pose_index = 0
                    segment_started = time.perf_counter()
                    gaze_samples, pose_samples = [], []
                    training_rows = []
                    validation_rows = []
                    previous_raw_pose = previous_unwrapped_pose = None
                    display_smooth = None
                    print("[START] Training round. Follow the on-screen head-pose prompts.", flush=True)
                elif key == 32 and state == "validation_prompt":
                    state = "validation"
                    phase = "validation"
                    pose_index = 0
                    segment_started = time.perf_counter()
                    gaze_samples, pose_samples = [], []
                    previous_raw_pose = previous_unwrapped_pose = None
                    display_smooth = None
                    print("[START] Independent validation round.", flush=True)

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not report_saved:
        print("[INFO] Full training and validation are required to save the report.", flush=True)
    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
