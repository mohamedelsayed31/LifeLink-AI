"""LifeLink Gaze A/B Diagnostic V2.

Fixes in V2:
- Unwraps Euler head-pose angles before calculating ranges/std (prevents false ~360-degree jumps).
- Separates Phase B cursor drift from short-term jitter.
- Confirms camera occlusion only after consecutive missing-face frames.
- Measures reacquisition only after a confirmed tracking loss and stable return.

Reads gaze_calibration_test_v2.json; never modifies it.
One camera stream. No OS cursor, clicks, dwell selection, network, or patient data.

Run:
    & ".\\.venv_yolo\\Scripts\\python.exe" .\\gaze_ab_diagnostic_test_v2.py

Keys:
    SPACE = start / continue guided phases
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
OUTPUT_PATH = ROOT / "gaze_ab_diagnostic_test_v2.json"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW = "LifeLink Gaze A-B Diagnostic V2 - TEST ONLY"

TARGETS_A = [
    (0.30, 0.22, "TOP-LEFT"),
    (0.70, 0.22, "TOP-RIGHT"),
    (0.50, 0.50, "CENTER"),
    (0.30, 0.78, "BOTTOM-LEFT"),
    (0.70, 0.78, "BOTTOM-RIGHT"),
]
CENTER_TARGET = (0.50, 0.50, "CENTER")

SETTLE_SECONDS = 0.8
FIXATION_SECONDS = 3.5
MIN_SAMPLES = 30
HEAD_TEST_SECONDS = 12.0
OCCLUSION_MIN_SECONDS = 2.0
OCCLUSION_TIMEOUT_SECONDS = 5.0
REACQUIRE_TIMEOUT_SECONDS = 5.0
MISSING_FACE_CONFIRM_FRAMES = 8
STABLE_RETURN_FRAMES = 5
SMOOTH_ALPHA = 0.18
EYE_OPENNESS_MIN = 0.13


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
    """Approximate yaw/pitch/roll from six FaceMesh landmarks."""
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


def load_model():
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
        raise ValueError("Unexpected calibration model dimensions.")
    scale[scale < 1e-4] = 1e-4
    return data, {"mean": mean, "scale": scale, "coeff": coeff}


def predict(features, model):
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


def pixel_points(points, width, height):
    arr = np.asarray(points, dtype=np.float64).copy()
    arr[:, 0] *= width
    arr[:, 1] *= height
    return arr


def jitter_metrics(points, width, height):
    if len(points) < 2:
        return None
    arr = pixel_points(points, width, height)
    center = np.median(arr, axis=0)
    radial = np.linalg.norm(arr - center, axis=1)
    return {
        "rms_jitter_px": float(np.sqrt(np.mean(radial ** 2))),
        "p95_radius_px": float(np.percentile(radial, 95)),
        "median_xy_px": center.tolist(),
    }


def target_error_metrics(points, target, width, height):
    """Absolute cursor error relative to expected target, not jitter around median."""
    if len(points) < 2:
        return None
    arr = pixel_points(points, width, height)
    expected = np.asarray([target[0] * width, target[1] * height], dtype=np.float64)
    errors = np.linalg.norm(arr - expected, axis=1)
    median_point = np.median(arr, axis=0)
    return {
        "rms_error_from_target_px": float(np.sqrt(np.mean(errors ** 2))),
        "median_error_from_target_px": float(np.median(errors)),
        "p95_error_from_target_px": float(np.percentile(errors, 95)),
        "median_cursor_xy_px": median_point.tolist(),
        "expected_target_xy_px": expected.tolist(),
    }


def unwrapped_pose_array(poses):
    """Unwrap each Euler-angle series in radians before converting back to degrees."""
    if len(poses) < 2:
        return None
    values = np.asarray(poses, dtype=np.float64)
    radians = np.deg2rad(values)
    continuous = np.unwrap(radians, axis=0)
    return np.rad2deg(continuous)


def pose_metrics(poses):
    continuous = unwrapped_pose_array(poses)
    if continuous is None:
        return None
    names = ("yaw", "pitch", "roll")
    output = {}
    for i, name in enumerate(names):
        output[f"{name}_range_deg"] = float(np.ptp(continuous[:, i]))
        output[f"{name}_std_deg"] = float(np.std(continuous[:, i]))
    return output


def phase_summary(name, raw, smooth, poses, width, height, target=None):
    summary = {
        "phase": name,
        "valid_samples": len(raw),
        "raw_jitter": jitter_metrics(raw, width, height),
        "smoothed_jitter": jitter_metrics(smooth, width, height),
        "head_pose_unwrapped": pose_metrics(poses),
    }
    if target is not None:
        summary["raw_target_error"] = target_error_metrics(raw, target, width, height)
        summary["smoothed_target_error"] = target_error_metrics(smooth, target, width, height)
    return summary


def draw_text(frame, text, y, scale=0.46, color=(245, 245, 245), thickness=1):
    cv2.putText(frame, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_target(frame, target, label):
    h, w = frame.shape[:2]
    x, y = int(target[0] * w), int(target[1] * h)
    color = (0, 220, 255)
    cv2.circle(frame, (x, y), 25, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 17, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)
    cv2.line(frame, (x - 34, y), (x + 34, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 34), (x, y + 34), color, 1, cv2.LINE_AA)
    cv2.putText(frame, label, (max(8, x - 82), min(h - 10, y + 48)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def draw_cursor(frame, pos):
    h, w = frame.shape[:2]
    x = int(np.clip(pos[0], 0, 1) * (w - 1))
    y = int(np.clip(pos[1], 0, 1) * (h - 1))
    cv2.circle(frame, (x, y), 15, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 10, (0, 255, 120), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 3, (0, 255, 120), -1, cv2.LINE_AA)


def make_report(calibration, result_a, result_b, occlusion, fps_values):
    a_values = [t["smoothed_jitter"]["rms_jitter_px"] for t in result_a["targets"]]
    a_mean = float(np.mean(a_values)) if a_values else None
    b_jitter = result_b["smoothed_jitter"]["rms_jitter_px"] if result_b.get("smoothed_jitter") else None
    b_drift = result_b["smoothed_target_error"]["rms_error_from_target_px"] if result_b.get("smoothed_target_error") else None
    report = {
        "type": "experimental_gaze_ab_diagnostic_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_source": CALIBRATION_PATH.name,
        "calibration_quality": calibration.get("quality"),
        "camera_index": CAMERA_INDEX,
        "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "smoothing_alpha": SMOOTH_ALPHA,
        "phase_a_eye_only": {
            "targets": result_a["targets"],
            "mean_smoothed_jitter_rms_px": a_mean,
            "mean_raw_jitter_rms_px": float(np.mean([
                t["raw_jitter"]["rms_jitter_px"] for t in result_a["targets"]
            ])),
        },
        "phase_b_head_movement": result_b,
        "phase_c_camera_occlusion": occlusion,
        "comparison": {
            "phase_a_mean_fixation_jitter_px": a_mean,
            "phase_b_smoothed_jitter_px": b_jitter,
            "phase_b_smoothed_drift_from_center_px": b_drift,
            "note": "Phase B drift from the fixed center target is distinct from short-term jitter.",
        },
        "average_fps_approx": float(np.mean(fps_values)) if fps_values else None,
        "limitations": [
            "Development diagnostic only; not a clinical accuracy result.",
            "Head pose uses approximate PnP geometry and unwrapped Euler angles.",
            "Phase B requires the user to maintain eye gaze on the center target while moving the head slowly.",
            "Occlusion is confirmed only after consecutive frames with no detected face.",
            "No OS cursor, clicks, dwell selection, patient identifier, or raw video is used.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    calibration, model = load_model()
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print("[INFO] Calibration:", CALIBRATION_PATH.name,
          "| quality:", calibration.get("quality"))
    print("[INFO] A = eyes only | B = head movement while holding center gaze.")
    print("[INFO] C = confirmed camera-lens occlusion and stable reacquisition.")
    print("[INFO] No OS cursor, click, dwell, network, or patient data.")
    print("[READY] Press SPACE in camera window to begin; Q to quit.", flush=True)

    cap = open_camera()
    state = "intro"
    target_index = 0
    phase_started = 0.0

    raw_a, smooth_a, poses_a = [], [], []
    raw_b, smooth_b, poses_b = [], [], []
    result_a = None
    result_b = None

    smooth = None
    cursor_visible = False
    valid_frames = 0
    total_frames = 0
    fps = 0.0
    fps_values = []

    occlusion = {
        "attempted": False,
        "face_loss_confirmed": False,
        "cursor_hidden_after_confirmed_loss": None,
        "stable_reacquired": None,
        "time_to_first_valid_frame_seconds": None,
        "time_to_stable_reacquisition_seconds": None,
        "missing_face_frames_required": MISSING_FACE_CONFIRM_FRAMES,
    }
    occlusion_started = None
    face_missing_streak = 0
    first_valid_after_loss = None
    loss_confirmed_time = None
    stable_valid_streak = 0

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
                pose = estimate_head_pose(face, w, h) if face_detected else None
                pred = predict(features, model) if valid else None

                total_frames += 1
                if valid:
                    valid_frames += 1
                    cursor_visible = True
                    if smooth is None:
                        smooth = pred.copy()
                    else:
                        smooth = SMOOTH_ALPHA * pred + (1.0 - SMOOTH_ALPHA) * smooth
                else:
                    cursor_visible = False
                    smooth = None

                now = time.perf_counter()

                if state == "phase_a":
                    elapsed = now - phase_started
                    if elapsed >= SETTLE_SECONDS and valid and pred is not None:
                        raw_a.append(pred.copy())
                        smooth_a.append(smooth.copy())
                        if pose is not None:
                            poses_a.append(pose.copy())

                    if elapsed >= SETTLE_SECONDS + FIXATION_SECONDS:
                        if len(raw_a) < MIN_SAMPLES:
                            state = "failed"
                            print(f"[PHASE A FAILED] {TARGETS_A[target_index][2]}: "
                                  f"only {len(raw_a)} valid samples.", flush=True)
                        else:
                            row = phase_summary(
                                TARGETS_A[target_index][2],
                                raw_a, smooth_a, poses_a, w, h, target=TARGETS_A[target_index][:2]
                            )
                            result_a["targets"].append(row)
                            print(
                                f"[A {target_index + 1}/5] {row['phase']}: "
                                f"raw={row['raw_jitter']['rms_jitter_px']:.1f}px "
                                f"smooth={row['smoothed_jitter']['rms_jitter_px']:.1f}px "
                                f"pose={row['head_pose_unwrapped']}",
                                flush=True,
                            )
                            target_index += 1
                            raw_a, smooth_a, poses_a = [], [], []
                            smooth = None
                            if target_index >= len(TARGETS_A):
                                result_a["mean_smoothed_jitter_rms_px"] = float(np.mean([
                                    t["smoothed_jitter"]["rms_jitter_px"]
                                    for t in result_a["targets"]
                                ]))
                                result_a["mean_raw_jitter_rms_px"] = float(np.mean([
                                    t["raw_jitter"]["rms_jitter_px"]
                                    for t in result_a["targets"]
                                ]))
                                state = "phase_b_prompt"
                                print("[PHASE A COMPLETE] Press SPACE for Phase B.", flush=True)
                            else:
                                phase_started = now

                elif state == "phase_b":
                    elapsed = now - phase_started
                    if valid and pred is not None:
                        raw_b.append(pred.copy())
                        smooth_b.append(smooth.copy())
                        if pose is not None:
                            poses_b.append(pose.copy())

                    if elapsed >= HEAD_TEST_SECONDS:
                        if len(raw_b) < MIN_SAMPLES:
                            state = "failed"
                            print("[PHASE B FAILED] Insufficient valid eye samples.", flush=True)
                        else:
                            result_b = phase_summary(
                                "B-HEAD-MOVEMENT",
                                raw_b, smooth_b, poses_b, w, h
                            )
                            result_b["raw_target_error"] = target_error_metrics(
                                raw_b, CENTER_TARGET, w, h
                            )
                            result_b["smoothed_target_error"] = target_error_metrics(
                                smooth_b, CENTER_TARGET, w, h
                            )
                            print(
                                f"[B COMPLETE] jitter="
                                f"{result_b['smoothed_jitter']['rms_jitter_px']:.1f}px "
                                f"drift="
                                f"{result_b['smoothed_target_error']['rms_error_from_target_px']:.1f}px "
                                f"pose={result_b['head_pose_unwrapped']}",
                                flush=True,
                            )
                            state = "phase_c_prompt"
                            print("[PHASE B COMPLETE] Press SPACE for lens occlusion test.", flush=True)

                elif state == "phase_c_cover":
                    if face_detected:
                        face_missing_streak = 0
                    else:
                        face_missing_streak += 1

                    elapsed = now - occlusion_started
                    if (
                        elapsed >= OCCLUSION_MIN_SECONDS
                        and face_missing_streak >= MISSING_FACE_CONFIRM_FRAMES
                    ):
                        occlusion["face_loss_confirmed"] = True
                        occlusion["cursor_hidden_after_confirmed_loss"] = not cursor_visible
                        occlusion["loss_confirmed_at_seconds"] = round(elapsed, 3)
                        loss_confirmed_time = now
                        state = "phase_c_restore"
                        first_valid_after_loss = None
                        stable_valid_streak = 0
                        print(
                            f"[C] Face loss confirmed after {elapsed:.2f}s "
                            f"({face_missing_streak} missing-face frames). Uncover lens.",
                            flush=True,
                        )
                    elif elapsed >= OCCLUSION_TIMEOUT_SECONDS:
                        occlusion["face_loss_confirmed"] = False
                        occlusion["cursor_hidden_after_confirmed_loss"] = None
                        occlusion["stable_reacquired"] = None
                        state = "complete"
                        print(
                            "[C FAILED] Face tracking did not disappear. "
                            "Lens may not have been fully covered; no reacquisition time recorded.",
                            flush=True,
                        )

                elif state == "phase_c_restore":
                    if valid:
                        stable_valid_streak += 1
                        if first_valid_after_loss is None:
                            first_valid_after_loss = now
                            occlusion["time_to_first_valid_frame_seconds"] = round(
                                now - loss_confirmed_time, 3
                            )
                        if stable_valid_streak >= STABLE_RETURN_FRAMES:
                            occlusion["stable_reacquired"] = True
                            occlusion["time_to_stable_reacquisition_seconds"] = round(
                                now - loss_confirmed_time, 3
                            )
                            state = "complete"
                            print(
                                "[C COMPLETE] Stable tracking restored in "
                                f"{occlusion['time_to_stable_reacquisition_seconds']}s.",
                                flush=True,
                            )
                    else:
                        stable_valid_streak = 0

                    if state == "phase_c_restore" and now - loss_confirmed_time > REACQUIRE_TIMEOUT_SECONDS:
                        occlusion["stable_reacquired"] = False
                        state = "complete"
                        print("[C FAILED] Stable tracking did not return within 5 seconds.", flush=True)

                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 84), (18, 22, 30), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

                if state == "intro":
                    draw_text(frame, "LifeLink | Gaze A/B Diagnostic V2 | TEST ONLY", 25, 0.54, (255, 255, 255), 2)
                    draw_text(frame, "A: keep head still; look at five targets with your eyes.", 50, 0.41)
                    draw_text(frame, "B: keep eyes on CENTER while moving head slowly.", 72, 0.41)
                elif state == "phase_a":
                    target = TARGETS_A[target_index]
                    elapsed = now - phase_started
                    status = "Look at target; keep head still." if elapsed < SETTLE_SECONDS else f"Recording {len(raw_a)} samples"
                    draw_text(frame, f"PHASE A | {target_index + 1}/5: {target[2]}", 25, 0.55, (255, 255, 255), 2)
                    draw_text(frame, status, 51, 0.42, (100, 230, 255))
                    draw_text(frame, "Move eyes only; keep head comfortably still.", 73, 0.39)
                    draw_target(frame, target[:2], target[2])
                elif state == "phase_b_prompt":
                    draw_text(frame, "PHASE A COMPLETE", 27, 0.60, (255, 255, 255), 2)
                    draw_text(frame, "Keep looking at CENTER while moving your head slowly.", 54, 0.42)
                    draw_text(frame, "Left-right, then up-down during the 12-second test.", 75, 0.39)
                elif state == "phase_b":
                    draw_text(frame, "PHASE B | NATURAL HEAD MOVEMENT", 27, 0.54, (255, 255, 255), 2)
                    draw_text(frame, "Keep your eyes on the yellow CENTER target.", 54, 0.42, (100, 230, 255))
                    draw_text(frame, f"Recording {len(raw_b)} samples / {HEAD_TEST_SECONDS:.0f}s", 75, 0.39)
                    draw_target(frame, CENTER_TARGET[:2], CENTER_TARGET[2])
                elif state == "phase_c_prompt":
                    draw_text(frame, "PHASE B COMPLETE", 27, 0.60, (255, 255, 255), 2)
                    draw_text(frame, "Cover the camera lens completely with an opaque card.", 54, 0.42)
                    draw_text(frame, "Press SPACE; keep lens covered until prompted to uncover.", 75, 0.39)
                elif state == "phase_c_cover":
                    draw_text(frame, "PHASE C | CONFIRMING TRACKING LOSS", 27, 0.52, (255, 255, 255), 2)
                    draw_text(frame, f"Keep lens fully covered. Missing-face frames: {face_missing_streak}/{MISSING_FACE_CONFIRM_FRAMES}", 54, 0.40, (100, 230, 255))
                    draw_text(frame, "If not confirmed in 5 seconds, test will be marked invalid.", 75, 0.38)
                elif state == "phase_c_restore":
                    draw_text(frame, "PHASE C | STABLE REACQUISITION", 27, 0.54, (255, 255, 255), 2)
                    draw_text(frame, "Uncover lens and look at the center target.", 54, 0.42, (100, 230, 255))
                    draw_text(frame, f"Stable valid frames: {stable_valid_streak}/{STABLE_RETURN_FRAMES}", 75, 0.39)
                elif state == "complete":
                    draw_text(frame, "A/B DIAGNOSTIC COMPLETE", 27, 0.58, (255, 255, 255), 2)
                    draw_text(frame, "Report: gaze_ab_diagnostic_test_v2.json", 54, 0.42)
                    draw_text(frame, "Press Q to exit.", 75, 0.39, (100, 220, 255))
                elif state == "failed":
                    draw_text(frame, "TEST INCOMPLETE", 27, 0.60, (0, 100, 255), 2)
                    draw_text(frame, "Press R to restart or Q to exit.", 54, 0.42)

                if cursor_visible and smooth is not None:
                    draw_cursor(frame, smooth)
                else:
                    draw_text(frame, "GAZE LOST - CURSOR HIDDEN", h - 48, 0.44, (0, 100, 255), 2)

                face_text = "FACE OK" if face_detected else "FACE LOST"
                eye_text = "EYES OK" if valid else "EYES LOST / BLINK"
                cv2.putText(
                    frame, f"{face_text} | {eye_text} | FPS {fps:.1f}",
                    (12, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39,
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
                    target_index = 0
                    phase_started = 0.0
                    raw_a, smooth_a, poses_a = [], [], []
                    raw_b, smooth_b, poses_b = [], [], []
                    result_a = None
                    result_b = None
                    smooth = None
                    cursor_visible = False
                    valid_frames = total_frames = 0
                    fps_values = []
                    occlusion = {
                        "attempted": False,
                        "face_loss_confirmed": False,
                        "cursor_hidden_after_confirmed_loss": None,
                        "stable_reacquired": None,
                        "time_to_first_valid_frame_seconds": None,
                        "time_to_stable_reacquisition_seconds": None,
                        "missing_face_frames_required": MISSING_FACE_CONFIRM_FRAMES,
                    }
                    face_missing_streak = stable_valid_streak = 0
                    first_valid_after_loss = None
                    loss_confirmed_time = None
                    print("[RESET] Press SPACE to start again.", flush=True)
                elif key == 32 and state == "intro":
                    state = "phase_a"
                    target_index = 0
                    phase_started = time.perf_counter()
                    raw_a, smooth_a, poses_a = [], [], []
                    result_a = {"targets": []}
                    smooth = None
                    print("[START] Phase A: eye-only fixation.", flush=True)
                elif key == 32 and state == "phase_b_prompt":
                    state = "phase_b"
                    phase_started = time.perf_counter()
                    raw_b, smooth_b, poses_b = [], [], []
                    smooth = None
                    print("[START] Phase B: hold center gaze while moving head slowly.", flush=True)
                elif key == 32 and state == "phase_c_prompt":
                    state = "phase_c_cover"
                    occlusion["attempted"] = True
                    occlusion_started = time.perf_counter()
                    face_missing_streak = 0
                    smooth = None
                    print("[C START] Cover the camera lens completely with an opaque card.", flush=True)

        if result_a is not None and result_b is not None:
            make_report(calibration, result_a, result_b, occlusion, fps_values)
            print(
                f"[SUMMARY] A mean smoothed fixation jitter="
                f"{result_a['mean_smoothed_jitter_rms_px']:.2f}px",
                flush=True,
            )
            if result_b.get("smoothed_jitter"):
                print(
                    f"[SUMMARY] B smoothed jitter="
                    f"{result_b['smoothed_jitter']['rms_jitter_px']:.2f}px",
                    flush=True,
                )
                print(
                    f"[SUMMARY] B smoothed drift from center="
                    f"{result_b['smoothed_target_error']['rms_error_from_target_px']:.2f}px",
                    flush=True,
                )
            print(
                f"[SUMMARY] C face_loss_confirmed={occlusion['face_loss_confirmed']} "
                f"stable_reacquired={occlusion['stable_reacquired']}",
                flush=True,
            )
            print(f"[SAVED] {OUTPUT_PATH}", flush=True)
        else:
            print("[INFO] A and B must both finish before a report is saved.", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
