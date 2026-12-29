"""LifeLink Adaptive Gaze Smoothing Comparison Test.

Compares:
  1) Raw gaze prediction
  2) Fixed EMA
  3) Velocity-adaptive EMA
  4) One Euro filter

Uses the existing gaze_calibration_test_v2.json as read-only input.
Does NOT modify calibration or integrate anything into LifeLink.

Test phases:
  A) Five-point fixation: compare residual cursor jitter.
  B) Guided target sweep: compare response lag relative to the raw gaze signal.
  C) Summary: compare jitter, estimated lag, FPS, and prediction saturation.

No OS cursor, clicks, dwell selection, network, raw video, or patient identifiers.

Run:
  & ".\\.venv_yolo\\Scripts\\python.exe" .\\adaptive_gaze_smoothing_test.py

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
OUTPUT_PATH = ROOT / "adaptive_gaze_smoothing_test.json"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
WINDOW = "LifeLink | Adaptive Gaze Smoothing Test"

TARGETS = [
    (0.28, 0.22, "TOP-LEFT"),
    (0.72, 0.22, "TOP-RIGHT"),
    (0.50, 0.50, "CENTER"),
    (0.28, 0.78, "BOTTOM-LEFT"),
    (0.72, 0.78, "BOTTOM-RIGHT"),
]
SWEEP_TARGETS = [
    (0.50, 0.50, "CENTER"),
    (0.28, 0.22, "TOP-LEFT"),
    (0.72, 0.22, "TOP-RIGHT"),
    (0.72, 0.78, "BOTTOM-RIGHT"),
    (0.28, 0.78, "BOTTOM-LEFT"),
    (0.50, 0.50, "CENTER"),
]

SETTLE_SECONDS = 0.65
FIXATION_RECORD_SECONDS = 3.0
MIN_FIXATION_SAMPLES = 30
SWEEP_STEP_SECONDS = 1.8
SWEEP_SETTLE_SECONDS = 0.25
SWEEP_RECORD_SECONDS = 1.55
MIN_SWEEP_SAMPLES = 25
EYE_OPENNESS_MIN = 0.13

FIXED_EMA_ALPHA = 0.20
ADAPTIVE_ALPHA_MIN = 0.08
ADAPTIVE_ALPHA_MAX = 0.65
ADAPTIVE_SPEED_KNEE = 0.45  # normalized screen units per second

ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.08
ONE_EURO_D_CUTOFF = 1.0

FILTER_NAMES = ("raw", "fixed_ema", "adaptive_ema", "one_euro")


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
        raise ValueError("Unexpected calibration model dimensions.")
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


def alpha_for_cutoff(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuro2D:
    def __init__(self, min_cutoff=ONE_EURO_MIN_CUTOFF,
                 beta=ONE_EURO_BETA, d_cutoff=ONE_EURO_D_CUTOFF):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = np.zeros(2, dtype=np.float64)
        self.t_prev = None

    def reset(self):
        self.x_prev = None
        self.dx_prev = np.zeros(2, dtype=np.float64)
        self.t_prev = None

    def update(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.t_prev = float(t)
            return x.copy()

        dt = max(float(t) - self.t_prev, 1e-4)
        dx = (x - self.x_prev) / dt
        a_d = alpha_for_cutoff(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = np.asarray([alpha_for_cutoff(c, dt) for c in cutoff])
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev

        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat.copy()
        self.t_prev = float(t)
        return x_hat


class FilterBank:
    def __init__(self):
        self.fixed = None
        self.adaptive = None
        self.one_euro = OneEuro2D()
        self.previous_raw = None
        self.previous_time = None
        self.values = {name: [] for name in FILTER_NAMES}
        self.times = []
        self.alphas = []

    def reset(self):
        self.__init__()

    def update(self, raw, t):
        raw = np.asarray(raw, dtype=np.float64)
        if self.previous_raw is None:
            dt = 1.0 / 30.0
            speed = 0.0
            self.fixed = raw.copy()
            self.adaptive = raw.copy()
        else:
            dt = max(float(t) - self.previous_time, 1e-4)
            speed = float(np.linalg.norm(raw - self.previous_raw) / dt)
            self.fixed = (
                FIXED_EMA_ALPHA * raw
                + (1.0 - FIXED_EMA_ALPHA) * self.fixed
            )
            ratio = speed / (speed + ADAPTIVE_SPEED_KNEE)
            adaptive_alpha = (
                ADAPTIVE_ALPHA_MIN
                + (ADAPTIVE_ALPHA_MAX - ADAPTIVE_ALPHA_MIN) * ratio
            )
            self.adaptive = (
                adaptive_alpha * raw
                + (1.0 - adaptive_alpha) * self.adaptive
            )
        if self.previous_raw is None:
            adaptive_alpha = ADAPTIVE_ALPHA_MIN
        one_euro = self.one_euro.update(raw, t)

        outputs = {
            "raw": raw.copy(),
            "fixed_ema": self.fixed.copy(),
            "adaptive_ema": self.adaptive.copy(),
            "one_euro": one_euro.copy(),
        }
        for name, value in outputs.items():
            self.values[name].append(value.copy())
        self.times.append(float(t))
        self.alphas.append(float(adaptive_alpha))
        self.previous_raw = raw.copy()
        self.previous_time = float(t)
        return outputs, speed, adaptive_alpha


def to_pixels(points):
    arr = np.asarray(points, dtype=np.float64)
    return arr * np.asarray([FRAME_WIDTH, FRAME_HEIGHT], dtype=np.float64)


def jitter_metrics(points):
    if len(points) < 2:
        return None
    px = to_pixels(points)
    center = np.median(px, axis=0)
    radial = np.linalg.norm(px - center, axis=1)
    return {
        "rms_jitter_px": float(np.sqrt(np.mean(radial ** 2))),
        "p95_radius_px": float(np.percentile(radial, 95)),
        "median_xy_px": center.tolist(),
    }


def estimate_lag_frames(raw_points, filtered_points, max_lag=20):
    """Estimate filter delay relative to raw gaze using speed-signal correlation."""
    if len(raw_points) < 20 or len(filtered_points) != len(raw_points):
        return None
    raw = np.asarray(raw_points, dtype=np.float64)
    filt = np.asarray(filtered_points, dtype=np.float64)
    raw_speed = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    filt_speed = np.linalg.norm(np.diff(filt, axis=0), axis=1)

    raw_speed -= np.mean(raw_speed)
    filt_speed -= np.mean(filt_speed)
    if np.std(raw_speed) < 1e-7 or np.std(filt_speed) < 1e-7:
        return None

    best_lag = 0
    best_corr = -2.0
    max_lag = min(max_lag, len(raw_speed) // 3)
    for lag in range(max_lag + 1):
        if lag == 0:
            a, b = raw_speed, filt_speed
        else:
            a, b = raw_speed[:-lag], filt_speed[lag:]
        if len(a) < 5 or np.std(a) < 1e-7 or np.std(b) < 1e-7:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        if np.isfinite(corr) and corr > best_corr:
            best_corr = corr
            best_lag = lag
    return {
        "estimated_lag_frames": int(best_lag),
        "speed_correlation": float(best_corr),
    }


def draw_text(frame, text, y, scale=0.43, color=(245, 245, 245), thickness=1):
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_target(frame, target):
    h, w = frame.shape[:2]
    x, y = int(target[0] * w), int(target[1] * h)
    color = (0, 220, 255)
    cv2.circle(frame, (x, y), 22, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 15, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)
    cv2.line(frame, (x - 30, y), (x + 30, y), color, 1, cv2.LINE_AA)
    cv2.line(frame, (x, y - 30), (x, y + 30), color, 1, cv2.LINE_AA)


def draw_cursor(frame, pos, color, label):
    h, w = frame.shape[:2]
    x = int(np.clip(pos[0], 0, 1) * (w - 1))
    y = int(np.clip(pos[1], 0, 1) * (h - 1))
    cv2.circle(frame, (x, y), 7, color, 2, cv2.LINE_AA)
    cv2.putText(frame, label, (min(w - 70, x + 8), max(14, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)


def summarize_fixations(fixation_results):
    result = {}
    for name in FILTER_NAMES:
        metrics = [
            item["filters"][name]["rms_jitter_px"]
            for item in fixation_results
            if item["filters"].get(name) is not None
        ]
        result[name] = {
            "mean_fixation_jitter_px": float(np.mean(metrics)) if metrics else None,
            "per_target_jitter_px": metrics,
        }
    return result


def summarize_sweep(sweep_bank, frame_times):
    result = {}
    raw_points = sweep_bank.values["raw"]
    times = np.asarray(frame_times, dtype=np.float64)
    median_dt = float(np.median(np.diff(times))) if len(times) > 2 else None
    fps = (1.0 / median_dt) if median_dt and median_dt > 0 else None

    for name in FILTER_NAMES:
        if name == "raw":
            result[name] = {
                "estimated_lag_frames": 0,
                "estimated_lag_ms": 0.0,
                "speed_correlation": 1.0,
            }
            continue
        lag = estimate_lag_frames(raw_points, sweep_bank.values[name])
        if lag is None:
            result[name] = None
        else:
            lag_ms = lag["estimated_lag_frames"] * 1000.0 / fps if fps else None
            result[name] = {
                **lag,
                "estimated_lag_ms": float(lag_ms) if lag_ms is not None else None,
            }
    return result


def build_report(calibration, fixation_results, sweep_bank, sweep_times,
                 saturation_count, prediction_count, fps_values):
    fixation_summary = summarize_fixations(fixation_results)
    sweep_summary = summarize_sweep(sweep_bank, sweep_times)

    baseline = fixation_summary["raw"]["mean_fixation_jitter_px"]
    recommendations = {}
    for name in ("fixed_ema", "adaptive_ema", "one_euro"):
        value = fixation_summary[name]["mean_fixation_jitter_px"]
        lag = sweep_summary[name]["estimated_lag_ms"] if sweep_summary[name] else None
        improvement = (
            (baseline - value) / baseline * 100.0
            if baseline and value is not None else None
        )
        recommendations[name] = {
            "jitter_reduction_vs_raw_percent": improvement,
            "estimated_lag_ms": lag,
        }

    report = {
        "type": "experimental_adaptive_gaze_smoothing_test_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_calibration": CALIBRATION_PATH.name,
        "source_calibration_quality": calibration.get("quality"),
        "camera_index": CAMERA_INDEX,
        "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "phase_a_fixation_results": fixation_results,
        "phase_a_mean_jitter": fixation_summary,
        "phase_b_sweep_lag": sweep_summary,
        "filter_parameters": {
            "fixed_ema_alpha": FIXED_EMA_ALPHA,
            "adaptive_ema_alpha_min": ADAPTIVE_ALPHA_MIN,
            "adaptive_ema_alpha_max": ADAPTIVE_ALPHA_MAX,
            "adaptive_speed_knee_normalized_per_second": ADAPTIVE_SPEED_KNEE,
            "one_euro_min_cutoff": ONE_EURO_MIN_CUTOFF,
            "one_euro_beta": ONE_EURO_BETA,
            "one_euro_derivative_cutoff": ONE_EURO_D_CUTOFF,
        },
        "comparison": recommendations,
        "prediction_saturation": {
            "clipped_axis_samples": int(saturation_count),
            "total_axis_samples": int(prediction_count * 2),
            "clipped_axis_ratio": (
                float(saturation_count / (prediction_count * 2))
                if prediction_count else None
            ),
            "note": "Saturation is recorded as a calibration/mapping warning, not a filter failure.",
        },
        "average_fps_approx": float(np.mean(fps_values)) if fps_values else None,
        "limitations": [
            "This compares temporal smoothing only; it does not improve absolute gaze calibration.",
            "Sweep lag is estimated relative to the raw gaze signal, not clinical ground truth.",
            "Screen-edge clipping can affect results and is reported separately.",
            "Development test only; no OS cursor, click, dwell, network, raw video, or patient identifier.",
            "No filter is automatically selected or integrated.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    calibration, model = load_gaze_model()
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print(f"[INFO] Calibration: {CALIBRATION_PATH.name} | quality={calibration.get('quality')}")
    print("[INFO] Comparing Raw vs Fixed EMA vs Adaptive EMA vs One Euro.")
    print("[INFO] Phase A: five fixation points. Phase B: follow a moving target.")
    print("[INFO] No OS cursor, clicks, dwell, network, raw video, or patient data.")
    print("[READY] Press SPACE in camera window to start; Q to quit.", flush=True)

    cap = open_camera()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except cv2.error:
        pass

    state = "intro"
    fixation_index = 0
    phase_started = 0.0
    fixation_bank = FilterBank()
    fixation_samples = {name: [] for name in FILTER_NAMES}
    fixation_results = []

    sweep_index = 0
    sweep_bank = FilterBank()
    sweep_times = []
    sweep_phase_started = 0.0

    saturation_count = 0
    prediction_count = 0
    fps = 0.0
    fps_values = []
    report_saved = False
    last_outputs = None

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
                raw = predict_gaze(features, model) if valid else None
                now = time.perf_counter()

                if raw is not None:
                    prediction_count += 1
                    saturation_count += int(np.sum(
                        (raw <= 0.001) | (raw >= 0.999)
                    ))

                if state == "fixation":
                    elapsed = now - phase_started
                    if raw is not None:
                        outputs, speed, alpha = fixation_bank.update(raw, now)
                        last_outputs = outputs
                        if elapsed >= SETTLE_SECONDS:
                            for name in FILTER_NAMES:
                                fixation_samples[name].append(outputs[name].copy())

                    if elapsed >= SETTLE_SECONDS + FIXATION_RECORD_SECONDS:
                        if len(fixation_samples["raw"]) < MIN_FIXATION_SAMPLES:
                            state = "failed"
                            print(
                                f"[FAILED] {TARGETS[fixation_index][2]}: "
                                f"only {len(fixation_samples['raw'])} valid samples.",
                                flush=True,
                            )
                        else:
                            metrics = {
                                name: jitter_metrics(fixation_samples[name])
                                for name in FILTER_NAMES
                            }
                            fixation_results.append({
                                "target": TARGETS[fixation_index][2],
                                "valid_samples": len(fixation_samples["raw"]),
                                "filters": metrics,
                            })
                            print(
                                f"[FIXATION {fixation_index + 1}/5] "
                                f"{TARGETS[fixation_index][2]}: "
                                + " | ".join(
                                    f"{name}={metrics[name]['rms_jitter_px']:.1f}px"
                                    for name in FILTER_NAMES
                                ),
                                flush=True,
                            )
                            fixation_index += 1
                            fixation_bank.reset()
                            fixation_samples = {name: [] for name in FILTER_NAMES}
                            last_outputs = None
                            if fixation_index >= len(TARGETS):
                                state = "sweep_prompt"
                                print("[PHASE A COMPLETE] Press SPACE for moving-target sweep.", flush=True)
                            else:
                                phase_started = now

                elif state == "sweep":
                    elapsed = now - sweep_phase_started
                    if raw is not None:
                        outputs, speed, alpha = sweep_bank.update(raw, now)
                        last_outputs = outputs
                        sweep_times.append(now)
                    if elapsed >= SWEEP_STEP_SECONDS:
                        print(
                            f"[SWEEP {sweep_index + 1}/{len(SWEEP_TARGETS)}] "
                            f"{SWEEP_TARGETS[sweep_index][2]} complete.",
                            flush=True,
                        )
                        sweep_index += 1
                        if sweep_index >= len(SWEEP_TARGETS):
                            state = "complete"
                            report = build_report(
                                calibration, fixation_results, sweep_bank,
                                sweep_times, saturation_count, prediction_count,
                                fps_values
                            )
                            report_saved = True
                            print("[PHASE B COMPLETE]", flush=True)
                            for name, values in report["comparison"].items():
                                print(
                                    f"[FILTER] {name}: "
                                    f"jitter reduction={values['jitter_reduction_vs_raw_percent']}% "
                                    f"estimated lag={values['estimated_lag_ms']}ms",
                                    flush=True,
                                )
                            print(
                                "[SUMMARY] saturation ratio="
                                f"{report['prediction_saturation']['clipped_axis_ratio']}",
                                flush=True,
                            )
                            print(f"[SAVED] {OUTPUT_PATH}", flush=True)
                        else:
                            sweep_phase_started = now

                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 110), (18, 22, 30), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

                if state == "intro":
                    draw_text(frame, "LifeLink | Adaptive Gaze Smoothing | TEST ONLY", 25, 0.52, (255, 255, 255), 2)
                    draw_text(frame, "A: look at five fixed targets and hold your gaze.", 51, 0.41)
                    draw_text(frame, "B: follow the moving target with your eyes.", 75, 0.41)
                    draw_text(frame, "We compare four filters; no clicks or OS cursor.", 98, 0.39, (100, 220, 255))
                elif state == "fixation":
                    target = TARGETS[fixation_index]
                    elapsed = now - phase_started
                    status = "Settle your gaze..." if elapsed < SETTLE_SECONDS else f"Recording {len(fixation_samples['raw'])} samples"
                    draw_text(frame, f"PHASE A | FIXATION {fixation_index + 1}/5 | {target[2]}", 25, 0.50, (255, 255, 255), 2)
                    draw_text(frame, status, 52, 0.41, (100, 230, 255))
                    draw_text(frame, "Look at the yellow target and keep your head comfortable.", 76, 0.38)
                    draw_text(frame, "RAW red | Fixed blue | Adaptive green | One Euro magenta", 99, 0.35)
                    draw_target(frame, target)
                elif state == "sweep_prompt":
                    draw_text(frame, "PHASE A COMPLETE", 27, 0.60, (255, 255, 255), 2)
                    draw_text(frame, "Next, follow the yellow target as it jumps between positions.", 56, 0.40)
                    draw_text(frame, "Use your eyes; keep your head as still as comfortable.", 80, 0.40)
                    draw_text(frame, "Press SPACE to start the sweep.", 103, 0.40, (100, 220, 255))
                elif state == "sweep":
                    target = SWEEP_TARGETS[sweep_index]
                    elapsed = now - sweep_phase_started
                    draw_text(frame, f"PHASE B | TARGET {sweep_index + 1}/{len(SWEEP_TARGETS)} | {target[2]}", 25, 0.50, (255, 255, 255), 2)
                    draw_text(frame, "Follow the yellow target with your eyes.", 52, 0.40, (100, 230, 255))
                    draw_text(frame, f"Next target in {max(0.0, SWEEP_STEP_SECONDS - elapsed):.1f}s", 76, 0.39)
                    draw_text(frame, "RAW red | Fixed blue | Adaptive green | One Euro magenta", 99, 0.35)
                    draw_target(frame, target)
                elif state == "complete":
                    draw_text(frame, "ADAPTIVE SMOOTHING TEST COMPLETE", 27, 0.52, (255, 255, 255), 2)
                    draw_text(frame, "Report: adaptive_gaze_smoothing_test.json", 56, 0.41)
                    draw_text(frame, "Review jitter and lag together before choosing a filter.", 81, 0.38, (100, 220, 255))
                    draw_text(frame, "No filter has been integrated automatically.", 103, 0.38)
                elif state == "failed":
                    draw_text(frame, "TEST INCOMPLETE", 27, 0.60, (0, 100, 255), 2)
                    draw_text(frame, "Press R to restart or Q to exit.", 58, 0.42)

                if last_outputs is not None and valid:
                    draw_cursor(frame, last_outputs["raw"], (0, 0, 255), "RAW")
                    draw_cursor(frame, last_outputs["fixed_ema"], (255, 100, 0), "FIX")
                    draw_cursor(frame, last_outputs["adaptive_ema"], (0, 255, 0), "ADP")
                    draw_cursor(frame, last_outputs["one_euro"], (255, 0, 255), "1E")
                elif not valid:
                    draw_text(frame, "GAZE LOST - FILTER OUTPUT PAUSED", h - 42, 0.42, (0, 100, 255), 2)

                face_text = "FACE OK" if face_detected else "FACE LOST"
                eye_text = "EYES OK" if valid else "EYES LOST / BLINK"
                cv2.putText(
                    frame, f"{face_text} | {eye_text} | FPS {fps:.1f}",
                    (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37,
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
                    fixation_index = 0
                    phase_started = 0.0
                    fixation_bank.reset()
                    fixation_samples = {name: [] for name in FILTER_NAMES}
                    fixation_results = []
                    sweep_index = 0
                    sweep_bank.reset()
                    sweep_times = []
                    sweep_phase_started = 0.0
                    saturation_count = prediction_count = 0
                    fps_values = []
                    last_outputs = None
                    report_saved = False
                    print("[RESET] Press SPACE to begin again.", flush=True)
                elif key == 32 and state == "intro":
                    state = "fixation"
                    fixation_index = 0
                    phase_started = time.perf_counter()
                    fixation_bank.reset()
                    fixation_samples = {name: [] for name in FILTER_NAMES}
                    fixation_results = []
                    sweep_index = 0
                    sweep_bank.reset()
                    sweep_times = []
                    saturation_count = prediction_count = 0
                    fps_values = []
                    print("[START] Phase A: five fixation targets.", flush=True)
                elif key == 32 and state == "sweep_prompt":
                    state = "sweep"
                    sweep_index = 0
                    sweep_phase_started = time.perf_counter()
                    sweep_bank.reset()
                    sweep_times = []
                    last_outputs = None
                    print("[START] Phase B: follow the moving target.", flush=True)

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not report_saved:
        print("[INFO] Complete both phases to save the comparison report.", flush=True)
    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
