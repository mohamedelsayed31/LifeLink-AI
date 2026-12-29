"""LifeLink multimodal camera smoke test.

Single webcam stream for hand, pose/arm, face landmarks, iris-based gaze cues,
and optional YOLO object detection. Test only: no network calls, no commands,
and no patient data are saved.

Run with the existing .venv_yolo environment:
    & ".\\.venv_yolo\\Scripts\\python.exe" .\\unified_multimodal_test.py

Keys: Q / ESC = quit.
"""
from __future__ import annotations

from pathlib import Path
import math
import time

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "yolo26n.pt"
CAMERA_INDEX = 0
YOLO_EVERY = 4
ALLOWED_OBJECTS = {
    "bottle", "cup", "cell phone", "remote", "book", "mouse",
    "keyboard", "sports ball", "spoon", "fork", "bowl", "banana",
    "apple", "orange",
}

# Iris centers available when Holistic(refine_face_landmarks=True) is enabled.
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473


def distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def ratio_between(value: float, edge_a: float, edge_b: float) -> float | None:
    span = abs(edge_b - edge_a)
    if span < 1e-6:
        return None
    low = min(edge_a, edge_b)
    return max(0.0, min(1.0, (value - low) / span))


def estimate_gaze(face_landmarks):
    """Return coarse eye-relative gaze coordinates, not calibrated screen gaze."""
    points = face_landmarks.landmark
    if len(points) <= RIGHT_IRIS_CENTER:
        return None

    # Each tuple: iris center, eye corners, upper lid, lower lid.
    eye_specs = (
        (LEFT_IRIS_CENTER, 33, 133, 159, 145),
        (RIGHT_IRIS_CENTER, 362, 263, 386, 374),
    )
    x_values, y_values = [], []
    for iris_i, corner_a, corner_b, upper_i, lower_i in eye_specs:
        iris = points[iris_i]
        x_value = ratio_between(iris.x, points[corner_a].x, points[corner_b].x)
        y_value = ratio_between(iris.y, points[upper_i].y, points[lower_i].y)
        if x_value is not None:
            x_values.append(x_value)
        if y_value is not None:
            y_values.append(y_value)

    if not x_values or not y_values:
        return None
    return sum(x_values) / len(x_values), sum(y_values) / len(y_values)


def gaze_label(gaze_xy):
    if gaze_xy is None:
        return "IRIS NOT AVAILABLE"
    gx, gy = gaze_xy
    # Screen-relative directions. Individual calibration is required later.
    horizontal = "SCREEN LEFT" if gx < 0.40 else "SCREEN RIGHT" if gx > 0.60 else "CENTER"
    vertical = "UP" if gy < 0.35 else "DOWN" if gy > 0.65 else "CENTER"
    if horizontal == "CENTER" and vertical == "CENTER":
        return "CENTER"
    return f"{vertical} / {horizontal}" if vertical != "CENTER" else horizontal


def facial_cues(face_landmarks):
    """Measure visible facial movement only; do not infer a person's emotion."""
    p = face_landmarks.landmark
    if len(p) < 478:
        return None

    # Eye aspect ratio (EAR): a rough eye-openness cue.
    left_ear = (distance(p[160], p[144]) + distance(p[158], p[153])) / max(2 * distance(p[33], p[133]), 1e-6)
    right_ear = (distance(p[385], p[380]) + distance(p[387], p[373])) / max(2 * distance(p[362], p[263]), 1e-6)
    ear = (left_ear + right_ear) / 2.0

    # Mouth opening normalized by mouth width.
    mouth_width = max(distance(p[61], p[291]), 1e-6)
    mouth_open_ratio = distance(p[13], p[14]) / mouth_width
    return ear, mouth_open_ratio


def draw_face_cues(frame, face_landmarks, gaze_xy, cues):
    h, w = frame.shape[:2]
    points = face_landmarks.landmark

    # Draw the eye corners and iris centers so the user can visually verify tracking.
    if len(points) <= RIGHT_IRIS_CENTER:
        return
    eye_specs = (
        (LEFT_IRIS_CENTER, 33, 133),
        (RIGHT_IRIS_CENTER, 362, 263),
    )
    for iris_i, corner_a, corner_b in eye_specs:
        iris = points[iris_i]
        center = (int(iris.x * w), int(iris.y * h))
        a = (int(points[corner_a].x * w), int(points[corner_a].y * h))
        b = (int(points[corner_b].x * w), int(points[corner_b].y * h))
        cv2.line(frame, a, b, (80, 220, 255), 2)
        cv2.circle(frame, center, 5, (0, 255, 120), -1)
        cv2.circle(frame, center, 9, (0, 0, 0), 1)

    # Face bounding rectangle from the detected face landmarks.
    xs = [pt.x for pt in points if 0.0 <= pt.x <= 1.0]
    ys = [pt.y for pt in points if 0.0 <= pt.y <= 1.0]
    if xs and ys:
        x1, x2 = int(min(xs) * w), int(max(xs) * w)
        y1, y2 = int(min(ys) * h), int(max(ys) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 120, 255), 1)
        cv2.putText(frame, "FACE + IRIS", (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 170, 255), 1, cv2.LINE_AA)

    if gaze_xy is not None:
        gx, gy = gaze_xy
        cv2.putText(frame, f"Gaze ratios: X={gx:.2f} Y={gy:.2f}", (10, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 170), 2, cv2.LINE_AA)
    if cues is not None:
        ear, mouth_ratio = cues
        cv2.putText(frame, f"Eye openness EAR={ear:.2f} | Mouth opening={mouth_ratio:.2f}", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 230, 130), 1, cv2.LINE_AA)


def load_yolo_if_available():
    if not MODEL_PATH.is_file():
        print(f"[YOLO SKIPPED] Model not found: {MODEL_PATH}")
        return None
    try:
        from ultralytics import YOLO
        print(f"[YOLO] Loading local model: {MODEL_PATH.name}")
        return YOLO(str(MODEL_PATH))
    except Exception as exc:
        print(f"[YOLO SKIPPED] Could not load model: {exc}")
        return None


def main():
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print("[INFO] One camera stream | Hand + Arm + Face + Iris | Q to exit")
    print("[INFO] Gaze is an uncalibrated screen-relative estimate; no selection is triggered.")
    print("[INFO] Facial outputs are movement measurements, not emotion/clinical judgments.")

    model = load_yolo_if_available()
    holistic_api = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera unavailable. Close any other camera application and retry.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    objects = []
    last_log = 0.0
    fps = 0.0
    smooth_gaze = None

    try:
        with holistic_api.Holistic(
            model_complexity=0,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            print("[READY] Face / iris / hands / arms tracking started.", flush=True)
            while True:
                frame_start = time.perf_counter()
                okay, frame = cap.read()
                if not okay:
                    print("[CAMERA ERROR] Failed to read a frame.", flush=True)
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                rgb.flags.writeable = True

                if model is not None and frame_count % YOLO_EVERY == 0:
                    try:
                        prediction = model.predict(frame, imgsz=416, conf=0.35, device="cpu", verbose=False)[0]
                        objects = []
                        for box in prediction.boxes:
                            name = prediction.names[int(box.cls[0].item())]
                            if name in ALLOWED_OBJECTS:
                                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                                confidence = float(box.conf[0].item())
                                objects.append((name, confidence, x1, y1, x2, y2))
                    except Exception as exc:
                        print(f"[YOLO WARNING] {exc}", flush=True)
                        model = None
                        objects = []

                h, w = frame.shape[:2]
                left_hand = result.left_hand_landmarks is not None
                right_hand = result.right_hand_landmarks is not None

                # Draw arm landmarks from Holistic pose output.
                arms = []
                if result.pose_landmarks is not None:
                    pose = result.pose_landmarks.landmark
                    for label, indices in (("L", (11, 13, 15)), ("R", (12, 14, 16))):
                        joints = [pose[i] for i in indices]
                        if all(j.visibility >= 0.5 and 0 <= j.x <= 1 and 0 <= j.y <= 1 for j in joints):
                            arms.append(label)
                            xy = [(int(j.x * w), int(j.y * h)) for j in joints]
                            for a, b in zip(xy, xy[1:]):
                                cv2.line(frame, a, b, (255, 180, 0), 3)
                            for point, label_text in zip(xy, ("S", "E", "W")):
                                cv2.circle(frame, point, 5, (255, 180, 0), -1)
                                cv2.putText(frame, label_text, (point[0] + 7, point[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)

                for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
                    if hand is not None:
                        drawing.draw_landmarks(frame, hand, holistic_api.HAND_CONNECTIONS)

                face_detected = result.face_landmarks is not None
                gaze_xy = None
                cues = None
                if face_detected:
                    raw_gaze = estimate_gaze(result.face_landmarks)
                    if raw_gaze is not None:
                        if smooth_gaze is None:
                            smooth_gaze = raw_gaze
                        else:
                            alpha = 0.30
                            smooth_gaze = (
                                (1 - alpha) * smooth_gaze[0] + alpha * raw_gaze[0],
                                (1 - alpha) * smooth_gaze[1] + alpha * raw_gaze[1],
                            )
                        gaze_xy = smooth_gaze
                    cues = facial_cues(result.face_landmarks)
                    draw_face_cues(frame, result.face_landmarks, gaze_xy, cues)
                else:
                    smooth_gaze = None

                for name, confidence, x1, y1, x2, y2 in objects:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    cv2.putText(frame, f"{name} {confidence:.2f}", (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1)

                face_status = "DETECTED" if face_detected else "NOT DETECTED"
                iris_status = "READY" if gaze_xy is not None else "WAITING"
                gaze_status = gaze_label(gaze_xy)
                hand_arm_status = f"Hands L={left_hand} R={right_hand} | Arms={','.join(arms) or 'none'}"
                object_status = "Objects: " + (", ".join(sorted({obj[0] for obj in objects})) or "none")

                cv2.rectangle(frame, (0, 0), (w, 118), (24, 24, 24), -1)
                header_lines = (
                    "LifeLink | MULTIMODAL CAMERA TEST | ONE STREAM",
                    hand_arm_status,
                    f"Face: {face_status} | Iris: {iris_status} | Gaze: {gaze_status}",
                    object_status,
                    f"FPS: {fps:.1f} | Q: exit | TEST ONLY - no commands / no saving",
                )
                for y, text in zip((20, 42, 64, 86, 108), header_lines):
                    cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.imshow("LifeLink | Multimodal Camera Test", frame)
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - frame_start, 1e-6)
                fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
                if now - last_log >= 2.0:
                    cue_text = "n/a" if cues is None else f"EAR={cues[0]:.2f}, mouth={cues[1]:.2f}"
                    print(
                        f"Hands L={left_hand} R={right_hand} | Arms={','.join(arms) or 'none'} | "
                        f"Face={face_status} | Iris={iris_status} | Gaze={gaze_status} | "
                        f"Facial cues={cue_text} | {object_status} | FPS={fps:.1f}",
                        flush=True,
                    )
                    last_log = now

                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                frame_count += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("[STOPPED] Camera released.", flush=True)


if __name__ == "__main__":
    main()
