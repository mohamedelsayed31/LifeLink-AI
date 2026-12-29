"""LifeLink camera mode chooser — step 1 (local camera-only prototype).

One webcam, two visual zones: LEFT=object, RIGHT=hand.
After a stable 2-second detection, reports the selected mode and exits.
It DOES NOT launch old gesture scripts, send network commands, or navigate React yet.

Use the existing YOLO virtual environment with MediaPipe 0.10.21 installed:
  python -m pip install mediapipe==0.10.21
  python -u camera_controller.py

Input: Q quits. R restarts selection.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "yolo26n.pt"
CAMERA_INDEX = 0
HOLD_SECONDS = 2.0
OBJECT_CONFIDENCE = 0.55
# Limit to familiar portable objects; exclude classes known to mislabel a hand.
SUPPORTED_OBJECTS = {"cell phone", "remote", "bottle", "cup"}


@dataclass
class SelectionGate:
    candidate: str | None = None
    since: float = 0.0
    chosen: str | None = None

    def update(self, detected: str | None, now: float) -> tuple[str | None, float]:
        if self.chosen:
            return self.chosen, 1.0
        if detected is None:
            self.candidate = None
            self.since = 0.0
            return None, 0.0
        if detected != self.candidate:
            self.candidate = detected
            self.since = now
        elapsed = now - self.since
        if elapsed >= HOLD_SECONDS:
            self.chosen = detected
            return self.chosen, 1.0
        return None, max(0.0, min(elapsed / HOLD_SECONDS, 1.0))


def intersects_hand(box: tuple[int, int, int, int], hand_boxes: list[tuple[int, int, int, int]]) -> bool:
    """Reject a YOLO object if most of its box is the detected hand itself."""
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    for a, b, c, d in hand_boxes:
        intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
        if intersection / area > 0.65:
            return True
    return False


def main() -> None:
    try:
        import cv2
        import mediapipe as mp
        from ultralytics import YOLO
    except ImportError as error:
        print("[DEPENDENCY MISSING]", error)
        print("Install MediaPipe in .venv_yolo: .\\.venv_yolo\\Scripts\\python.exe -m pip install mediapipe==0.10.21")
        return

    if not MODEL_PATH.exists():
        print(f"[MODEL MISSING] {MODEL_PATH}")
        print("Keep your original yolo26n.pt in the same folder as this script.")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[CAMERA ERROR] Close any MediaPipe/YOLO window and try again.")
        return

    model = None
    gate = SelectionGate()
    last_object = None
    frame_number = 0
    print("LifeLink Camera Controller | LEFT: OBJECT | RIGHT: HAND")
    print("Hold in your zone for 2 seconds | Q=quit, R=retry")
    print("This step tests MODE SELECTION ONLY. React/auto-launch is not connected yet.")

    try:
        model = YOLO(str(MODEL_PATH))
        with mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.60,
            min_tracking_confidence=0.55,
        ) as hands:
            while True:
                okay, frame = cap.read()
                if not okay:
                    print("[CAMERA ERROR] Could not read webcam frame.")
                    break
                frame = cv2.flip(frame, 1)  # Display zones match mirrored preview.
                height, width = frame.shape[:2]
                clean_frame = frame.copy()
                rgb = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                hand_result = hands.process(rgb)

                detected_hand_right = False
                hand_boxes = []
                for landmarks in hand_result.multi_hand_landmarks or []:
                    xs = [point.x for point in landmarks.landmark]
                    ys = [point.y for point in landmarks.landmark]
                    x1, x2 = max(0, int(min(xs) * width)), min(width, int(max(xs) * width))
                    y1, y2 = max(0, int(min(ys) * height)), min(height, int(max(ys) * height))
                    hand_boxes.append((x1, y1, x2, y2))
                    palm_x = sum(landmarks.landmark[i].x for i in (0, 5, 9, 13, 17)) / 5
                    if palm_x >= 0.58:
                        detected_hand_right = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 225, 145), 2)

                frame_number += 1
                if frame_number % 5 == 1:
                    last_object = None
                    result = model.predict(clean_frame, imgsz=320, conf=OBJECT_CONFIDENCE, device="cpu", verbose=False)[0]
                    best_score = 0.0
                    for detection in result.boxes:
                        label = result.names[int(detection.cls[0].item())]
                        if label not in SUPPORTED_OBJECTS:
                            continue
                        score = float(detection.conf[0].item())
                        bounds = tuple(int(v) for v in detection.xyxy[0].tolist())
                        x1, y1, x2, y2 = bounds
                        cx = (x1 + x2) / (2 * width)
                        area_fraction = ((x2 - x1) * (y2 - y1)) / (width * height)
                        if cx >= 0.42 or not (0.002 <= area_fraction <= 0.25):
                            continue
                        if intersects_hand(bounds, hand_boxes):
                            continue
                        if score > best_score:
                            best_score = score
                            last_object = (label, bounds)

                object_left = last_object is not None
                if object_left:
                    label, (x1, y1, x2, y2) = last_object
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 175, 60), 3)
                    cv2.putText(frame, label, (x1, max(90, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 175, 60), 2)

                # Ambiguous simultaneous candidates never choose a mode.
                detected = None
                if detected_hand_right and not object_left:
                    detected = "HAND"
                elif object_left and not detected_hand_right:
                    detected = "OBJECT"

                chosen, progress = gate.update(detected, time.monotonic())
                middle = width // 2
                cv2.line(frame, (middle, 0), (middle, height), (255, 255, 255), 2)
                cv2.rectangle(frame, (8, 55), (middle - 8, height - 10), (255, 175, 60), 2)
                cv2.rectangle(frame, (middle + 8, 55), (width - 8, height - 10), (80, 225, 145), 2)
                cv2.rectangle(frame, (0, 0), (width, 52), (23, 45, 62), -1)
                cv2.putText(frame, "OBJECT ZONE  <---", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 215, 140), 2)
                cv2.putText(frame, "--->  HAND ZONE", (middle + 15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (160, 255, 185), 2)
                message = "Hold for 2 seconds" if detected is None else f"Detecting {detected} ... {int(progress * 100)}%"
                if detected_hand_right and object_left:
                    message = "Both zones active - please choose ONE"
                cv2.rectangle(frame, (0, height - 50), (width, height), (23, 45, 62), -1)
                cv2.putText(frame, message, (20, height - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (255, 255, 255), 2)
                cv2.imshow("LifeLink | Choose Control Method", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("[CANCELLED] No mode selected.")
                    return
                if key == ord("r"):
                    gate = SelectionGate()
                    print("[RESET] Select a control method again.")
                if chosen:
                    print(f"[CONTROL METHOD SELECTED] {chosen}", flush=True)
                    print("[MODE SELECTION PASSED] Camera is released; React integration is NEXT step.", flush=True)
                    return
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
