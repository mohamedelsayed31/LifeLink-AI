import cv2
import json
import time
import mediapipe as mp
from pathlib import Path

# First LifeLink gesture: NEXT
LABEL = "NEXT"
OUTPUT = Path("gesture_samples/NEXT_01.json")
RECORD_SECONDS = 2.5

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

countdown_until = None
record_start = None
points = []

try:
    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            hand = (
                results.right_hand_landmarks
                or results.left_hand_landmarks
            )

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_holistic.HAND_CONNECTIONS,
            )

            mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS,
            )

            now = time.monotonic()
            status = "SPACE = Start | Q = Exit"

            if countdown_until is not None:
                remaining = countdown_until - now

                if remaining > 0:
                    status = f"Get ready: {remaining:.1f}s"
                else:
                    countdown_until = None
                    record_start = now
                    points = []

            if record_start is not None:
                status = "RECORDING NEXT - Move RIGHT"

                if hand is not None:
                    fingertip = hand.landmark[9]

                    points.append({
                        "x": round(fingertip.x, 5),
                        "y": round(fingertip.y, 5),
                        "stroke_id": 1,
                    })

                if now - record_start >= RECORD_SECONDS:
                    record_start = None

                    if len(points) < 12:
                        print("Too few hand landmarks. Retry.")

                    else:
                        movement = (
                            points[-1]["x"] - points[0]["x"]
                        )

                        if movement < 0.10:
                            print(
                                "Move your hand farther "
                                "to the RIGHT. Retry."
                            )
                        else:
                            OUTPUT.parent.mkdir(
                                parents=True,
                                exist_ok=True
                            )

                            data = {
                                "label": LABEL,
                                "source": "MediaPipe Holistic",
                                "landmark": "right_index_tip",
                                "points": points,
                            }

                            OUTPUT.write_text(
                                json.dumps(data, indent=2),
                                encoding="utf-8",
                            )

                            print("SAVED:", OUTPUT)
                            print("POINTS:", len(points))
                            print("MOVEMENT:", round(movement, 3))
                            break

            cv2.putText(
                frame,
                status,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

            cv2.imshow(
                "LifeLink Gesture Recorder",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if (
                key == 32
                and countdown_until is None
                and record_start is None
            ):
                countdown_until = (
                    time.monotonic() + 2
                )
                print("Starting in 2 seconds...")

finally:
    cap.release()
    cv2.destroyAllWindows()