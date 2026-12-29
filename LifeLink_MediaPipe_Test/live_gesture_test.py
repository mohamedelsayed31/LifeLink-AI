
import cv2
import json
import time
import mediapipe as mp

from pathlib import Path
from dollarpy import Point, Template, Recognizer


# ============================================
# LIFELINK - LIVE GESTURE RECOGNITION
# MediaPipe + DollarPy
# ============================================

FOLDER = Path(__file__).resolve().parent / "gesture_samples"

GESTURES = [
    "NEXT",
    "PREVIOUS",
    "CONFIRM",
    "BACK",
]

MIN_SCORE = 0.40
MIN_MOVEMENT = 0.15
MAX_JUMP = 0.22
MIN_POINTS = 25

RECORD_SECONDS = 1.4


# ============================================
# LOAD TRAINING TEMPLATES
# ============================================

def load_training():

    templates = []
    landmark_names = set()

    for gesture in GESTURES:

        path = FOLDER / f"{gesture}_01.json"

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        landmark_names.add(
            data.get("landmark")
        )

        points = [
            Point(
                float(p["x"]),
                float(p["y"]),
                int(p.get("stroke_id", 1)),
            )
            for p in data["points"]
        ]

        templates.append(
            Template(gesture, points)
        )
        

    if len(landmark_names) != 1:
        raise ValueError(
            "Training samples use different landmarks."
        )

    landmark_name = landmark_names.pop()

    if landmark_name == "middle_mcp":
        landmark_index = 9

    elif landmark_name == "right_index_tip":
        landmark_index = 8

    else:
        raise ValueError(
            f"Unsupported landmark: {landmark_name}"
        )

    return Recognizer(templates), landmark_index


recognizer, landmark_index = load_training()


# ============================================
# CLASSIFY GESTURE
# ============================================

def classify(raw):

    if len(raw) < MIN_POINTS:
        return "UNKNOWN", None, 0.0, 0.0, 0.0, 0.0

    points = [
        Point(p["x"], p["y"], 1)
        for p in raw
    ]

    template, score = recognizer.recognize(points)

    dx = raw[-1]["x"] - raw[0]["x"]
    dy = raw[-1]["y"] - raw[0]["y"]

    jumps = [
        max(
            abs(b["x"] - a["x"]),
            abs(b["y"] - a["y"]),
        )
        for a, b in zip(raw, raw[1:])
    ]

    max_jump = max(jumps, default=0.0)

    detected = "UNKNOWN"

    # Reject unreliable gestures
    if (
        template is None
        or score < MIN_SCORE
        or max_jump > MAX_JUMP
    ):
        detected = "UNKNOWN"

    # Horizontal movement
    elif (
        abs(dx) > abs(dy) * 1.25
        and template in {"NEXT", "PREVIOUS"}
    ):

        if dx >= MIN_MOVEMENT:
            detected = "NEXT"

        elif dx <= -MIN_MOVEMENT:
            detected = "PREVIOUS"

    # Vertical movement
    elif (
        abs(dy) > abs(dx) * 1.25
        and template in {"CONFIRM", "BACK"}
    ):

        if dy <= -MIN_MOVEMENT:
            detected = "CONFIRM"

        elif dy >= MIN_MOVEMENT:
            detected = "BACK"

    return (
        detected,
        template,
        score,
        dx,
        dy,
        max_jump,
    )


# ============================================
# MEDIAPIPE CAMERA SETUP
# ============================================

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Camera not found"
    )


# ============================================
# RECORDING STATE
# ============================================

countdown_until = None
record_start = None

recorded_points = []

last_result = "READY"

print("LifeLink Live Gesture Recognition")
print("SPACE: Record Gesture")
print("Q: Quit")
print("No commands will be sent to LifeLink.")


# ============================================
# MAIN CAMERA LOOP
# ============================================

try:

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        while True:

            # Read camera
            ok, frame = cap.read()

            if not ok:
                print("Cannot read camera frame")
                break

            # Mirror camera
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            rgb.flags.writeable = False

            results = holistic.process(rgb)

            # Detect one visible hand
            hand = (
                results.right_hand_landmarks
                or results.left_hand_landmarks
            )

            # Draw hand skeleton
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_holistic.HAND_CONNECTIONS,
            )

            now = time.monotonic()

            status = "SPACE: Start | Q: Quit"

            # =================================
            # COUNTDOWN
            # =================================

            if countdown_until is not None:

                remaining = countdown_until - now

                if remaining > 0:

                    status = (
                        f"GET READY: {remaining:.1f}s"
                    )

                else:

                    countdown_until = None

                    record_start = now

                    recorded_points = []

            # =================================
            # RECORD GESTURE
            # =================================

            if record_start is not None:

                status = "RECORDING GESTURE..."

                if hand is not None:

                    point = hand.landmark[
                        landmark_index
                    ]

                    recorded_points.append({
                        "x": float(point.x),
                        "y": float(point.y),
                    })

                # Finish recording
                if now - record_start >= RECORD_SECONDS:

                    record_start = None

                    (
                        detected,
                        template,
                        score,
                        dx,
                        dy,
                        jump,
                    ) = classify(recorded_points)

                    last_result = detected

                    print("\n-----------------------")

                    print(
                        "POINTS:",
                        len(recorded_points)
                    )

                    print(
                        "DOLLARPY TEMPLATE:",
                        template
                    )

                    print(
                        "SCORE:",
                        round(score, 3)
                    )

                    print(
                        "DX:",
                        round(dx, 3)
                    )

                    # Show X positions
                    if recorded_points:

                        xs = [
                            p["x"]
                            for p in recorded_points
                        ]

                        print(
                            "X START:",
                            round(xs[0], 3)
                        )

                        print(
                            "X END:",
                            round(xs[-1], 3)
                        )

                        print(
                            "X RANGE:",
                            round(
                                max(xs) - min(xs),
                                3
                            )
                        )

                    print(
                        "DY:",
                        round(dy, 3)
                    )

                    print(
                        "MAX JUMP:",
                        round(jump, 3)
                    )

                    print(
                        "DETECTED:",
                        detected
                    )

                    print("-----------------------")

            # =================================
            # DRAW CAMERA INFORMATION
            # =================================

            height, width = frame.shape[:2]

            # Reference guide lines
            for fraction in (0.25, 0.75):

                x = int(width * fraction)
                y = int(height * fraction)

                cv2.line(
                    frame,
                    (x, 0),
                    (x, height),
                    (160, 160, 160),
                    1,
                )

                cv2.line(
                    frame,
                    (0, y),
                    (width, y),
                    (160, 160, 160),
                    1,
                )

            # =================================
            # SHOW LIVE HAND COORDINATES
            # =================================

            if hand is not None:

                p = hand.landmark[
                    landmark_index
                ]

                px = int(p.x * width)
                py = int(p.y * height)

                # Yellow tracking point
                cv2.circle(
                    frame,
                    (px, py),
                    9,
                    (0, 255, 255),
                    -1,
                )

                cv2.putText(
                    frame,
                    f"Hand X: {p.x:.2f} | Y: {p.y:.2f}",
                    (15, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

            else:

                cv2.putText(
                    frame,
                    "HAND NOT DETECTED",
                    (15, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )

            # =================================
            # SHOW RECORDING STATUS
            # =================================

            cv2.putText(
                frame,
                status,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"LAST RESULT: {last_result}",
                (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            # =================================
            # DISPLAY CAMERA
            # =================================

            cv2.imshow(
                "LifeLink Live Gesture Recognition",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q"):
                break

            # Start recording
            if (
                key == 32
                and countdown_until is None
                and record_start is None
            ):

                countdown_until = now + 2

finally:

    cap.release()

    cv2.destroyAllWindows()
