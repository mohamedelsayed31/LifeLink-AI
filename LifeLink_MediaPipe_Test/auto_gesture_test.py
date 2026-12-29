
import json
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
from dollarpy import Point, Recognizer, Template


# ==========================================
# LIFELINK - AUTOMATIC GESTURE RECOGNITION
# MediaPipe + DollarPy
# DRY RUN - NO SOCKET COMMANDS
# ==========================================

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "gesture_samples"

GESTURES = (
    "NEXT",
    "PREVIOUS",
    "CONFIRM",
    "BACK",
)

# Experimental classification thresholds
MIN_SCORE = 0.40
MIN_MOVEMENT = 0.15
MIN_POINTS = 10
MAX_JUMP = 0.22

# Automatic recording settings
ARM_HOLD = 0.55
ARM_TOLERANCE = 0.025
START_MOVEMENT = 0.06

STOP_HOLD = 0.28
STOP_TOLERANCE = 0.022

MIN_RECORD_TIME = 0.45
MAX_RECORD_TIME = 2.5

COOLDOWN = 1.3
CLEAR_HOLD = 0.45


# ==========================================
# LOAD DOLLARPY TRAINING TEMPLATES
# ==========================================

def load_recognizer():

    templates = []
    landmark_names = set()

    for name in GESTURES:

        path = SAMPLES / f"{name}_01.json"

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

        if len(points) < MIN_POINTS:
            raise ValueError(
                f"Too few points: {path.name}"
            )

        templates.append(
            Template(name, points)
        )

    if len(landmark_names) != 1:
        raise ValueError(
            "Training templates use different landmarks"
        )

    landmark = landmark_names.pop()

    indices = {
        "middle_mcp": 9,
        "right_index_tip": 8,
    }

    if landmark not in indices:
        raise ValueError(
            f"Unsupported landmark: {landmark}"
        )

    return Recognizer(templates), indices[landmark]


# ==========================================
# CLASSIFY RECORDED MOVEMENT
# ==========================================

def classify(raw, recognizer):

    if len(raw) < MIN_POINTS:
        return (
            "UNKNOWN", None, 0.0,
            0.0, 0.0, 0.0
        )

    points = [
        Point(p["x"], p["y"], 1)
        for p in raw
    ]

    template, score = recognizer.recognize(
        points
    )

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

    # Reject unreliable movement
    if (
        template is None
        or score < MIN_SCORE
        or max_jump > MAX_JUMP
    ):
        pass

    # Horizontal gesture
    elif (
        abs(dx) > abs(dy) * 1.25
        and template in ("NEXT", "PREVIOUS")
    ):

        if dx >= MIN_MOVEMENT:
            detected = "NEXT"

        elif dx <= -MIN_MOVEMENT:
            detected = "PREVIOUS"

    # Vertical gesture
    elif (
        abs(dy) > abs(dx) * 1.25
        and template in ("CONFIRM", "BACK")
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


# ==========================================
# MEASURE HAND MOVEMENT SPREAD
# ==========================================

def spread(samples):

    xs = [
        item[1]["x"]
        for item in samples
    ]

    ys = [
        item[1]["y"]
        for item in samples
    ]

    return (
        max(xs) - min(xs),
        max(ys) - min(ys),
    )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    recognizer, landmark_index = load_recognizer()

    mp_holistic = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils

    # Open webcam
    cap = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open webcam"
        )

    # Recognition states
    phase = "WAIT_STILL"

    ready = deque()
    tail = deque()

    anchor = None
    active_side = None

    recorded = []
    record_start = None

    cooldown_until = 0.0
    clear_start = None

    last_result = "NONE"

    print(
        "LifeLink AUTO Gesture Recognition (DRY RUN)",
        flush=True
    )

    print(
        "Hold ONE hand still for 0.6 seconds, then move.",
        flush=True
    )

    print(
        "After each attempt, remove your hand to reset.",
        flush=True
    )

    print(
        "Q = Quit | NO COMMANDS SENT TO LIFELINK",
        flush=True
    )

    try:

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:

            while True:

                # --------------------------
                # READ CAMERA
                # --------------------------

                ok, frame = cap.read()

                if not ok:
                    print(
                        "Camera frame unavailable",
                        flush=True
                    )
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                rgb.flags.writeable = False

                results = holistic.process(rgb)

                # --------------------------
                # DETECT ONE HAND
                # --------------------------

                right = results.right_hand_landmarks
                left = results.left_hand_landmarks

                hand = None
                side = None

                if right is not None and left is None:
                    hand = right
                    side = "RIGHT"

                elif left is not None and right is None:
                    hand = left
                    side = "LEFT"

                now = time.monotonic()

                p = None

                if hand is not None:

                    landmark = hand.landmark[
                        landmark_index
                    ]

                    p = {
                        "x": float(landmark.x),
                        "y": float(landmark.y),
                    }

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_holistic.HAND_CONNECTIONS,
                    )

                # ==================================
                # STATE 1: WAIT FOR STILL HAND
                # ==================================

                if phase == "WAIT_STILL":

                    if p is None:
                        ready.clear()

                    else:

                        ready.append((now, p))

                        while (
                            ready
                            and now - ready[0][0] > ARM_HOLD
                        ):
                            ready.popleft()

                        if (
                            len(ready) >= 5
                            and now - ready[0][0]
                            >= ARM_HOLD * 0.85
                        ):

                            sx, sy = spread(ready)

                            if (
                                sx <= ARM_TOLERANCE
                                and sy <= ARM_TOLERANCE
                            ):

                                anchor = {
                                    "x": sum(
                                        v["x"] for _, v in ready
                                    ) / len(ready),

                                    "y": sum(
                                        v["y"] for _, v in ready
                                    ) / len(ready),
                                }

                                active_side = side

                                phase = "ARMED"

                                ready.clear()

                # ==================================
                # STATE 2: ARMED
                # ==================================

                elif phase == "ARMED":

                    if (
                        p is None
                        or side != active_side
                    ):

                        phase = "WAIT_STILL"
                        ready.clear()

                    else:

                        movement = max(
                            abs(
                                p["x"] - anchor["x"]
                            ),
                            abs(
                                p["y"] - anchor["y"]
                            ),
                        )

                        if movement >= START_MOVEMENT:

                            recorded = [
                                anchor.copy(),
                                p.copy(),
                            ]

                            record_start = now

                            tail = deque([
                                (now, p.copy())
                            ])

                            phase = "RECORDING"

                # ==================================
                # STATE 3: RECORDING
                # ==================================

                elif phase == "RECORDING":

                    if (
                        p is None
                        or side != active_side
                    ):

                        detected = "UNKNOWN"
                        template = None
                        score = 0.0
                        dx = 0.0
                        dy = 0.0
                        jump = 0.0

                        print(
                            "TRACKING LOST - UNKNOWN",
                            flush=True
                        )

                        finished = True

                    else:

                        recorded.append(
                            p.copy()
                        )

                        tail.append(
                            (now, p.copy())
                        )

                        while (
                            tail
                            and now - tail[0][0] > STOP_HOLD
                        ):
                            tail.popleft()

                        elapsed = now - record_start

                        stopped = False

                        if (
                            elapsed >= MIN_RECORD_TIME
                            and len(tail) >= 3
                            and now - tail[0][0]
                            >= STOP_HOLD * 0.80
                        ):

                            sx, sy = spread(tail)

                            if max(sx, sy) <= STOP_TOLERANCE:
                                stopped = True

                        finished = (
                            stopped
                            or elapsed >= MAX_RECORD_TIME
                        )

                        if finished:

                            (
                                detected,
                                template,
                                score,
                                dx,
                                dy,
                                jump,
                            ) = classify(
                                recorded,
                                recognizer
                            )

                    # --------------------------
                    # PRINT RESULT
                    # --------------------------

                    if finished:

                        last_result = detected

                        print(
                            "\n--- AUTO GESTURE (DRY RUN) ---",
                            flush=True
                        )

                        print(
                            "POINTS:",
                            len(recorded),
                            flush=True
                        )

                        print(
                            "DOLLARPY TEMPLATE:",
                            template,
                            flush=True
                        )

                        print(
                            "SCORE:",
                            round(score, 3),
                            flush=True
                        )

                        print(
                            "DX:",
                            round(dx, 3),
                            flush=True
                        )

                        print(
                            "DY:",
                            round(dy, 3),
                            flush=True
                        )

                        print(
                            "MAX JUMP:",
                            round(jump, 3),
                            flush=True
                        )

                        print(
                            "DETECTED:",
                            detected,
                            flush=True
                        )

                        print(
                            "NO COMMAND SENT",
                            flush=True
                        )

                        # Require hand removal before
                        # accepting another movement
                        phase = "WAIT_CLEAR"

                        cooldown_until = (
                            now + COOLDOWN
                        )

                        clear_start = None

                        ready.clear()
                        tail.clear()

                # ==================================
                # STATE 4: WAIT FOR HAND REMOVAL
                # ==================================

                elif phase == "WAIT_CLEAR":

                    if p is None:

                        if clear_start is None:
                            clear_start = now

                    else:
                        clear_start = None

                    if (
                        clear_start is not None
                        and now - clear_start >= CLEAR_HOLD
                        and now >= cooldown_until
                    ):

                        phase = "WAIT_STILL"
                        clear_start = None

                # ==================================
                # DRAW CAMERA GUIDES
                # ==================================

                height, width = frame.shape[:2]

                for fraction in (0.25, 0.75):

                    x = int(width * fraction)
                    y = int(height * fraction)

                    cv2.line(
                        frame,
                        (x, 0),
                        (x, height),
                        (100, 100, 100),
                        1,
                    )

                    cv2.line(
                        frame,
                        (0, y),
                        (width, y),
                        (100, 100, 100),
                        1,
                    )

                # --------------------------
                # DRAW HAND TRACKING POINT
                # --------------------------

                if p is not None:

                    px = int(p["x"] * width)
                    py = int(p["y"] * height)

                    cv2.circle(
                        frame,
                        (px, py),
                        8,
                        (0, 255, 255),
                        -1,
                    )

                    cv2.putText(
                        frame,
                        f"Hand X={p['x']:.2f} Y={p['y']:.2f}",
                        (12, 105),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )

                # ==================================
                # SHOW SYSTEM STATUS
                # ==================================

                messages = {
                    "WAIT_STILL":
                        "HOLD ONE HAND STILL TO ARM",

                    "ARMED":
                        "ARMED - MOVE HAND NOW",

                    "RECORDING":
                        "RECORDING - STOP HAND TO FINISH",

                    "WAIT_CLEAR":
                        "REMOVE HAND TO RESET",
                }

                status = messages[phase]

                if (
                    right is not None
                    and left is not None
                ):
                    status = "SHOW ONLY ONE HAND"

                cv2.putText(
                    frame,
                    status,
                    (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"LAST RESULT: {last_result} (DRY RUN)",
                    (12, 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

                # ==================================
                # DISPLAY CAMERA
                # ==================================

                cv2.imshow(
                    "LifeLink Automatic Gestures - NO SOCKET",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
