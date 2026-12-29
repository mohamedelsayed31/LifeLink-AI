
import json
import os
import socket
import threading
import time

from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
from dollarpy import Point, Recognizer, Template


# ==========================================
# LIFELINK - AUTO GESTURE + TCP SOCKET
# MediaPipe + DollarPy
# ==========================================

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "gesture_samples"

GESTURES = (
    "NEXT",
    "PREVIOUS",
    "CONFIRM",
    "BACK",
)

# ALLOWED_COMMANDS = (
#     "NEXT",
#     "PREVIOUS",
#     "CONFIRM",
#     "BACK",
# )

# Safety test: recognize gestures without sending commands
ALLOWED_COMMANDS = ("NEXT", "PREVIOUS", "CONFIRM", "BACK")


# ==========================================
# SOCKET SETTINGS
# ==========================================

TCP_HOST = "127.0.0.1"
TCP_PORT = 5050

# Must match the patient's room in React.
ROOM = "station"

VISION_KEY = os.environ.get(
    "LIFELINK_NURSE_VISION_KEY",
    "nurse-vision-demo"
)


# ==========================================
# GESTURE SETTINGS
# ==========================================

MIN_SCORE = 0.40
MIN_MOVEMENT = 0.15
MIN_POINTS = 10
MAX_JUMP = 0.22

ARM_HOLD = 0.55
ARM_TOLERANCE = 0.025
START_MOVEMENT = 0.06

STOP_HOLD = 0.28
STOP_TOLERANCE = 0.022

MIN_RECORD_TIME = 0.45
MAX_RECORD_TIME = 2.5

COOLDOWN = 1.3

# Allow brief MediaPipe tracking interruptions.
TRACKING_GRACE = 0.30


# ==========================================
# CONNECT TO TCP SERVER
# ==========================================

def connect_vision():

    sock = socket.create_connection(
        (TCP_HOST, TCP_PORT),
        timeout=5
    )

    reader = sock.makefile(
        "r",
        encoding="utf-8"
    )

    try:
        hello = {
            "type": "hello",
            "role": "nurse_vision",
            "room": ROOM,
            "key": VISION_KEY,
            "user_id": "",
            "lang": "en",
        }

        sock.sendall(
            (
                json.dumps(hello) + "\n"
            ).encode("utf-8")
        )

        line = reader.readline()

        if not line:
            raise RuntimeError(
                "TCP server closed the connection"
            )

        reply = json.loads(line)

        if reply.get("type") != "welcome":
            raise RuntimeError(
                f"Vision connection rejected: {reply}"
            )

    except Exception:
        reader.close()
        sock.close()
        raise

    sock.settimeout(None)

    print(
        "[VISION CONNECTED]",
        reply,
        flush=True
    )

    # Receive messages from TCP Server.
    def receive_messages():

        try:
            for line in reader:

                try:
                    message = json.loads(line)

                except json.JSONDecodeError:
                    continue

                print(
                    "[SERVER RESPONSE]",
                    message,
                    flush=True
                )

        except (OSError, ValueError) as error:
            print(
                "[VISION RECEIVE ERROR]",
                error,
                flush=True
            )

        finally:
            reader.close()

            print(
                "[VISION CONNECTION CLOSED]",
                flush=True
            )

    threading.Thread(
        target=receive_messages,
        daemon=True
    ).start()

    return sock


# ==========================================
# SEND VISION COMMAND
# ==========================================

def send_vision_command(sock, command, score):

    # Only navigation commands are allowed.
    if command not in ALLOWED_COMMANDS:

        print(
            "[NOT SENT]",
            command,
            flush=True
        )

        return True

    message = {
        "type": "input_event",
        "room": ROOM,
        "command": command,
        "source": "hand",
        "score": round(float(score), 3),
    }

    try:
        sock.sendall(
            (
                json.dumps(message) + "\n"
            ).encode("utf-8")
        )

    except OSError as error:
        print(
            "[VISION SEND ERROR]",
            error,
            flush=True
        )

        return False

    print(
        "[VISION -> TCP]",
        command,
        flush=True
    )

    return True


# ==========================================
# LOAD DOLLARPY TEMPLATES
# ==========================================

def load_recognizer():

    templates = []
    landmarks = set()

    for name in GESTURES:

        path = SAMPLES / f"{name}_01.json"

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        landmarks.add(
            data.get("landmark")
        )

        points = [
            Point(
                float(p["x"]),
                float(p["y"]),
                int(p.get("stroke_id", 1))
            )
            for p in data["points"]
        ]

        if len(points) < MIN_POINTS:
            raise ValueError(
                f"Too few training points: {path.name}"
            )

        templates.append(
            Template(name, points)
        )

    if len(landmarks) != 1:
        raise ValueError(
            "Training templates use different landmarks"
        )

    landmark = landmarks.pop()

    indices = {
        "middle_mcp": 9,
        "right_index_tip": 8,
    }

    if landmark not in indices:
        raise ValueError(
            f"Unsupported landmark: {landmark}"
        )

    return (
        Recognizer(templates),
        indices[landmark]
    )


# ==========================================
# CLASSIFY GESTURE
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

    score = float(score or 0.0)

    dx = raw[-1]["x"] - raw[0]["x"]
    dy = raw[-1]["y"] - raw[0]["y"]

    max_jump = max(
        (
            max(
                abs(b["x"] - a["x"]),
                abs(b["y"] - a["y"])
            )
            for a, b in zip(raw, raw[1:])
        ),
        default=0.0
    )

    detected = "UNKNOWN"

    # Reject low-confidence or unstable gestures.
    if (
        template is None
        or score < MIN_SCORE
        or max_jump > MAX_JUMP
    ):
        return (
            detected,
            template,
            score,
            dx,
            dy,
            max_jump
        )

    # Horizontal gestures.
    if (
        abs(dx) > abs(dy) * 1.25
        and template in ("NEXT", "PREVIOUS")
    ):

        if dx >= MIN_MOVEMENT:
            detected = "NEXT"

        elif dx <= -MIN_MOVEMENT:
            detected = "PREVIOUS"

    # Vertical gestures.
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
        max_jump
    )


# ==========================================
# MEASURE HAND STABILITY
# ==========================================

def spread(samples):

    xs = [
        point["x"]
        for _, point in samples
    ]

    ys = [
        point["y"]
        for _, point in samples
    ]

    return (
        max(xs) - min(xs),
        max(ys) - min(ys)
    )


# ==========================================
# THUMBS-UP - STATIC HAND POSE (MEDIAPIPE)
# ==========================================

def is_thumbs_up(hand):
    """Upright thumb, four folded fingers. Rejects an open/swiping hand."""
    lm = hand.landmark
    palm = abs(lm[0].y - lm[9].y)

    # Too small / palm not clearly upright.
    if palm < 0.045:
        return False

    thumb_extended_up = (
        lm[4].y < lm[3].y < lm[2].y
        and lm[4].y < lm[5].y - 0.25 * palm
    )

    fingers_folded = all(
        lm[tip].y > lm[pip].y - 0.12 * palm
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )

    return thumb_extended_up and fingers_folded


# ==========================================
# CLOSED FIST - STATIC HAND POSE (MEDIAPIPE)
# ==========================================

def is_closed_fist(hand):
    """Folded fingers plus tucked thumb; pose must stay held to send BACK.

    Finger flexion is measured at the PIP joint, so left/right hands and
    camera mirroring do not change the classification. This is a demo
    heuristic and must be checked on the actual user's camera.
    """
    lm = hand.landmark

    def distance(a, b):
        dx = lm[a].x - lm[b].x
        dy = lm[a].y - lm[b].y
        return (dx * dx + dy * dy) ** 0.5

    palm_width = distance(5, 17)
    if palm_width < 0.07:
        return False

    def finger_curled(mcp, pip, tip):
        ax, ay = lm[mcp].x - lm[pip].x, lm[mcp].y - lm[pip].y
        bx, by = lm[tip].x - lm[pip].x, lm[tip].y - lm[pip].y
        mag = ((ax * ax + ay * ay) * (bx * bx + by * by)) ** 0.5
        if mag < 1e-6:
            return False
        cosine = max(-1.0, min(1.0, (ax * bx + ay * by) / mag))
        # Open fingers are near 180 degrees (cosine close to -1).
        # Curled fingers make a substantially smaller PIP angle.
        return cosine > -0.52  # about 121 degrees

    curled = sum(finger_curled(*finger) for finger in (
        (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)
    ))
    thumb_tucked = min(distance(4, index) for index in (5, 9, 13)) < 0.95 * palm_width
    return curled >= 3 and thumb_tucked and not is_thumbs_up(hand)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    recognizer, landmark_index = load_recognizer()

    mp_holistic = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils

    # Open webcam.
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

    vision_sock = None

    try:
        vision_sock = connect_vision()

        # Recognition state.
        phase = "WAIT_STILL"

        ready = deque()
        tail = deque()

        anchor = None
        active_side = None
        ready_side = None

        recorded = []
        record_start = None

        missing_since = None
        cooldown_until = 0.0

        last_result = "NONE"

        # A held thumbs-up may send CONFIRM only once.
        thumb_hold_since = None
        thumb_release_since = None
        thumb_latched = False
        # A held closed fist may send BACK only once.
        fist_hold_since = None
        fist_release_since = None
        fist_latched = False

        print(
            "LifeLink AUTO Gesture -> TCP Socket",
            flush=True
        )

        print(
            "ROOM:",
            ROOM,
            flush=True
        )

        print(
            "NEXT / PREVIOUS: SOCKET ENABLED",
            flush=True
        )

        print(
            "CONFIRM: THUMBS UP | BACK: CLOSED FIST",
            flush=True
        )

        print(
            "No Space needed. Hold still, move, then stop.",
            flush=True
        )

        print(
            "Automatic reset after cooldown. Q = Quit.",
            flush=True
        )

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:

            while True:

                # ==============================
                # READ CAMERA
                # ==============================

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

                right = results.right_hand_landmarks
                left = results.left_hand_landmarks

                # Only one hand at a time.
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
                        mp_holistic.HAND_CONNECTIONS
                    )

                # ==============================
                # STATIC POSES: CONFIRM / BACK
                # ==============================
                thumbs_up = hand is not None and is_thumbs_up(hand)
                closed_fist = (
                    hand is not None
                    and not thumbs_up
                    and is_closed_fist(hand)
                )

                # Thumbs Up -> CONFIRM (hold; once per raised thumb).
                if thumbs_up:
                    thumb_release_since = None
                    if not thumb_latched and now >= cooldown_until:
                        if thumb_hold_since is None:
                            thumb_hold_since = now
                        elif now - thumb_hold_since >= 0.85:
                            sent = send_vision_command(vision_sock, "CONFIRM", 0.95)
                            if not sent:
                                raise RuntimeError("Vision TCP connection lost")
                            print("[THUMBS UP] CONFIRM", flush=True)
                            last_result = "CONFIRM"
                            thumb_latched = True
                            thumb_hold_since = None
                            phase = "WAIT_COOLDOWN"
                            cooldown_until = now + COOLDOWN
                            ready.clear()
                            tail.clear()
                            missing_since = None
                else:
                    thumb_hold_since = None
                    if thumb_latched:
                        if thumb_release_since is None:
                            thumb_release_since = now
                        elif now - thumb_release_since >= 0.60:
                            thumb_latched = False
                            thumb_release_since = None

                # Closed Fist -> BACK (hold; once per closed fist).
                if closed_fist:
                    fist_release_since = None
                    if not fist_latched and now >= cooldown_until:
                        if fist_hold_since is None:
                            fist_hold_since = now
                        elif now - fist_hold_since >= 0.85:
                            sent = send_vision_command(vision_sock, "BACK", 0.95)
                            if not sent:
                                raise RuntimeError("Vision TCP connection lost")
                            print("[CLOSED FIST] BACK", flush=True)
                            last_result = "BACK"
                            fist_latched = True
                            fist_hold_since = None
                            phase = "WAIT_COOLDOWN"
                            cooldown_until = now + COOLDOWN
                            ready.clear()
                            tail.clear()
                            missing_since = None
                else:
                    fist_hold_since = None
                    if fist_latched:
                        if fist_release_since is None:
                            fist_release_since = now
                        elif now - fist_release_since >= 0.60:
                            fist_latched = False
                            fist_release_since = None

                # A static pose (or its brief release) must never be a swipe.
                if thumbs_up or closed_fist or thumb_latched or fist_latched:
                    p = None

                # ==============================
                # WAIT FOR STILL HAND
                # ==============================

                if phase == "WAIT_STILL":

                    if p is None:
                        ready.clear()
                        ready_side = None

                    else:

                        if side != ready_side:
                            ready.clear()
                            ready_side = side

                        ready.append(
                            (now, p.copy())
                        )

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
                                        v["x"]
                                        for _, v in ready
                                    ) / len(ready),

                                    "y": sum(
                                        v["y"]
                                        for _, v in ready
                                    ) / len(ready),
                                }

                                active_side = side
                                missing_since = None

                                ready.clear()
                                phase = "ARMED"

                # ==============================
                # ARMED - WAIT FOR MOVEMENT
                # ==============================

                elif phase == "ARMED":

                    if (
                        p is None
                        or side != active_side
                    ):

                        # Do not reset on one missing frame.
                        if missing_since is None:
                            missing_since = now

                        elif (
                            now - missing_since
                            >= TRACKING_GRACE
                        ):

                            phase = "WAIT_STILL"

                            ready.clear()
                            ready_side = None

                            anchor = None
                            active_side = None
                            missing_since = None

                    else:

                        missing_since = None

                        movement = max(
                            abs(p["x"] - anchor["x"]),
                            abs(p["y"] - anchor["y"])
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

                # ==============================
                # RECORDING
                # ==============================

                elif phase == "RECORDING":

                    finished = False
                    lost_tracking = False

                    if (
                        p is None
                        or side != active_side
                    ):

                        if missing_since is None:
                            missing_since = now

                        elif (
                            now - missing_since
                            >= TRACKING_GRACE
                        ):

                            finished = True
                            lost_tracking = True

                    else:

                        missing_since = None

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

                            stopped = (
                                max(sx, sy) <= STOP_TOLERANCE
                            )

                        finished = (
                            stopped
                            or elapsed >= MAX_RECORD_TIME
                        )

                    # ==========================
                    # RESULT + SOCKET
                    # ==========================

                    if finished:

                        if lost_tracking:

                            (
                                detected,
                                template,
                                score,
                                dx,
                                dy,
                                jump,
                            ) = (
                                "UNKNOWN",
                                None,
                                0.0,
                                0.0,
                                0.0,
                                0.0
                            )

                            print(
                                "[TRACKING LOST] Gesture rejected",
                                flush=True
                            )

                        else:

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

                        last_result = detected

                        print(
                            "\n--- AUTO GESTURE (SOCKET TEST) ---",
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

                        # Vertical movement is NOT confirm; only the static
                        # thumbs-up pose above can send CONFIRM.
                        if detected in ("NEXT", "PREVIOUS"):

                            sent = send_vision_command(
                                vision_sock,
                                detected,
                                score
                            )

                            if not sent:
                                raise RuntimeError(
                                    "Vision TCP connection lost"
                                )

                        else:

                            print(
                                "[NOT SENT]",
                                detected,
                                flush=True
                            )

                        # No hand removal required!
                        phase = "WAIT_COOLDOWN"

                        cooldown_until = (
                            now + COOLDOWN
                        )

                        ready.clear()
                        tail.clear()
                        missing_since = None

                # ==============================
                # AUTOMATIC RESET
                # ==============================

                elif phase == "WAIT_COOLDOWN":

                    # Automatically reset after cooldown,
                    # even if hand is still visible.
                    if now >= cooldown_until:

                        phase = "WAIT_STILL"

                        ready.clear()
                        tail.clear()

                        ready_side = None
                        active_side = None
                        anchor = None

                        recorded = []
                        record_start = None
                        missing_since = None

                # ==============================
                # DRAW CAMERA GUIDES
                # ==============================

                height, width = frame.shape[:2]

                for fraction in (0.25, 0.75):

                    x = int(width * fraction)
                    y = int(height * fraction)

                    cv2.line(
                        frame,
                        (x, 0),
                        (x, height),
                        (100, 100, 100),
                        1
                    )

                    cv2.line(
                        frame,
                        (0, y),
                        (width, y),
                        (100, 100, 100),
                        1
                    )

                # ==============================
                # DRAW TRACKING POINT
                # ==============================

                if p is not None:

                    px = int(p["x"] * width)
                    py = int(p["y"] * height)

                    cv2.circle(
                        frame,
                        (px, py),
                        8,
                        (0, 255, 255),
                        -1
                    )

                    cv2.putText(
                        frame,
                        f"Hand X={p['x']:.2f} Y={p['y']:.2f}",
                        (12, 108),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "HAND NOT DETECTED",
                        (12, 108),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                # ==============================
                # DISPLAY STATUS
                # ==============================

                messages = {
                    "WAIT_STILL":
                        "HOLD ONE HAND STILL TO ARM",

                    "ARMED":
                        "ARMED - MOVE HAND NOW",

                    "RECORDING":
                        "RECORDING - STOP HAND TO FINISH",

                    "WAIT_COOLDOWN":
                        "COOLDOWN - AUTO RESET",
                }

                status = messages[phase]

                if thumbs_up:
                    status = (
                        "CONFIRMED - LOWER HAND"
                        if thumb_latched
                        else "HOLD THUMBS UP TO CONFIRM"
                    )
                elif closed_fist:
                    status = (
                        "BACK SENT - OPEN HAND"
                        if fist_latched
                        else "HOLD CLOSED FIST TO GO BACK"
                    )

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
                    2
                )

                cv2.putText(
                    frame,
                    f"LAST RESULT: {last_result}",
                    (12, 73),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "SOCKET: SWIPES + THUMBS UP",
                    (12, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

                cv2.imshow(
                    "LifeLink Auto Gesture - SOCKET",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        if vision_sock is not None:
            vision_sock.close()


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
