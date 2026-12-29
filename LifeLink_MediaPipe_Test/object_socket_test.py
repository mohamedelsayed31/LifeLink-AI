
import json
import os
import socket
import threading
import time
from collections import deque

import cv2
import numpy as np


ROOM = "204"
TCP_HOST = "127.0.0.1"
TCP_PORT = 5050

VISION_KEY = os.environ.get(
    "LIFELINK_VISION_KEY",
    "vision-demo"
)

# Safety:
# NEXT and PREVIOUS are sent to the socket.
# CONFIRM and BACK are tested without sending.
ENABLE_CONFIRM_BACK = True

CAMERA_INDEX = 0
WINDOW = "LifeLink - Object Control"

CALIBRATION_SECONDS = 3.0
ACQUIRE_HOLD = 0.8

DIFFERENCE_THRESHOLD = 38
MIN_AREA = 650
MIN_WIDTH = 28
MIN_HEIGHT = 25
LOST_FRAMES = 8

ACQUIRE_ZONE = (0.60, 0.43, 0.93, 0.86)
CONFIRM_ZONE = (0.05, 0.19, 0.46, 0.39)
BACK_ZONE = (0.54, 0.19, 0.95, 0.39)

ZONE_HOLD = 2.0
ZONE_STABILITY = 0.035

ARM_HOLD = 0.55
ARM_TOLERANCE = 0.025
MOVE_THRESHOLD = 0.11
COOLDOWN = 1.3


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
            "role": "vision",
            "room": ROOM,
            "key": VISION_KEY,
            "user_id": "",
            "lang": "en"
        }

        sock.sendall(
            (json.dumps(hello) + "\n").encode("utf-8")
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

    print("[VISION CONNECTED]", reply, flush=True)

    def receive():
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

        except (OSError, ValueError):
            pass

        finally:
            reader.close()
            print(
                "[VISION CONNECTION CLOSED]",
                flush=True
            )

    threading.Thread(
        target=receive,
        daemon=True
    ).start()

    return sock


def send_command(sock, command):

    if command in ("CONFIRM", "BACK"):
        if not ENABLE_CONFIRM_BACK:
            print(
                "[DRY RUN - NOT SENT]",
                command,
                flush=True
            )
            return "DRY RUN"

    if command not in (
        "NEXT",
        "PREVIOUS",
        "CONFIRM",
        "BACK"
    ):
        return "BLOCKED"

    message = {
        "type": "input_event",
        "room": ROOM,
        "command": command,
        "source": "card"
    }

    sock.sendall(
        (json.dumps(message) + "\n").encode("utf-8")
    )

    print(
        "[OBJECT -> TCP]",
        command,
        flush=True
    )

    return "SENT"


def create_tracker():

    if hasattr(cv2, "TrackerMIL_create"):
        return cv2.TrackerMIL_create()

    if (
        hasattr(cv2, "legacy")
        and hasattr(cv2.legacy, "TrackerMIL_create")
    ):
        return cv2.legacy.TrackerMIL_create()

    raise RuntimeError(
        "OpenCV MIL tracker is not available"
    )


def get_zone(zone, width, height):

    return (
        int(zone[0] * width),
        int(zone[1] * height),
        int(zone[2] * width),
        int(zone[3] * height)
    )


def center(box):

    x, y, w, h = box

    return (
        x + w / 2.0,
        y + h / 2.0
    )


def blurred_zone(frame, zone):

    x1, y1, x2, y2 = zone

    return cv2.GaussianBlur(
        frame[y1:y2, x1:x2],
        (9, 9),
        0
    )


def find_candidate(frame, background, zone):

    x1, y1, x2, y2 = zone

    current = blurred_zone(frame, zone)

    diff = cv2.absdiff(
        current,
        background
    )

    gray = np.max(
        diff,
        axis=2
    ).astype(np.uint8)

    _, mask = cv2.threshold(
        gray,
        DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), np.uint8)
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    max_area = (
        (x2 - x1) *
        (y2 - y1) *
        0.65
    )

    best = None
    best_area = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_AREA or area > max_area:
            continue

        bx, by, bw, bh = cv2.boundingRect(
            contour
        )

        if bw < MIN_WIDTH or bh < MIN_HEIGHT:
            continue

        if not 0.18 <= bw / float(bh) <= 6.0:
            continue

        if area / float(bw * bh) < 0.18:
            continue

        if area > best_area:
            best_area = area
            best = (
                x1 + bx,
                y1 + by,
                bw,
                bh
            )

    return best


def same_candidate(first, second, w, h):

    ax, ay = center(first)
    bx, by = center(second)

    area1 = first[2] * first[3]
    area2 = second[2] * second[3]

    return (
        abs(ax - bx) < w * 0.045
        and abs(ay - by) < h * 0.045
        and 0.55 <= area2 / max(area1, 1) <= 1.8
    )


def zone_at(cx, cy, w, h):

    px = cx / w
    py = cy / h

    for name, zone in (
        ("CONFIRM", CONFIRM_ZONE),
        ("BACK", BACK_ZONE)
    ):

        x1, y1, x2, y2 = zone

        if (
            x1 <= px <= x2
            and y1 <= py <= y2
        ):
            return name

    return None


def draw_text(frame, text, y, color=(255, 255, 255)):

    cv2.putText(
        frame,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA
    )


def draw_zone(frame, zone, label, color):

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = get_zone(
        zone,
        width,
        height
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        3
    )

    cv2.putText(
        frame,
        label,
        (x1 + 8, y1 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA
    )


def main():

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open webcam"
        )

    sock = None

    try:

        sock = connect_vision()

        cv2.namedWindow(
            WINDOW,
            cv2.WINDOW_NORMAL
        )

        phase = "CALIBRATING"
        calibration_start = time.monotonic()

        background = None

        candidate_start = None
        first_candidate = None

        tracker = None
        initial_area = None
        lost_count = 0

        armed = False
        anchor = None
        still_points = deque()

        active_zone = None
        zone_start = None
        zone_origin = None
        zone_fired = False

        cooldown_until = 0.0
        last_command = "NONE"

        print("=" * 50)
        print("LifeLink - Any Object + Four Commands")
        print("=" * 50)
        print("ROOM:", ROOM)
        print("NEXT/PREVIOUS: SOCKET ENABLED")
        print(
            "CONFIRM/BACK:",
            "ENABLED" if ENABLE_CONFIRM_BACK
            else "DRY RUN ONLY"
        )
        print("No color restrictions")
        print("No manual object selection")
        print("Hold object in zone for 2 seconds")
        print("R = Recalibrate | Q = Quit")
        print("=" * 50)

        while True:

            ok, frame = cap.read()

            if not ok:
                print("[CAMERA] Frame unavailable")
                break

            frame = cv2.flip(frame, 1)
            clean = frame.copy()

            h, w = frame.shape[:2]

            acquisition = get_zone(
                ACQUIRE_ZONE,
                w,
                h
            )

            now = time.monotonic()
            box = None
            status = ""

            if phase == "CALIBRATING":

                remaining = (
                    CALIBRATION_SECONDS
                    - (now - calibration_start)
                )

                status = (
                    f"KEEP ACQUIRE ZONE EMPTY: "
                    f"{max(0, remaining):.1f}s"
                )

                if remaining <= 0:

                    background = blurred_zone(
                        clean,
                        acquisition
                    )

                    phase = "WAIT_OBJECT"

                    print(
                        "[BACKGROUND CALIBRATED]",
                        flush=True
                    )

            elif phase == "WAIT_OBJECT":

                status = "PLACE OBJECT IN ACQUIRE ZONE"

                candidate = find_candidate(
                    clean,
                    background,
                    acquisition
                )

                if candidate is None:

                    candidate_start = None
                    first_candidate = None

                else:

                    box = candidate

                    if (
                        candidate_start is None
                        or not same_candidate(
                            first_candidate,
                            candidate,
                            w,
                            h
                        )
                    ):

                        first_candidate = candidate
                        candidate_start = now

                    elif now - candidate_start >= ACQUIRE_HOLD:

                        tracker = create_tracker()

                        tracker.init(
                            clean,
                            tuple(map(int, candidate))
                        )

                        initial_area = (
                            candidate[2] * candidate[3]
                        )

                        phase = "TRACKING"
                        lost_count = 0

                        armed = False
                        anchor = None
                        still_points.clear()

                        active_zone = None
                        zone_start = None
                        zone_origin = None
                        zone_fired = False

                        cooldown_until = now + 0.5

                        print(
                            "[OBJECT ACQUIRED AUTOMATICALLY]",
                            flush=True
                        )

                    else:

                        status = "HOLD OBJECT STILL"

            elif phase == "TRACKING":

                found, tracked = tracker.update(clean)

                valid = False

                if found:

                    x, y, bw, bh = [
                        int(v) for v in tracked
                    ]

                    area = bw * bh

                    valid = (
                        bw >= MIN_WIDTH
                        and bh >= MIN_HEIGHT
                        and x >= 0
                        and y >= 0
                        and x + bw <= w
                        and y + bh <= h
                        and initial_area * 0.35
                        <= area
                        <= initial_area * 3.0
                    )

                if valid:

                    lost_count = 0

                    box = (x, y, bw, bh)
                    cx, cy = center(box)

                    current_zone = zone_at(
                        cx, cy, w, h
                    )

                    # ==========================
                    # CONFIRM / BACK ZONES
                    # ==========================

                    if current_zone is not None:

                        armed = False
                        anchor = None
                        still_points.clear()

                        if current_zone != active_zone:

                            active_zone = current_zone
                            zone_start = now
                            zone_origin = (cx, cy)
                            zone_fired = False

                        else:

                            stable = (
                                abs(cx - zone_origin[0]) / w
                                <= ZONE_STABILITY
                                and
                                abs(cy - zone_origin[1]) / h
                                <= ZONE_STABILITY
                            )

                            if not stable:

                                zone_start = now
                                zone_origin = (cx, cy)

                        if zone_fired:

                            status = (
                                f"{current_zone} DONE - "
                                "LEAVE ZONE"
                            )

                        elif now < cooldown_until:

                            status = "COOLDOWN"

                            zone_start = now
                            zone_origin = (cx, cy)

                        else:

                            elapsed = now - zone_start

                            remaining = max(
                                0.0,
                                ZONE_HOLD - elapsed
                            )

                            status = (
                                f"HOLD {current_zone}: "
                                f"{remaining:.1f}s"
                            )

                            if elapsed >= ZONE_HOLD:

                                result = send_command(
                                    sock,
                                    current_zone
                                )

                                last_command = (
                                    f"{current_zone} ({result})"
                                )

                                zone_fired = True

                                cooldown_until = (
                                    now + COOLDOWN
                                )

                                status = last_command

                    # ==========================
                    # NEXT / PREVIOUS
                    # ==========================

                    else:

                        active_zone = None
                        zone_start = None
                        zone_origin = None
                        zone_fired = False

                        if now < cooldown_until:

                            status = "COOLDOWN"

                            armed = False
                            anchor = None
                            still_points.clear()

                        elif cy / h < 0.42:

                            status = (
                                "MOVE OBJECT LOWER FOR NAV"
                            )

                            armed = False
                            anchor = None
                            still_points.clear()

                        elif not armed:

                            still_points.append(
                                (now, cx, cy)
                            )

                            while (
                                still_points
                                and now - still_points[0][0]
                                > ARM_HOLD
                            ):
                                still_points.popleft()

                            status = "HOLD STILL TO ARM"

                            if (
                                len(still_points) >= 5
                                and
                                now - still_points[0][0]
                                >= ARM_HOLD * 0.85
                            ):

                                xs = [
                                    p[1]
                                    for p in still_points
                                ]

                                ys = [
                                    p[2]
                                    for p in still_points
                                ]

                                if (
                                    (max(xs) - min(xs)) / w
                                    <= ARM_TOLERANCE
                                    and
                                    (max(ys) - min(ys)) / h
                                    <= ARM_TOLERANCE
                                ):

                                    anchor = (
                                        sum(xs) / len(xs),
                                        sum(ys) / len(ys)
                                    )

                                    armed = True

                                    still_points.clear()

                                    status = (
                                        "ARMED - MOVE LEFT/RIGHT"
                                    )

                                    print(
                                        "[OBJECT ARMED]",
                                        flush=True
                                    )

                        else:

                            dx = (cx - anchor[0]) / w
                            dy = (cy - anchor[1]) / h

                            status = (
                                f"ARMED DX={dx:+.2f} "
                                f"DY={dy:+.2f}"
                            )

                            command = None

                            if abs(dx) > abs(dy) * 1.4:

                                if dx >= MOVE_THRESHOLD:
                                    command = "NEXT"

                                elif dx <= -MOVE_THRESHOLD:
                                    command = "PREVIOUS"

                            if command is not None:

                                result = send_command(
                                    sock,
                                    command
                                )

                                last_command = (
                                    f"{command} ({result})"
                                )

                                armed = False
                                anchor = None

                                still_points.clear()

                                cooldown_until = (
                                    now + COOLDOWN
                                )

                                status = last_command

                else:

                    lost_count += 1

                    status = "TRACKING INTERRUPTED"

                    if lost_count >= LOST_FRAMES:

                        tracker = None
                        initial_area = None

                        armed = False
                        anchor = None
                        still_points.clear()

                        active_zone = None
                        zone_start = None
                        zone_origin = None
                        zone_fired = False

                        candidate_start = None
                        first_candidate = None

                        phase = "WAIT_OBJECT"

                        print(
                            "[OBJECT LOST - AUTO REACQUIRE]",
                            flush=True
                        )

            # ==============================
            # DRAW INTERFACE
            # ==============================

            draw_zone(
                frame,
                CONFIRM_ZONE,
                "CONFIRM - HOLD 2S",
                (0, 200, 0)
            )

            draw_zone(
                frame,
                BACK_ZONE,
                "BACK - HOLD 2S",
                (255, 100, 0)
            )

            draw_zone(
                frame,
                ACQUIRE_ZONE,
                "ACQUIRE OBJECT",
                (0, 220, 255)
            )

            if box is not None:

                bx, by, bw, bh = map(int, box)

                cv2.rectangle(
                    frame,
                    (bx, by),
                    (bx + bw, by + bh),
                    (0, 255, 0),
                    3
                )

                px, py = center(box)

                cv2.circle(
                    frame,
                    (int(px), int(py)),
                    7,
                    (0, 255, 255),
                    -1
                )

            cv2.rectangle(
                frame,
                (0, 0),
                (w, 92),
                (15, 25, 35),
                -1
            )

            draw_text(
                frame,
                status,
                26,
                (0, 255, 0)
            )

            draw_text(
                frame,
                f"LAST: {last_command}",
                55,
                (0, 255, 255)
            )

            draw_text(
                frame,
                "CONFIRM/BACK: "
                + (
                    "LIVE"
                    if ENABLE_CONFIRM_BACK
                    else "DRY RUN"
                ),
                83
            )

            draw_text(
                frame,
                "R: RECALIBRATE | Q: QUIT",
                h - 12
            )

            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):

                phase = "CALIBRATING"

                calibration_start = time.monotonic()

                background = None
                candidate_start = None
                first_candidate = None

                tracker = None
                initial_area = None
                lost_count = 0

                armed = False
                anchor = None
                still_points.clear()

                active_zone = None
                zone_start = None
                zone_origin = None
                zone_fired = False

                cooldown_until = 0.0
                last_command = "NONE"

                print(
                    "[RECALIBRATION STARTED]",
                    flush=True
                )

    finally:

        cap.release()
        cv2.destroyAllWindows()

        if sock is not None:
            sock.close()


if __name__ == "__main__":
    main()
