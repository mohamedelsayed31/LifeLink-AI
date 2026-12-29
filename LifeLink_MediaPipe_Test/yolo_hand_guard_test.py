
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import yolo_object_socket as app
import time

BASE_DIR = Path(__file__).resolve().parent

HAND_MODEL = BASE_DIR / "hand_landmarker.task"

MIN_EXTRA_PIXELS = 550
MIN_EXTRA_RATIO = 0.32
MIN_HAND_LANDMARKS_INSIDE = 7

original_fallback = app.original_find_candidate
original_yolo_finder = app.yolo_find_candidate

hand_detector = None
last_decision = None
last_hand_seen = time.monotonic()
HAND_MEMORY_SECONDS = 2.0

def log_decision(message):
    global last_decision

    if message != last_decision:
        print(message, flush=True)
        last_decision = message


def create_hand_detector():

    if not HAND_MODEL.is_file():
        raise FileNotFoundError(
            f"Hand model not found: {HAND_MODEL}"
        )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),
        running_mode=(
            mp.tasks.vision.RunningMode.IMAGE
        ),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )

    return (
        mp.tasks.vision.HandLandmarker
        .create_from_options(options)
    )


def detect_hands(frame):

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb)
    )

    result = hand_detector.detect(image)

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    hands = []

    for landmarks in result.hand_landmarks:

        points = []

        for point in landmarks:

            px = int(point.x * width)
            py = int(point.y * height)

            px = max(
                0,
                min(width - 1, px)
            )

            py = max(
                0,
                min(height - 1, py)
            )

            points.append((px, py))

        pts = np.array(
            points,
            dtype=np.int32
        )

        hands.append(points)

        hull = cv2.convexHull(pts)

        cv2.fillConvexPoly(
            mask,
            hull,
            255
        )

        # Extend the hand mask around fingers.
        mask = cv2.dilate(
            mask,
            np.ones((21, 21), np.uint8),
            iterations=1
        )

        # Approximate the wrist/forearm area.
        wrist = np.array(
            points[0],
            dtype=np.float32
        )

        palm = np.array(
            points[9],
            dtype=np.float32
        )

        direction = wrist - palm

        forearm_end = wrist + 1.25 * direction

        hand_width = (
            np.max(pts[:, 0])
            - np.min(pts[:, 0])
        )

        thickness = max(
            20,
            int(hand_width * 0.65)
        )

        cv2.line(
            mask,
            tuple(wrist.astype(int)),
            tuple(forearm_end.astype(int)),
            255,
            thickness
        )

    return hands, mask


def get_foreground_mask(frame, background, zone):

    x1, y1, x2, y2 = zone

    region = cv2.GaussianBlur(
        frame[y1:y2, x1:x2],
        (9, 9),
        0
    )

    difference = cv2.absdiff(
        region,
        background
    )

    grayscale = np.max(
        difference,
        axis=2
    ).astype(np.uint8)

    _, foreground = cv2.threshold(
        grayscale,
        app.lifelink.DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), np.uint8)
    )

    return foreground


def candidate_hand_test(
    frame,
    background,
    zone,
    candidate
):

    global last_hand_seen

    hands, hand_mask = detect_hands(frame)

    now = time.monotonic()

    if hands:
        last_hand_seen = now

    else:
        if now - last_hand_seen < HAND_MEMORY_SECONDS:
            return False, "HAND TEMPORARILY LOST"

        return False, "NO HAND DETECTED - REJECTED"

    height, width = frame.shape[:2]

    x, y, bw, bh = map(int, candidate)

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(width, x + bw)
    y2 = min(height, y + bh)

    if x2 <= x1 or y2 <= y1:
        return False, "INVALID BOX"

    inside_count = 0

    for hand in hands:

        points_inside = sum(
            x1 <= px < x2
            and y1 <= py < y2
            for px, py in hand
        )

        inside_count = max(
            inside_count,
            points_inside
        )

    if inside_count < MIN_HAND_LANDMARKS_INSIDE:
        return True, "OBJECT AWAY FROM HAND"

    zx1, zy1, zx2, zy2 = zone

    foreground = get_foreground_mask(
        frame,
        background,
        zone
    )

    fx1 = max(0, x1 - zx1)
    fy1 = max(0, y1 - zy1)

    fx2 = min(
        foreground.shape[1],
        x2 - zx1
    )

    fy2 = min(
        foreground.shape[0],
        y2 - zy1
    )

    if fx2 <= fx1 or fy2 <= fy1:
        return False, "INVALID FOREGROUND"

    candidate_foreground = foreground[
        fy1:fy2,
        fx1:fx2
    ]

    candidate_hand_mask = hand_mask[
        y1:y2,
        x1:x2
    ]

    if (
        candidate_foreground.shape
        != candidate_hand_mask.shape
    ):
        return False, "MASK SIZE MISMATCH"

    total_pixels = cv2.countNonZero(
        candidate_foreground
    )

    if total_pixels == 0:
        return False, "NO FOREGROUND"

    outside_hand = cv2.bitwise_and(
        candidate_foreground,
        cv2.bitwise_not(candidate_hand_mask)
    )

    extra_pixels = cv2.countNonZero(
        outside_hand
    )

    extra_ratio = extra_pixels / total_pixels

    if (
        extra_pixels < MIN_EXTRA_PIXELS
        or extra_ratio < MIN_EXTRA_RATIO
    ):

        return False, (
            "HAND-LIKE CANDIDATE "
            f"(extra={extra_pixels}, "
            f"ratio={extra_ratio:.2f})"
        )

    return True, (
        "POSSIBLE OBJECT OUTSIDE HAND "
        f"(extra={extra_pixels}, "
        f"ratio={extra_ratio:.2f})"
    )


def guarded_fallback(frame, background, zone):

    candidate = original_fallback(
        frame,
        background,
        zone
    )

    if candidate is None:
        return None

    allowed, reason = candidate_hand_test(
        frame,
        background,
        zone,
        candidate
    )

    if not allowed:

        log_decision(
            f"[HAND GUARD BLOCKED] {reason}"
        )

        return None

    log_decision(
        f"[HAND GUARD PASSED] {reason}"
    )

    return candidate


def guarded_all_candidates(frame, background, zone):

    candidate = original_yolo_finder(
        frame,
        background,
        zone
    )

    if candidate is None:
        return None

    allowed, reason = candidate_hand_test(
        frame,
        background,
        zone,
        candidate
    )

    if not allowed:

        log_decision(
            f"[HAND GUARD BLOCKED] {reason}"
        )

        return None

    log_decision(
        f"[HAND GUARD PASSED] {reason}"
    )

    return candidate


def main():
    global hand_detector

    print("=" * 55)
    print("LifeLink - Hand Rejection Test")
    print("=" * 55)
    print("YOLO: ENABLED")
    print("UNKNOWN OBJECT FALLBACK: ENABLED")
    print("HAND FILTER: ENABLED")
    print("ALL SOCKET COMMANDS: DISABLED")
    print("=" * 55)

    hand_detector = create_hand_detector()

    # Preserve the original working files.
    app.yolo_find_candidate = guarded_all_candidates

    # Force safe dry-run regardless of saved settings.
    app.ALLOW_UNKNOWN_OBJECTS = True
    app.SEND_COMMANDS = False

    try:
        app.main()
    finally:
        hand_detector.close()


if __name__ == "__main__":
    main()
