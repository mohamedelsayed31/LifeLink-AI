
import cv2
import numpy as np
import time


CAMERA_INDEX = 0

WINDOW_NAME = "LifeLink - Automatic Object Tracking"

CALIBRATION_SECONDS = 3.0
ACQUIRE_HOLD = 0.8

DIFFERENCE_THRESHOLD = 38
MIN_OBJECT_AREA = 650
MIN_OBJECT_WIDTH = 28
MIN_OBJECT_HEIGHT = 25

MOVEMENT_THRESHOLD = 0.12
LOST_FRAMES = 8

ZONE_X1 = 0.60
ZONE_Y1 = 0.36
ZONE_X2 = 0.93
ZONE_Y2 = 0.82


def create_tracker():

    if hasattr(cv2, "TrackerMIL_create"):
        return cv2.TrackerMIL_create()

    if hasattr(cv2, "legacy"):
        if hasattr(cv2.legacy, "TrackerMIL_create"):
            return cv2.legacy.TrackerMIL_create()

    raise RuntimeError(
        "OpenCV MIL Tracker is not available"
    )


def draw_text(frame, text, y, color=(255, 255, 255)):

    cv2.putText(
        frame,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA
    )


def get_zone(width, height):

    return (
        int(width * ZONE_X1),
        int(height * ZONE_Y1),
        int(width * ZONE_X2),
        int(height * ZONE_Y2),
    )


def make_background(frame, zone):

    x1, y1, x2, y2 = zone

    region = frame[y1:y2, x1:x2]

    return cv2.GaussianBlur(
        region,
        (9, 9),
        0
    )


def find_object(frame, background, zone):

    x1, y1, x2, y2 = zone

    region = frame[y1:y2, x1:x2]

    current = cv2.GaussianBlur(
        region,
        (9, 9),
        0
    )

    difference = cv2.absdiff(
        current,
        background
    )

    gray_difference = np.max(
        difference,
        axis=2
    ).astype(np.uint8)

    _, mask = cv2.threshold(
        gray_difference,
        DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    open_kernel = np.ones(
        (3, 3),
        dtype=np.uint8
    )

    close_kernel = np.ones(
        (9, 9),
        dtype=np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    zone_area = (x2 - x1) * (y2 - y1)

    best_box = None
    best_area = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_OBJECT_AREA:
            continue

        if area > zone_area * 0.65:
            continue

        bx, by, bw, bh = cv2.boundingRect(
            contour
        )

        if (
            bw < MIN_OBJECT_WIDTH
            or bh < MIN_OBJECT_HEIGHT
        ):
            continue

        aspect = bw / float(bh)

        if not 0.18 <= aspect <= 6.0:
            continue

        if area / float(bw * bh) < 0.18:
            continue

        if area > best_area:

            best_area = area

            best_box = (
                x1 + bx,
                y1 + by,
                bw,
                bh
            )

    return best_box, mask


def box_center(box):

    x, y, w, h = box

    return (
        x + w / 2,
        y + h / 2
    )


def stable_candidate(first, second, width, height):

    if first is None or second is None:
        return False

    ax, ay = box_center(first)
    bx, by = box_center(second)

    center_stable = (
        abs(ax - bx) < width * 0.045
        and abs(ay - by) < height * 0.045
    )

    first_area = first[2] * first[3]
    second_area = second[2] * second[3]

    size_stable = (
        0.55
        <= second_area / max(first_area, 1)
        <= 1.8
    )

    return center_stable and size_stable


def classify_movement(center, anchor, width, height):

    if anchor is None:
        return "CENTER / STILL"

    dx = (
        center[0] - anchor[0]
    ) / width

    dy = (
        center[1] - anchor[1]
    ) / height

    if abs(dx) > abs(dy) * 1.25:

        if dx >= MOVEMENT_THRESHOLD:
            return "MOVED RIGHT"

        if dx <= -MOVEMENT_THRESHOLD:
            return "MOVED LEFT"

    if abs(dy) > abs(dx) * 1.25:

        if dy <= -MOVEMENT_THRESHOLD:
            return "MOVED UP"

        if dy >= MOVEMENT_THRESHOLD:
            return "MOVED DOWN"

    return "CENTER / STILL"


def main():

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    phase = "CALIBRATING"

    calibration_start = time.monotonic()

    background = None

    candidate_start = None
    first_candidate = None

    tracker = None
    anchor = None

    lost_count = 0

    movement = "NONE"
    last_movement = "NONE"

    print("=" * 50)
    print("LifeLink - Automatic Object Acquisition")
    print("=" * 50)
    print("NO color restriction")
    print("NO manual object selection")
    print("NO need to press S")
    print("Keep detection zone empty for 3 seconds")
    print("Then place an object inside the zone")
    print("Hold the object still briefly")
    print("Move the object to test tracking")
    print("Press R to recalibrate if needed")
    print("Press Q to quit")
    print("DRY RUN - NO SOCKET COMMANDS")
    print("=" * 50)

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                print("Camera frame unavailable")
                break

            frame = cv2.flip(frame, 1)

            clean_frame = frame.copy()

            height, width = frame.shape[:2]

            zone = get_zone(
                width,
                height
            )

            x1, y1, x2, y2 = zone

            now = time.monotonic()

            status = ""
            display_box = None

            # ==================================
            # AUTOMATIC CALIBRATION
            # ==================================

            if phase == "CALIBRATING":

                remaining = max(
                    0,
                    CALIBRATION_SECONDS
                    - (now - calibration_start)
                )

                status = (
                    f"KEEP ZONE EMPTY: {remaining:.1f}s"
                )

                if remaining <= 0:

                    background = make_background(
                        clean_frame,
                        zone
                    )

                    phase = "WAIT_OBJECT"

                    print(
                        "[BACKGROUND CALIBRATED]",
                        flush=True
                    )

            # ==================================
            # AUTOMATIC OBJECT ACQUISITION
            # ==================================

            elif phase == "WAIT_OBJECT":

                candidate, _ = find_object(
                    clean_frame,
                    background,
                    zone
                )

                status = "PLACE OBJECT IN DETECTION ZONE"

                if candidate is None:

                    candidate_start = None
                    first_candidate = None

                else:

                    display_box = candidate

                    if candidate_start is None:

                        candidate_start = now
                        first_candidate = candidate

                    elif not stable_candidate(
                        first_candidate,
                        candidate,
                        width,
                        height
                    ):

                        candidate_start = now
                        first_candidate = candidate

                    else:

                        elapsed = now - candidate_start

                        status = (
                            f"HOLD OBJECT: {elapsed:.1f}s"
                        )

                        if elapsed >= ACQUIRE_HOLD:

                            new_tracker = create_tracker()

                            new_tracker.init(
                                clean_frame,
                                tuple(
                                    int(v)
                                    for v in candidate
                                )
                            )

                            tracker = new_tracker

                            anchor = box_center(
                                candidate
                            )

                            phase = "TRACKING"

                            lost_count = 0

                            candidate_start = None
                            first_candidate = None

                            movement = "CENTER / STILL"
                            last_movement = "NONE"

                            print(
                                "[OBJECT ACQUIRED AUTOMATICALLY]",
                                flush=True
                            )

            # ==================================
            # OBJECT TRACKING
            # ==================================

            elif phase == "TRACKING":

                found, tracked_box = tracker.update(
                    clean_frame
                )

                valid = False

                if found:

                    x, y, w, h = [
                        int(value)
                        for value in tracked_box
                    ]

                    valid = (
                        w >= MIN_OBJECT_WIDTH
                        and h >= MIN_OBJECT_HEIGHT
                        and x >= 0
                        and y >= 0
                        and x + w <= width
                        and y + h <= height
                    )

                if valid:

                    lost_count = 0

                    display_box = (
                        x, y, w, h
                    )

                    center = box_center(
                        display_box
                    )

                    movement = classify_movement(
                        center,
                        anchor,
                        width,
                        height
                    )

                    status = "OBJECT TRACKING ACTIVE"

                    if movement != last_movement:

                        print(
                            "[OBJECT MOVEMENT]",
                            movement,
                            flush=True
                        )

                        last_movement = movement

                    cv2.circle(
                        frame,
                        (
                            int(center[0]),
                            int(center[1])
                        ),
                        8,
                        (0, 255, 255),
                        -1
                    )

                    draw_text(
                        frame,
                        f"CENTER: {int(center[0])},"
                        f" {int(center[1])}",
                        110,
                        (0, 255, 255)
                    )

                else:

                    lost_count += 1

                    status = "TRACKING INTERRUPTED"

                    if lost_count >= LOST_FRAMES:

                        tracker = None
                        anchor = None

                        candidate_start = None
                        first_candidate = None

                        movement = "NONE"
                        last_movement = "NONE"

                        phase = "WAIT_OBJECT"

                        print(
                            "[OBJECT LOST - AUTO REACQUIRE]",
                            flush=True
                        )

            # ==================================
            # DRAW DETECTION ZONE
            # ==================================

            zone_color = (
                (0, 200, 255)
                if phase != "TRACKING"
                else (140, 140, 140)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                zone_color,
                2
            )

            cv2.putText(
                frame,
                "AUTO DETECTION ZONE",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                zone_color,
                2
            )

            if display_box is not None:

                bx, by, bw, bh = display_box

                cv2.rectangle(
                    frame,
                    (bx, by),
                    (bx + bw, by + bh),
                    (0, 255, 0),
                    3
                )

            # ==================================
            # STATUS OVERLAY
            # ==================================

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (0, 0),
                (width, 85),
                (15, 25, 35),
                -1
            )

            frame = cv2.addWeighted(
                overlay,
                0.85,
                frame,
                0.15,
                0
            )

            draw_text(
                frame,
                status,
                32,
                (0, 255, 0)
            )

            draw_text(
                frame,
                f"MOVEMENT: {movement}",
                65,
                (0, 255, 255)
            )

            draw_text(
                frame,
                "AUTO TRACKING - NO SOCKET COMMANDS",
                height - 45
            )

            draw_text(
                frame,
                "R: RECALIBRATE | Q: QUIT",
                height - 15
            )

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("r"):

                phase = "CALIBRATING"

                calibration_start = time.monotonic()

                background = None

                tracker = None
                anchor = None

                candidate_start = None
                first_candidate = None

                lost_count = 0

                movement = "NONE"
                last_movement = "NONE"

                print(
                    "[RECALIBRATION STARTED]",
                    flush=True
                )

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
