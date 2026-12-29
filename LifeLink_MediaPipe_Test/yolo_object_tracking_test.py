
import time

import cv2
import numpy as np
from ultralytics import YOLO


CAMERA_INDEX = 0
MODEL_NAME = "yolo26n.pt"
WINDOW = "LifeLink - YOLO + OpenCV"

ACQUIRE_ZONE = (0.60, 0.43, 0.93, 0.86)

CALIBRATION_SECONDS = 3.0
ACQUIRE_HOLD = 0.65
LOST_FRAMES = 8

MIN_AREA = 650
DIFFERENCE_THRESHOLD = 38

ALLOWED_OBJECTS = {
    "bottle",
    "cup",
    "cell phone",
    "remote",
    "book",
    "mouse",
    "keyboard",
    "scissors",
    "toothbrush",
    "sports ball",
    "spoon",
    "fork",
    "bowl",
    "banana",
    "apple",
    "orange"
}


def make_tracker():

    for parent in (
        cv2,
        getattr(cv2, "legacy", None)
    ):

        if parent is None:
            continue

        for name in (
            "TrackerCSRT_create",
            "TrackerKCF_create",
            "TrackerMIL_create"
        ):

            constructor = getattr(
                parent,
                name,
                None
            )

            if constructor is not None:
                return constructor()

    raise RuntimeError(
        "No compatible OpenCV tracker found"
    )


def rectangle(zone, width, height):

    return (
        int(zone[0] * width),
        int(zone[1] * height),
        int(zone[2] * width),
        int(zone[3] * height)
    )


def center(box):

    x, y, w, h = box

    return (
        x + w / 2,
        y + h / 2
    )


def similar(first, second, width, height):

    if first is None or second is None:
        return False

    ax, ay = center(first)
    bx, by = center(second)

    a1 = first[2] * first[3]
    a2 = second[2] * second[3]

    return (
        abs(ax - bx) < width * 0.07
        and abs(ay - by) < height * 0.07
        and 0.45 <= a2 / max(a1, 1) <= 2.0
    )


def snapshot_zone(frame, zone):

    x1, y1, x2, y2 = zone

    return cv2.GaussianBlur(
        frame[y1:y2, x1:x2],
        (9, 9),
        0
    )


def detect_unknown(frame, background, zone):

    x1, y1, x2, y2 = zone

    current = snapshot_zone(
        frame,
        zone
    )

    difference = cv2.absdiff(
        current,
        background
    )

    gray = np.max(
        difference,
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

    zone_area = (
        (x2 - x1) * (y2 - y1)
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        bx, by, bw, bh = cv2.boundingRect(
            contour
        )

        if not (
            MIN_AREA <= area <= zone_area * 0.55
        ):
            continue

        if bw < 28 or bh < 25:
            continue

        if not 0.18 <= bw / bh <= 6.0:
            continue

        if area / (bw * bh) < 0.18:
            continue

        candidates.append(
            (
                area,
                (x1 + bx, y1 + by, bw, bh)
            )
        )

    return max(
        candidates,
        default=(None, None),
        key=lambda item: item[0]
    )[1]


def detect_yolo(model, frame, zone):

    h, w = frame.shape[:2]

    zx1, zy1, zx2, zy2 = zone

    result = model.predict(
        frame,
        imgsz=416,
        conf=0.35,
        device="cpu",
        verbose=False
    )[0]

    best = None
    best_score = -1.0

    for detection in result.boxes:

        class_id = int(
            detection.cls[0].item()
        )

        label = result.names[class_id]

        confidence = float(
            detection.conf[0].item()
        )

        x1, y1, x2, y2 = map(
            int,
            detection.xyxy[0].tolist()
        )

        if label == "person":
            continue

        if label not in ALLOWED_OBJECTS:
            continue

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if not (
            zx1 <= cx <= zx2
            and zy1 <= cy <= zy2
        ):
            continue

        bw = x2 - x1
        bh = y2 - y1

        if bw < 25 or bh < 25:
            continue

        if bw * bh > 0.25 * w * h:
            continue

        if confidence > best_score:

            best_score = confidence

            best = (
                (x1, y1, bw, bh),
                label,
                confidence
            )

    return best


def draw(frame, text, y, color=(255, 255, 255)):

    cv2.putText(
        frame,
        text,
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        color,
        2,
        cv2.LINE_AA
    )


def main():

    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap.release()

        cap = cv2.VideoCapture(
            CAMERA_INDEX
        )

    if not cap.isOpened():

        raise RuntimeError(
            "Camera unavailable. "
            "Close the other camera programs."
        )

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL
    )

    phase = "CALIBRATING"

    calibration_at = time.monotonic()

    background = None
    candidate_at = None
    previous_candidate = None

    tracker = None

    label = "NONE"
    source = "NONE"
    confidence = 0.0

    anchor = None
    initial_box = None
    lost = 0

    print(
        "[START] LifeLink YOLO + OpenCV",
        flush=True
    )

    print(
        "NO SOCKET COMMANDS",
        flush=True
    )

    print(
        "Keep detection zone empty during calibration.",
        flush=True
    )

    print(
        "Then place an object in the zone.",
        flush=True
    )

    print(
        "R = Recalibrate | Q = Quit",
        flush=True
    )

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame = cv2.flip(
                frame,
                1
            )

            clean = frame.copy()

            height, width = frame.shape[:2]

            zone = rectangle(
                ACQUIRE_ZONE,
                width,
                height
            )

            x1, y1, x2, y2 = zone

            now = time.monotonic()

            box = None
            status = ""
            movement = "NONE"

            if phase == "CALIBRATING":

                remaining = (
                    CALIBRATION_SECONDS
                    - (now - calibration_at)
                )

                status = (
                    f"KEEP ZONE EMPTY: "
                    f"{max(0, remaining):.1f}s"
                )

                if remaining <= 0:

                    background = snapshot_zone(
                        clean,
                        zone
                    )

                    phase = "ACQUIRE"

                    print(
                        "[BACKGROUND READY]",
                        flush=True
                    )

            elif phase == "ACQUIRE":

                found = detect_yolo(
                    model,
                    clean,
                    zone
                )

                if found is not None:

                    candidate, new_label, new_conf = found

                    new_source = "YOLO"

                else:

                    candidate = detect_unknown(
                        clean,
                        background,
                        zone
                    )

                    new_label = "Unknown object"
                    new_conf = 0.0

                    new_source = "OpenCV fallback"

                status = "PLACE OBJECT IN YELLOW ZONE"

                if candidate is None:

                    candidate_at = None
                    previous_candidate = None

                else:

                    box = candidate

                    if not similar(
                        previous_candidate,
                        candidate,
                        width,
                        height
                    ):

                        candidate_at = now
                        previous_candidate = candidate

                    else:

                        duration = now - candidate_at

                        status = (
                            f"HOLD STILL: "
                            f"{duration:.1f}/"
                            f"{ACQUIRE_HOLD:.1f}s"
                        )

                        if duration >= ACQUIRE_HOLD:

                            tracker = make_tracker()

                            tracker.init(
                                clean,
                                tuple(map(int, candidate))
                            )

                            anchor = center(candidate)
                            initial_box = candidate

                            source = new_source
                            label = new_label
                            confidence = new_conf

                            lost = 0
                            phase = "TRACKING"

                            print(
                                f"[ACQUIRED] {label} "
                                f"via {source} | "
                                f"confidence={confidence:.2f}",
                                flush=True
                            )

            elif phase == "TRACKING":

                found, tracked = tracker.update(
                    clean
                )

                valid = False

                if found:

                    x, y, bw, bh = map(
                        int,
                        tracked
                    )

                    area = bw * bh

                    initial_area = (
                        initial_box[2] * initial_box[3]
                    )

                    valid = (
                        bw >= 25
                        and bh >= 25
                        and x >= 0
                        and y >= 0
                        and x + bw <= width
                        and y + bh <= height
                        and initial_area * 0.30
                        <= area
                        <= initial_area * 3.5
                    )

                if valid:

                    lost = 0

                    box = (
                        x,
                        y,
                        bw,
                        bh
                    )

                    cx, cy = center(box)

                    dx = (
                        cx - anchor[0]
                    ) / width

                    dy = (
                        cy - anchor[1]
                    ) / height

                    if (
                        abs(dx) > 0.12
                        and abs(dx) > abs(dy) * 1.25
                    ):

                        movement = (
                            "RIGHT" if dx > 0 else "LEFT"
                        )

                    elif (
                        abs(dy) > 0.12
                        and abs(dy) > abs(dx) * 1.25
                    ):

                        movement = (
                            "DOWN" if dy > 0 else "UP"
                        )

                    else:

                        movement = "STILL / CENTER"

                    status = (
                        f"TRACKING: {label} ({source})"
                    )

                else:

                    lost += 1

                    status = "TRACKING LOST..."

                    if lost >= LOST_FRAMES:

                        print(
                            "[LOST] Automatic reacquisition",
                            flush=True
                        )

                        tracker = None

                        candidate_at = None
                        previous_candidate = None

                        phase = "ACQUIRE"

                        label = "NONE"
                        source = "NONE"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 220, 255),
                2
            )

            cv2.putText(
                frame,
                "AUTO ACQUIRE ZONE",
                (x1, max(110, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 220, 255),
                2
            )

            if box is not None:

                bx, by, bw, bh = map(
                    int,
                    box
                )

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
                (width, 100),
                (15, 25, 35),
                -1
            )

            draw(
                frame,
                status,
                26,
                (0, 255, 0)
            )

            draw(
                frame,
                f"MOVEMENT: {movement}",
                54,
                (0, 255, 255)
            )

            draw(
                frame,
                "YOLO + OpenCV | NO SOCKET COMMANDS",
                84
            )

            draw(
                frame,
                "R: RECALIBRATE | Q: QUIT",
                height - 12
            )

            cv2.imshow(
                WINDOW,
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):

                phase = "CALIBRATING"

                calibration_at = time.monotonic()

                background = None

                candidate_at = None
                previous_candidate = None

                tracker = None

                label = "NONE"
                source = "NONE"

                print(
                    "[RECALIBRATION STARTED]",
                    flush=True
                )

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
