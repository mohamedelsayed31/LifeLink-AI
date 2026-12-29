
import time

from ultralytics import YOLO

import object_socket_test as lifelink


MODEL_NAME = "yolo26n.pt"

CONFIDENCE = 0.35

ALLOW_UNKNOWN_OBJECTS = False

SEND_COMMANDS = True

ALLOWED_OBJECTS = {
    "bottle",
    "cup",
    "cell phone",
    "remote",
    "book",
    "mouse",
    "keyboard",
    "sports ball",
    "spoon",
    "fork",
    "bowl",
    "banana",
    "apple",
    "orange"
}


model = YOLO(MODEL_NAME)

original_find_candidate = lifelink.find_candidate

original_send_command = lifelink.send_command

last_detection = {
    "name": None,
    "time": 0.0
}


def report_detection(name, confidence=None):

    now = time.monotonic()

    changed = name != last_detection["name"]

    elapsed = now - last_detection["time"]

    if changed or elapsed >= 4.0:

        if confidence is None:

            print(
                f"[OPENCV FALLBACK] {name}",
                flush=True
            )

        else:

            print(
                f"[YOLO CANDIDATE] {name} | "
                f"confidence={confidence:.2f}",
                flush=True
            )

        last_detection["name"] = name
        last_detection["time"] = now


def yolo_find_candidate(frame, background, zone):

    result = model.predict(
        frame,
        imgsz=416,
        conf=CONFIDENCE,
        device="cpu",
        verbose=False
    )[0]

    zx1, zy1, zx2, zy2 = zone

    frame_height, frame_width = frame.shape[:2]

    best_box = None
    best_name = None
    best_confidence = 0.0

    for detection in result.boxes:

        class_id = int(
            detection.cls[0].item()
        )

        name = result.names[class_id]

        confidence = float(
            detection.conf[0].item()
        )

        if name == "person":
            continue

        if name not in ALLOWED_OBJECTS:
            continue

        x1, y1, x2, y2 = map(
            int,
            detection.xyxy[0].tolist()
        )

        width = x2 - x1
        height = y2 - y1

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        if not (
            zx1 <= center_x <= zx2
            and zy1 <= center_y <= zy2
        ):
            continue

        if width < 25 or height < 25:
            continue

        if (
            width * height
            > frame_width * frame_height * 0.25
        ):
            continue

        if confidence > best_confidence:

            best_confidence = confidence

            best_name = name

            best_box = (
                x1,
                y1,
                width,
                height
            )

    if best_box is not None:

        report_detection(
            best_name,
            best_confidence
        )

        return best_box

    if ALLOW_UNKNOWN_OBJECTS:

        fallback = original_find_candidate(
            frame,
            background,
            zone
        )

        if fallback is not None:

            report_detection(
                "Unknown object"
            )

        return fallback

    return None


def controlled_send_command(sock, command):

    if not SEND_COMMANDS:

        print(
            f"[DRY RUN - NOT SENT] {command}",
            flush=True
        )

        return "DRY RUN"

    return original_send_command(
        sock,
        command
    )


def main():

    lifelink.find_candidate = yolo_find_candidate

    lifelink.send_command = controlled_send_command

    lifelink.ENABLE_CONFIRM_BACK = SEND_COMMANDS

    print("=" * 55)

    print("LifeLink - YOLO + OpenCV + TCP Socket")

    print("=" * 55)

    print("YOLO MODEL:", MODEL_NAME)

    print(
        "Unknown objects:",
        "ALLOWED" if ALLOW_UNKNOWN_OBJECTS
        else "DISABLED"
    )

    print(
        "Socket commands:",
        "ENABLED" if SEND_COMMANDS
        else "DRY RUN"
    )

    print(
        "NEXT / PREVIOUS / CONFIRM / BACK"
    )

    print(
        "Keep acquisition zone empty for 3 seconds"
    )

    print("=" * 55)

    lifelink.main()


if __name__ == "__main__":
    main()
