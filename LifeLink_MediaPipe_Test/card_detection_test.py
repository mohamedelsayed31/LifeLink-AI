
import cv2
import numpy as np


CAMERA_INDEX = 0

MIN_AREA = 2500
MIN_WIDTH = 40
MIN_HEIGHT = 40

DETECTION_FRAMES = 4
LOST_FRAMES = 8


def detect_red_card(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    lower_red_1 = np.array([0, 100, 70])
    upper_red_1 = np.array([10, 255, 255])

    lower_red_2 = np.array([170, 100, 70])
    upper_red_2 = np.array([179, 255, 255])

    mask1 = cv2.inRange(
        hsv,
        lower_red_1,
        upper_red_1
    )

    mask2 = cv2.inRange(
        hsv,
        lower_red_2,
        upper_red_2
    )

    mask = cv2.bitwise_or(
        mask1,
        mask2
    )

    kernel = np.ones(
        (5, 5),
        dtype=np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_card = None
    best_area = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(
            contour
        )

        if w < MIN_WIDTH or h < MIN_HEIGHT:
            continue

        aspect_ratio = w / float(h)

        if not 0.45 <= aspect_ratio <= 2.6:
            continue

        rectangularity = area / float(w * h)

        if rectangularity < 0.55:
            continue

        if area > best_area:

            best_area = area

            center_x = x + w // 2
            center_y = y + h // 2

            best_card = {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "center_x": center_x,
                "center_y": center_y,
                "area": area
            }

    return best_card, mask


def main():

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
            "Cannot open webcam"
        )

    detected_frames = 0
    lost_frames = 0

    card_visible = False

    print("=" * 45)
    print("LifeLink - Real Control Card Test")
    print("=" * 45)

    print("Show a RED card to the camera.")
    print("Move it left and right.")
    print("Press Q to quit.")
    print("DRY RUN - NO SOCKET COMMANDS\n")

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                print("Camera frame unavailable")
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            card, mask = detect_red_card(
                frame
            )

            if card is not None:

                detected_frames += 1
                lost_frames = 0

                x = card["x"]
                y = card["y"]

                w = card["w"]
                h = card["h"]

                cx = card["center_x"]
                cy = card["center_y"]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    3
                )

                cv2.circle(
                    frame,
                    (cx, cy),
                    8,
                    (0, 255, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    f"CARD CENTER: {cx}, {cy}",
                    (15, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                if (
                    detected_frames >= DETECTION_FRAMES
                    and not card_visible
                ):

                    card_visible = True

                    print(
                        "[CARD DETECTED]",
                        flush=True
                    )

            else:

                detected_frames = 0
                lost_frames += 1

                if (
                    lost_frames >= LOST_FRAMES
                    and card_visible
                ):

                    card_visible = False

                    print(
                        "[CARD LOST]",
                        flush=True
                    )

            status = (
                "RED CARD DETECTED"
                if card_visible
                else "SHOW RED CARD"
            )

            color = (
                (0, 255, 0)
                if card_visible
                else (0, 165, 255)
            )

            cv2.putText(
                frame,
                status,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                "TRACKING TEST - NO COMMANDS SENT",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "LifeLink - Control Card Detection",
                frame
            )

            cv2.imshow(
                "LifeLink - Red Color Mask",
                mask
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
