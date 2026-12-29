
import json
from pathlib import Path
from dollarpy import Point, Template, Recognizer

FOLDER = Path("gesture_samples")

# Experimental thresholds - not final
MIN_SCORE = 0.40
MIN_MOVEMENT = 0.15


def load_sample(filename):
    data = json.loads(
        (FOLDER / filename).read_text(
            encoding="utf-8"
        )
    )

    points = [
        Point(
            float(p["x"]),
            float(p["y"]),
            int(p.get("stroke_id", 1)),
        )
        for p in data["points"]
    ]

    return data, points


# Training samples
next_train, next_points = load_sample("NEXT_01.json")
prev_train, prev_points = load_sample("PREVIOUS_01.json")

# DollarPy shape recognizer
recognizer = Recognizer([
    Template("SWIPE_NEXT", next_points),
    Template("SWIPE_PREVIOUS", prev_points),
])


def test_gesture(filename, expected):
    data, points = load_sample(filename)

    if data.get("landmark") != next_train.get("landmark"):
        print(filename, "LANDMARK MISMATCH")
        return

    if data.get("landmark") != prev_train.get("landmark"):
        print(filename, "LANDMARK MISMATCH")
        return

    gesture, score = recognizer.recognize(points)

    # Temporal direction from MediaPipe recording
    movement = (
        float(data["points"][-1]["x"])
        - float(data["points"][0]["x"])
    )

    # DollarPy verifies the swipe shape.
    # Direction determines the command.
    if gesture is None or score < MIN_SCORE:
        detected = "UNKNOWN"

    elif movement >= MIN_MOVEMENT:
        detected = "NEXT"

    elif movement <= -MIN_MOVEMENT:
        detected = "PREVIOUS"

    else:
        detected = "UNKNOWN"

    print("\nFILE:", filename)
    print("DOLLARPY TEMPLATE:", gesture)
    print("SIMILARITY:", round(score, 3))
    print("MOVEMENT:", round(movement, 3))
    print("DETECTED:", detected)
    print("EXPECTED:", expected)
    print(
        "RESULT:",
        "PASSED" if detected == expected else "FAILED"
    )


test_gesture("NEXT_02.json", "NEXT")
test_gesture("PREVIOUS_02.json", "PREVIOUS")
