
import json
from pathlib import Path
from dollarpy import Point, Template, Recognizer

FOLDER = Path("gesture_samples")

MIN_SCORE = 0.40
MIN_MOVEMENT = 0.15
MAX_JUMP = 0.22

GESTURES = [
    "NEXT",
    "PREVIOUS",
    "CONFIRM",
    "BACK",
]


def load_sample(filename):
    path = FOLDER / filename

    data = json.loads(
        path.read_text(encoding="utf-8")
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


# Training templates
templates = []
training_landmark = None

for gesture in GESTURES:
    data, points = load_sample(
        f"{gesture}_01.json"
    )

    landmark = data.get("landmark")

    if training_landmark is None:
        training_landmark = landmark

    if landmark != training_landmark:
        raise ValueError(
            f"Landmark mismatch: {gesture}"
        )

    templates.append(
        Template(gesture, points)
    )

recognizer = Recognizer(templates)


def classify(data, points):

    if data.get("landmark") != training_landmark:
        return "UNKNOWN", None, 0, 0, 0, 0

    gesture, score = recognizer.recognize(
        points
    )

    raw = data["points"]

    dx = (
        float(raw[-1]["x"])
        - float(raw[0]["x"])
    )

    dy = (
        float(raw[-1]["y"])
        - float(raw[0]["y"])
    )

    jumps = [
        max(
            abs(float(b["x"]) - float(a["x"])),
            abs(float(b["y"]) - float(a["y"])),
        )
        for a, b in zip(raw, raw[1:])
    ]

    max_jump = max(jumps, default=0)

    # Reject low-similarity or unstable gestures.
    if (
        gesture is None
        or score < MIN_SCORE
        or max_jump > MAX_JUMP
    ):
        detected = "UNKNOWN"

    # Horizontal gestures
    elif abs(dx) > abs(dy) * 1.25:

        if dx >= MIN_MOVEMENT:
            detected = "NEXT"

        elif dx <= -MIN_MOVEMENT:
            detected = "PREVIOUS"

        else:
            detected = "UNKNOWN"

    # Vertical gestures
    elif abs(dy) > abs(dx) * 1.25:

        if dy <= -MIN_MOVEMENT:
            detected = "CONFIRM"

        elif dy >= MIN_MOVEMENT:
            detected = "BACK"

        else:
            detected = "UNKNOWN"

    else:
        detected = "UNKNOWN"

    return (
        detected,
        gesture,
        score,
        dx,
        dy,
        max_jump,
    )


passed = 0

for expected in GESTURES:

    filename = (
        "BACK_03.json"
        if expected == "BACK"
        else f"{expected}_02.json"
    )

    data, points = load_sample(filename)

    (
        detected,
        gesture,
        score,
        dx,
        dy,
        max_jump,
    ) = classify(data, points)

    success = detected == expected

    if success:
        passed += 1

    print("\n--------------------------")
    print("FILE:", filename)
    print("DOLLARPY TEMPLATE:", gesture)
    print("SIMILARITY:", round(score, 3))
    print("DX:", round(dx, 3))
    print("DY:", round(dy, 3))
    print("MAX FRAME JUMP:", round(max_jump, 3))
    print("DETECTED:", detected)
    print("EXPECTED:", expected)

    print(
        "RESULT:",
        "PASSED" if success else "FAILED"
    )


print("\n==========================")
print(f"TOTAL: {passed}/4 PASSED")
print("==========================")

print("\n===== UNKNOWN GESTURE TEST =====")

data, points = load_sample("UNKNOWN_01.json")

detected, gesture, score, dx, dy, max_jump = classify(
    data, points
)

print("DOLLARPY:", gesture)
print("SCORE:", round(score, 3))
print("DX:", round(dx, 3))
print("DY:", round(dy, 3))
print("DETECTED:", detected)
print("EXPECTED: UNKNOWN")
print(
    "RESULT:",
    "PASSED" if detected == "UNKNOWN" else "FAILED"
)
