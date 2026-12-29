
import json
from pathlib import Path
from dollarpy import Point, Template, Recognizer

FOLDER = Path("gesture_samples")
MIN_SCORE = 0.40
MIN_MOVEMENT = 0.15


def load_sample(filename):
    data = json.loads(
        (FOLDER / filename).read_text(encoding="utf-8")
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
training_files = [
    ("SWIPE_NEXT", "NEXT_01.json"),
    ("SWIPE_PREVIOUS", "PREVIOUS_01.json"),
    ("SWIPE_UP", "CONFIRM_01.json"),
]

templates = []
landmarks = set()

for name, filename in training_files:
    data, points = load_sample(filename)
    templates.append(Template(name, points))
    landmarks.add(data.get("landmark"))

recognizer = Recognizer(templates)


def test(filename, expected):
    data, points = load_sample(filename)

    if data.get("landmark") not in landmarks or len(landmarks) != 1:
        print(filename, "LANDMARK MISMATCH")
        return

    gesture, score = recognizer.recognize(points)

    raw = data["points"]

    dx = float(raw[-1]["x"]) - float(raw[0]["x"])
    dy = float(raw[-1]["y"]) - float(raw[0]["y"])

    jumps = [
        max(
            abs(float(b["x"]) - float(a["x"])),
            abs(float(b["y"]) - float(a["y"])),
        )
        for a, b in zip(raw, raw[1:])
    ]
    max_jump = max(jumps, default=0)

    # Reject low-confidence or unstable tracking.
    if (
        gesture is None
        or score < MIN_SCORE
        or max_jump > 0.22
    ):
        detected = "UNKNOWN"

    elif abs(dx) > abs(dy) * 1.25:
        if dx >= MIN_MOVEMENT:
            detected = "NEXT"
        elif dx <= -MIN_MOVEMENT:
            detected = "PREVIOUS"
        else:
            detected = "UNKNOWN"

    elif abs(dy) > abs(dx) * 1.25:
        if dy <= -MIN_MOVEMENT:
            detected = "CONFIRM"
        else:
            detected = "UNKNOWN"

    else:
        detected = "UNKNOWN"

    print("\nFILE:", filename)
    print("DOLLARPY:", gesture)
    print("SCORE:", round(score, 3))
    print("DX:", round(dx, 3))
    print("DY:", round(dy, 3))
    print("MAX FRAME JUMP:", round(max_jump, 3))
    print("DETECTED:", detected)
    print("EXPECTED:", expected)
    print(
        "RESULT:",
        "PASSED" if detected == expected else "FAILED"
    )


test("NEXT_02.json", "NEXT")
test("PREVIOUS_02.json", "PREVIOUS")
test("CONFIRM_02.json", "CONFIRM")
