import json
from pathlib import Path
from dollarpy import Point, Template, Recognizer


def load_points(filename):
    path = Path("gesture_samples") / filename

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    points = [
        Point(
            float(p["x"]),
            float(p["y"]),
            int(p.get("stroke_id", 1))
        )
        for p in data["points"]
    ]

    if len(points) < 12:
        raise ValueError("Too few gesture points")

    return points, data


# Training sample
train_points, train_data = load_points(
    "NEXT_01.json"
)

# New independent test sample
test_points, test_data = load_points(
    "NEXT_02.json"
)

# Ensure both recordings used the same landmark
if train_data.get("landmark") != test_data.get("landmark"):
    raise ValueError(
        "Landmark mismatch between recordings"
    )

# Create the NEXT template
next_template = Template(
    "NEXT",
    train_points
)

# Create DollarPy recognizer
recognizer = Recognizer([
    next_template
])

# Classify the new movement
result = recognizer.recognize(
    test_points
)

movement = (
    test_data["points"][-1]["x"]
    - test_data["points"][0]["x"]
)

print("TRAINING POINTS:", len(train_points))
print("TEST POINTS:", len(test_points))
print("DOLLARPY RESULT:", result)
print("HORIZONTAL MOVEMENT:", round(movement, 3))

if result[0] == "NEXT" and movement >= 0.10:
    print("NEXT TEST: PASSED")
else:
    print("NEXT TEST: FAILED")