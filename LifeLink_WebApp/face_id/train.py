"""Train the LBPH face recognizer from faces/<user_id>/*.png and run a quick self-check.

  python train.py
Writes model/lbph.yml and model/labels.json, and output/train_report.md (real numbers for the report).
Self-check: 1 of every 5 crops per user is held out, the model is trained on the rest, and the held-out
crops are identified. Then the final model is trained on ALL crops.
"""
from __future__ import annotations

import json
from datetime import datetime

import cv2
import numpy as np

from face_common import FACES_DIR, MODEL_DIR, OUTPUT_DIR, THRESHOLD, check_contrib


def load():
    users = sorted(p.name for p in FACES_DIR.iterdir() if p.is_dir() and any(p.glob("*.png")))
    data = []
    for label, user in enumerate(users):
        for img in sorted((FACES_DIR / user).glob("*.png")):
            g = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                data.append((label, user, g))
    return users, data


def train(items):
    rec = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    rec.train([g for _, _, g in items], np.array([l for l, _, _ in items], dtype=np.int32))
    return rec


def main():
    check_contrib()
    if not FACES_DIR.exists():
        raise SystemExit("No faces/ folder. Run enroll.py first.")
    users, data = load()
    if not data:
        raise SystemExit("No face crops found. Run enroll.py first.")
    counts = {u: sum(1 for _, x, _ in data if x == u) for u in users}

    # quick self-check (held-out crops of enrolled users)
    test = [d for k, d in enumerate(data) if k % 5 == 4]
    fit = [d for k, d in enumerate(data) if k % 5 != 4]
    lines = []
    if test and len(fit) >= 2:
        rec = train(fit)
        correct = accepted = 0
        dists = []
        for label, user, g in test:
            pred, dist = rec.predict(g)
            dists.append(dist)
            ok = dist <= THRESHOLD
            accepted += ok
            correct += ok and pred == label
        lines += [f"Self-check on {len(test)} held-out crops of enrolled users (threshold {THRESHOLD}):",
                  f"- identified correctly: {correct}/{len(test)} = {100 * correct / len(test):.1f}%",
                  f"- accepted (distance <= threshold): {accepted}/{len(test)}",
                  f"- LBPH distance: min {min(dists):.1f}, median {float(np.median(dists)):.1f}, max {max(dists):.1f}",
                  "Note: held-out crops come from the same sessions, so this is optimistic. "
                  "Test 'Unknown' live with a person (or photo) that was not enrolled."]

    rec = train(data)
    MODEL_DIR.mkdir(exist_ok=True)
    rec.write(str(MODEL_DIR / "lbph.yml"))
    (MODEL_DIR / "labels.json").write_text(json.dumps({str(i): u for i, u in enumerate(users)}, indent=2), encoding="utf-8")

    report = ["# LifeLink AAC - Face identification training report", "",
              f"Date: {datetime.now():%Y-%m-%d %H:%M}", "Method: Haar cascade detection + LBPH recognizer (OpenCV)", "",
              "Enrolled users and face crops:"] + [f"- {u}: {n}" for u, n in counts.items()] + [""] + lines
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "train_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print("\nModel saved to model/lbph.yml. Next: python identify.py")


if __name__ == "__main__":
    main()
