"""LifeLink AAC - Face Identification: shared helpers (detection, crop, paths).

Method: OpenCV Haar cascade (face detection) + LBPH (Local Binary Pattern Histograms) face recognizer.
Both come with opencv-contrib-python: no model downloads, works offline on a normal laptop CPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
FACES_DIR = ROOT / "faces"            # faces/<user_id>/*.png  (enrolled face crops)
MODEL_DIR = ROOT / "model"            # model/lbph.yml + model/labels.json (after train.py)
OUTPUT_DIR = ROOT / "output"          # output/identity.json (last captured UserID)
USERS_FILE = ROOT / "users.json"      # user_id -> name, role, room, language (fictional demo data)
FACE_SIZE = (200, 200)

# LBPH returns a DISTANCE: lower = more similar. Above this value the face is "Unknown".
# Starting value only: tune it with train.py's self-check and live tests, then write the final value in the report.
THRESHOLD = 55.0

# The detector file is bundled in this folder because OpenCV 5 no longer ships it in cv2.data.
_CASCADE_FILE = ROOT / "haarcascade_frontalface_default.xml"
_cascade = cv2.CascadeClassifier(str(_CASCADE_FILE))
if _cascade.empty():
    raise SystemExit(f"Face detector not loaded: {_CASCADE_FILE} is missing or damaged.")
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def check_contrib() -> None:
    if not hasattr(cv2, "face"):
        raise SystemExit("cv2.face is missing. Run:  pip install opencv-contrib-python")


def detect_faces(gray):
    """Return face boxes (x, y, w, h), largest first."""
    faces = _cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80))
    return sorted([tuple(map(int, f)) for f in faces], key=lambda b: b[2] * b[3], reverse=True)


def prepare(gray, box):
    """Crop a face box, equalise the light (CLAHE) and resize to FACE_SIZE."""
    x, y, w, h = box
    face = gray[y:y + h, x:x + w]
    return _clahe.apply(cv2.resize(face, FACE_SIZE))


def load_users() -> dict:
    data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def valid_user_id(user_id: str) -> bool:
    import re
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", user_id))   # same rule as the LifeLink server
