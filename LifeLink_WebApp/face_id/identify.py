"""Capture the user ID by face (live camera or one photo).

  python identify.py                      # webcam: shows name + distance; captures the ID after a stable match
  python identify.py --image photo.jpg    # one photo (testing without the camera)
  python identify.py --once --headless --timeout 8   # used by the LifeLink app (no window): prints one "[FACE] {...}" line

Output for integration: output/identity.json
  {"user_id": "Patient_001", "identified": true, "distance": 41.2, "room": "204", "language": "ar", ...}
Unknown face -> {"user_id": "Guest", "identified": false, ...}
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from datetime import datetime

import cv2

from face_common import MODEL_DIR, OUTPUT_DIR, THRESHOLD, check_contrib, detect_faces, load_users, prepare

STABLE_FRAMES = 10        # same result this many frames in a row -> captured (avoids one-frame mistakes)
TEAL, CORAL, WHITE = (148, 165, 18), (94, 107, 255), (255, 255, 255)


def load_model():
    check_contrib()
    if not (MODEL_DIR / "lbph.yml").exists():
        raise SystemExit("No model yet. Run: python train.py")
    rec = cv2.face.LBPHFaceRecognizer_create()
    rec.read(str(MODEL_DIR / "lbph.yml"))
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    return rec, {int(k): v for k, v in labels.items()}


def classify(rec, labels, gray, box, threshold):
    label, dist = rec.predict(prepare(gray, box))
    return (labels[label] if dist <= threshold else "Guest"), float(dist)


def identity_record(user_id: str, dist: float, room_default: str) -> dict:
    users = load_users()
    info = users.get(user_id, {})
    return {"user_id": user_id, "identified": user_id != "Guest", "distance": round(dist, 1),
            "name": info.get("name", "Unknown person" if user_id == "Guest" else user_id),
            "role": info.get("role", "patient"), "room": info.get("room") or room_default,
            "language": info.get("language", "en"), "input_mode": info.get("input_mode", "hand"),
            "method": "face_lbph", "time": datetime.now().isoformat(timespec="seconds")}


def save(record: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "identity.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print("UserID captured:", json.dumps(record, ensure_ascii=False))


def send(record: dict, host: str, port: int) -> None:
    """Send to the LifeLink TCP server as a 'vision' client. The server needs the small
    'face_identity' handler from INTEGRATION_FOR_MOHAMED.md; without it, it answers with an error (harmless)."""
    room = record["room"] if str(record["room"]).isdigit() else "204"
    try:
        with socket.create_connection((host, port), timeout=3) as s:
            hello = {"type": "hello", "role": "vision", "room": room,
                     "key": os.environ.get("LIFELINK_VISION_KEY", "vision-demo"), "user_id": record["user_id"],
                     "lang": record["language"] if record["language"] in ("en", "ar") else "en"}
            s.sendall((json.dumps(hello) + "\n").encode())
            s.sendall((json.dumps({"type": "face_identity", **record}) + "\n").encode())
            time.sleep(0.3)
            s.settimeout(1)
            try:
                print("Server:", s.recv(4096).decode(errors="replace").strip()[:300])
            except socket.timeout:
                pass
    except OSError as exc:
        print("Could not reach the LifeLink server:", exc)


def run_image(path, rec, labels, threshold, room):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit("Cannot read image: " + path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if not faces:
        raise SystemExit("No face found in the image.")
    user, dist = classify(rec, labels, gray, faces[0], threshold)
    return identity_record(user, dist, room)


def run_camera(rec, labels, threshold, room, camera, once=False, headless=False, timeout=None):
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Camera not opened. Close other apps using it or try --camera 1")
    last, streak, captured = None, 0, None
    started, saw_face = time.monotonic(), False
    while True:
        if timeout and time.monotonic() - started > timeout:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        if faces:
            saw_face = True
            user, dist = classify(rec, labels, gray, faces[0], threshold)
            streak = streak + 1 if user == last else 1
            last = user
            x, y, w, h = faces[0]
            color = TEAL if user != "Guest" else CORAL
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{user}  d={dist:.0f}", (x, max(30, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            if streak >= STABLE_FRAMES and (captured is None or captured["user_id"] != user):
                captured = identity_record(user, dist, room)
                save(captured)
                if once:
                    break
        else:
            last, streak = None, 0
            cv2.putText(frame, "No face - look at the camera", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, CORAL, 2)
        if captured:
            msg = (f"USER ID CAPTURED: {captured['user_id']}  (Room {captured['room']})" if captured["identified"]
                   else "Unknown face -> Guest")
            cv2.putText(frame, msg, (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        TEAL if captured["identified"] else CORAL, 2)
        if headless:
            continue
        cv2.imshow("LifeLink - Face Identification  (q = quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    if not headless:
        cv2.destroyAllWindows()
    if captured is None and once:
        captured = {"user_id": "Guest", "identified": False, "distance": None,
                    "reason": "no_stable_match" if saw_face else "no_face", "method": "face_lbph",
                    "time": datetime.now().isoformat(timespec="seconds")}
    return captured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="identify one photo instead of the camera")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="LBPH distance limit (lower = stricter)")
    ap.add_argument("--room", default="204", help="room used for a Guest")
    ap.add_argument("--send", action="store_true", help="also send the ID to the LifeLink socket server")
    ap.add_argument("--once", action="store_true", help="stop after the first stable result (used by the app)")
    ap.add_argument("--headless", action="store_true", help="no preview window (used by the app)")
    ap.add_argument("--timeout", type=float, default=None, help="give up after this many seconds")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5050)
    a = ap.parse_args()
    rec, labels = load_model()
    record = (run_image(a.image, rec, labels, a.threshold, a.room) if a.image
              else run_camera(rec, labels, a.threshold, a.room, a.camera, a.once, a.headless, a.timeout))
    if a.image:
        save(record)
    if a.once:
        print("[FACE] " + json.dumps(record or {"user_id": "Guest", "identified": False}, ensure_ascii=False), flush=True)
    if record and a.send:
        send(record, a.host, a.port)


if __name__ == "__main__":
    main()
