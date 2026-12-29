"""Enroll a user: save face crops to faces/<user_id>/.

Webcam (default): looks at the camera and saves a crop every 0.3 s while exactly one face is visible.
  python enroll.py --user Patient_001
Photos (for teammates who are not here, WITH THEIR PERMISSION): every face found in the images.
  python enroll.py --user Patient_002 --images C:\\path\\to\\photos
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from face_common import FACES_DIR, check_contrib, detect_faces, load_users, prepare, valid_user_id


def next_index(folder: Path) -> int:
    nums = [int(p.stem) for p in folder.glob("*.png") if p.stem.isdigit()]
    return max(nums, default=0) + 1


def from_camera(user: str, folder: Path, count: int, camera: int) -> int:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Camera not opened. Close other apps using it or try --camera 1")
    saved, last, i = 0, 0.0, next_index(folder)
    tips = ["Look straight", "Turn a little left", "Turn a little right", "Chin up a little", "Chin down a little"]
    while saved < count:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        msg, color = "No face - look at the camera", (94, 107, 255)
        if len(faces) > 1:
            msg = "Only ONE face please"
        elif len(faces) == 1:
            x, y, w, h = faces[0]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (148, 165, 18), 2)
            msg, color = f"{tips[(saved // 6) % len(tips)]}  ({saved}/{count})", (148, 165, 18)
            if time.time() - last > 0.3:
                cv2.imwrite(str(folder / f"{i:03d}.png"), prepare(gray, faces[0]))
                saved, i, last = saved + 1, i + 1, time.time()
        cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"Enrolling {user}  (q = stop)", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("LifeLink - Face Enrollment", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return saved


def from_images(folder: Path, images: Path) -> int:
    saved, i = 0, next_index(folder)
    for path in sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
        img = cv2.imread(str(path))
        if img is None:
            print("  skipped (cannot read):", path.name)
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        if not faces:
            print("  no face found:", path.name)
            continue
        face = prepare(gray, faces[0])                                   # largest face only
        cv2.imwrite(str(folder / f"{i:03d}.png"), face)
        cv2.imwrite(str(folder / f"{i + 1:03d}.png"), cv2.flip(face, 1))  # + mirror: helps when photos are few
        saved, i = saved + 2, i + 2
        print("  saved:", path.name)
    return saved


def main():
    check_contrib()
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="user_id from users.json, e.g. Patient_001")
    ap.add_argument("--count", type=int, default=30, help="face crops to save from the camera")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--images", help="folder of photos instead of the camera")
    a = ap.parse_args()
    if not valid_user_id(a.user):
        raise SystemExit("user_id: letters, digits, _ and - only")
    if a.user not in load_users():
        print(f"Note: {a.user} is not in users.json yet - add it so the app knows the room and language.")
    folder = FACES_DIR / a.user
    folder.mkdir(parents=True, exist_ok=True)
    n = from_images(folder, Path(a.images)) if a.images else from_camera(a.user, folder, a.count, a.camera)
    total = len(list(folder.glob("*.png")))
    print(f"Saved {n} new face crops for {a.user} (total {total}). Next: python train.py")


if __name__ == "__main__":
    main()
