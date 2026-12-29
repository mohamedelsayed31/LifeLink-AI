"""Face identification -> LifeLink profile (Mazen, Phase IV item 1).

POST /api/profiles/face : the camera supervisor lends the webcam to face_id/identify.py,
then the recognised user_id is mapped to a profile through face_id/users.json (profile_id).
Identification selects a profile for convenience; it is NOT authentication.
"""
import json
import os
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from profile_api import local_only, profile_by_id

FACE_DIR = Path(__file__).resolve().parents[1] / "face_id"
USERS_FILE = FACE_DIR / "users.json"
FACES_DIR = FACE_DIR / "faces"
PENDING = "new-patient"      # photos taken before the new patient is registered
MIN_PHOTOS = 20


def _profile_link(user_id: str):
    try:
        users = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entry = users.get(user_id)
    return entry.get("profile_id") if isinstance(entry, dict) else None


def _save_link(profile_id: str, name: str | None):
    """Add (name) or remove (None) a patient in Mazen's users.json."""
    users = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    if name is None:
        users.pop(profile_id, None)
    else:
        users[profile_id] = {"name": name, "role": "patient", "room": "204", "language": "en",
                             "input_mode": "hand", "profile_id": profile_id}
    tmp = USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, USERS_FILE)


def _photos(user_id: str) -> int:
    return len(list((FACES_DIR / user_id).glob("*.png")))


def forget_face(profile_id: str, runtime):
    """A deleted patient's face photos and model entry are deleted too."""
    folder = FACES_DIR / profile_id
    if not folder.is_dir():
        return
    shutil.rmtree(folder)
    _save_link(profile_id, None)
    if any(p.is_dir() and p.name != PENDING for p in FACES_DIR.iterdir()):
        runtime.train_faces()
    else:
        shutil.rmtree(FACE_DIR / "model", ignore_errors=True)


class FaceLink(BaseModel):
    profile_id: str = Field(pattern=r"^patient-[0-9a-f]{16}$")


def build_face_router(runtime) -> APIRouter:
    router = APIRouter(prefix="/api/profiles", tags=["face identification"])

    @router.post("/face")
    def identify_face(request: Request):
        local_only(request)
        try:
            record = runtime.scan_face()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        face = {"user_id": record.get("user_id", "Guest"), "distance": record.get("distance")}
        if not record.get("identified"):
            reason = record.get("reason")
            msg = ("No face seen. Look at the camera and try again." if reason == "no_face"
                   else "Face not recognised (Guest). Choose your profile manually.")
            return {"identified": False, "message": msg, "face": face}
        profile_id = _profile_link(face["user_id"])
        if not profile_id:
            return {"identified": False, "face": face,
                    "message": f"Recognised {face['user_id']}, but it is not linked to a profile (face_id/users.json)."}
        try:
            profile = profile_by_id(profile_id)
        except HTTPException:
            return {"identified": False, "face": face,
                    "message": f"Recognised {face['user_id']}, but profile '{profile_id}' does not exist."}
        return {"identified": True, "profile": profile, "face": face}

    # Patient management: take the photos first, link them when the patient is registered.
    @router.post("/face/enroll")
    def enroll_face(request: Request):
        local_only(request)
        shutil.rmtree(FACES_DIR / PENDING, ignore_errors=True)
        try:
            runtime.enroll_face(PENDING)
            count = _photos(PENDING)
            if count < MIN_PHOTOS:
                raise RuntimeError("Not enough face photos. Look at the camera until it closes.")
        except (ValueError, RuntimeError) as exc:
            shutil.rmtree(FACES_DIR / PENDING, ignore_errors=True)
            raise HTTPException(409, str(exc)) from exc
        return {"photos": count}

    @router.post("/face/link")
    def link_face(link: FaceLink, request: Request):
        local_only(request)
        profile = profile_by_id(link.profile_id)
        if not _photos(PENDING):
            raise HTTPException(409, "Take the face photos first")
        folder = FACES_DIR / link.profile_id
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(FACES_DIR / PENDING, folder)
        try:
            runtime.train_faces()
            _save_link(link.profile_id, profile["display_name"])
        except (OSError, ValueError, RuntimeError) as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(503, "The patient was added, but the face was not saved. " + str(exc)) from exc
        return {"linked": True}

    @router.post("/face/discard")
    def discard_face(request: Request):
        local_only(request)
        shutil.rmtree(FACES_DIR / PENDING, ignore_errors=True)
        return {"discarded": True}

    return router
