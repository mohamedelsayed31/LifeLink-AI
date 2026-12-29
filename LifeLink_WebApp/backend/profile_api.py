"""Local demo profile directory. Not an authentication or biometric service."""
from contextlib import closing
from pathlib import Path
import os
import sqlite3
from typing import Literal
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/profiles", tags=["demo profiles"])
DEMO_PROFILES = (
    ("demo-patient-male", "patient", "male", "Male patient", "patient-male"),
    ("demo-patient-female", "patient", "female", "Female patient", "patient-female"),
    ("demo-nurse-male", "nurse", "male", "Male nurse", "nurse-male"),
    ("demo-nurse-female", "nurse", "female", "Female nurse", "nurse-female"),
)


def database():
    path = Path(os.environ.get("LIFELINK_PROFILE_DB", str(Path(__file__).with_name("demo_profiles.db"))))
    db = sqlite3.connect(path, timeout=8)
    db.row_factory = sqlite3.Row
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS profiles (
            id TEXT PRIMARY KEY, role TEXT NOT NULL CHECK(role IN ('patient','nurse')),
            gender TEXT NOT NULL CHECK(gender IN ('male','female')),
            display_name TEXT NOT NULL, theme TEXT NOT NULL
        )""")
        db.executemany("INSERT OR IGNORE INTO profiles VALUES (?, ?, ?, ?, ?)", DEMO_PROFILES)
    return db


def profile_by_id(profile_id: str) -> dict:
    # Shared lookup for manual selection and a future trusted identity provider.
    with closing(database()) as db:
        row = db.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Unknown profile")
    return dict(row)


class ManualSelection(BaseModel):
    method: Literal["manual"]
    profile_id: str = Field(min_length=1, max_length=64)


def local_only(request: Request):
    if request.client is None or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "Local demo access only")


@router.get("")
def list_profiles(request: Request):
    local_only(request)
    with closing(database()) as db:
        rows = db.execute("SELECT * FROM profiles ORDER BY CASE role WHEN 'patient' THEN 0 ELSE 1 END, CASE gender WHEN 'male' THEN 0 ELSE 1 END").fetchall()
    return [dict(row) for row in rows]


@router.post("/resolve")
def resolve_profile(selection: ManualSelection, request: Request):
    local_only(request)
    return profile_by_id(selection.profile_id)
