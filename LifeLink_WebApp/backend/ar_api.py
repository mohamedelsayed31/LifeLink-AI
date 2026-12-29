"""Read-only adapter for LifeLink AR V7. Educational demo, synthetic data only."""
from contextlib import closing
import hmac
import os
from pathlib import Path
import sqlite3

from fastapi import FastAPI, Header, HTTPException, Response

app = FastAPI(title="LifeLink AR API", version="7.1", docs_url=None, redoc_url=None)
DB_PATH = Path(__file__).resolve().parent / "lifelink.db"
AR_TOKEN = os.environ.get("LIFELINK_AR_TOKEN", "")
ROOMS = {"204", "205"}
ACTIVE = ("SENT", "RECEIVED", "ACKNOWLEDGED", "PENDING", "IN PROGRESS", "IN_PROGRESS", "STARTED", "ACCEPTED")
TERMINAL = ("RESOLVED", "COMPLETED", "CANCELLED", "CANCELED")

SELECT_FIELDS = "id, room, category, details, priority, status, updated_at"


def read_db():
    # Never create a new database if the WebApp's database is unavailable.
    conn = sqlite3.connect(DB_PATH.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def database_ready():
    try:
        with closing(read_db()) as conn:
            conn.execute(f"SELECT {SELECT_FIELDS} FROM requests LIMIT 0")
        return True
    except sqlite3.Error:
        return False


@app.get("/health")
def health(response: Response):
    response.headers["Cache-Control"] = "no-store"
    ready = database_ready()
    return {
        "service": "LifeLink AR API",
        "status": "running" if ready else "database_unavailable",
        "database_exists": DB_PATH.is_file(),
        "database_ready": ready,
        "token_configured": bool(AR_TOKEN),
        "rooms": sorted(ROOMS),
    }


@app.get("/api/ar/rooms/{room}")
def get_room_request(room: str, response: Response, x_ar_token: str = Header(default="", alias="X-AR-Token")):
    response.headers["Cache-Control"] = "no-store"
    if not AR_TOKEN:
        raise HTTPException(503, "AR token not configured")
    if not hmac.compare_digest(x_ar_token.encode("utf-8"), AR_TOKEN.encode("utf-8")):
        raise HTTPException(401, "Unauthorized")
    if room not in ROOMS:
        raise HTTPException(404, "Room not registered")

    active_q = ",".join("?" for _ in ACTIVE)
    terminal_q = ",".join("?" for _ in TERMINAL)
    status_expr = "UPPER(TRIM(status))"
    try:
        with closing(read_db()) as conn:
            # AR V7 uses this same endpoint for the global alarm. Select any
            # active emergency before ordinary requests. Do not reactivate a
            # historical emergency; only known statuses can be displayed.
            row = conn.execute(f"""
                SELECT {SELECT_FIELDS}
                FROM requests
                WHERE room = ?
                  AND {status_expr} IN ({active_q},{terminal_q})
                ORDER BY
                    CASE WHEN {status_expr} IN ({active_q}) THEN 0 ELSE 1 END,
                    CASE WHEN {status_expr} IN ({active_q}) THEN
                        CASE UPPER(TRIM(priority))
                            WHEN 'URGENT' THEN 0
                            WHEN 'EMERGENCY' THEN 0
                            WHEN 'HIGH' THEN 1
                            ELSE 2
                        END
                        ELSE 3
                    END,
                    updated_at DESC, rowid DESC, id DESC
                LIMIT 1
            """, (room, *ACTIVE, *TERMINAL, *ACTIVE, *ACTIVE)).fetchone()
    except sqlite3.Error:
        raise HTTPException(503, "Database unavailable") from None

    if row is None:
        return {
            "has_request": False, "room": room, "request": "No requests",
            "details": "", "priority": "", "status": "IDLE",
        }

    status = str(row["status"]).strip().upper()
    # V7 ignores CANCELLED, but not the alternate spelling CANCELED.
    status = {"CANCELED": "CANCELLED", "IN_PROGRESS": "IN PROGRESS"}.get(status, status)
    return {
        "has_request": True,
        "request_id": str(row["id"]),
        "room": str(row["room"]),
        "request": str(row["category"]),
        "details": str(row["details"] or ""),
        "priority": str(row["priority"]).strip().upper(),
        "status": status,
        "updated_at": str(row["updated_at"]),
    }
