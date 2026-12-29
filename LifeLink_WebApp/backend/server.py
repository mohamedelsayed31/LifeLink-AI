
"""LifeLink AAC - Phase II multithreaded TCP socket server.

Demo only. Do not use real patient or medical information.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import re
import socket
import sqlite3
import threading
from typing import Any, Iterator
from uuid import uuid4


CATEGORIES = {
    "PAIN", "BATHROOM", "POSITION", "COMFORT",
    "BREATHING", "NURSE", "FAMILY", "FEELINGS",
    "PERSONAL_CARE", "EMERGENCY", "YES_NO", "OTHER"
}

VALID_TRANSITIONS = {
    "SENT": {"RECEIVED", "ACKNOWLEDGED"},
    "RECEIVED": {"ACKNOWLEDGED"},
    "ACKNOWLEDGED": {"RESOLVED"},
    "RESOLVED": set()
}

GESTURE_COMMANDS = {"NEXT", "PREVIOUS", "CONFIRM", "BACK", "EMERGENCY_SHORTCUT", "CALL_NURSE_SHORTCUT"}
INPUT_MODES = {"hand", "card", "auto", "demo", "unknown"}
MAX_MESSAGE_BYTES = 8192


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def priority(category):
    if category == "EMERGENCY":
        return "URGENT"
    if category == "BREATHING":
        return "HIGH"
    return "NORMAL"


@contextmanager
def connection(db_path: str) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path, timeout=8)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


@dataclass(eq=False)
class Session:
    sock: socket.socket
    role: str = ""
    room: str = ""
    user_id: str = ""
    lang: str = "en"
    send_lock: threading.Lock = field(
        default_factory=threading.Lock
    )

    def send(self, payload: dict[str, Any]):
        data = (
            json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":")
            ) + "\n"
        ).encode("utf-8")

        with self.send_lock:
            self.sock.sendall(data)


class LifeLinkServer:

    def __init__(
        self,
        host="127.0.0.1",
        port=5050,
        db_path="lifelink.db"
    ):
        self.host = host
        self.port = port
        self.db_path = db_path

        # Educational demo keys, not production authentication.
        self.demo_keys = {
            "patient": os.environ.get(
                "LIFELINK_PATIENT_KEY", "patient-demo"
            ),
            "nurse": os.environ.get(
                "LIFELINK_NURSE_KEY", "nurse-demo"
            ),
            "vision": os.environ.get(
                "LIFELINK_VISION_KEY", "vision-demo"
            ),
            "nurse_vision": os.environ.get(
                "LIFELINK_NURSE_VISION_KEY", "nurse-vision-demo"
            )
        }

        self._listen = None
        self._stop = threading.Event()
        self._clients = set()
        self._clients_lock = threading.RLock()
        self._db_lock = threading.RLock()
        self._accept_thread = None

        self._init_db()

    # ------------------------------------------
    # DATABASE
    # ------------------------------------------

    def _init_db(self):
        with self._db_lock, connection(self.db_path) as db:

            db.execute("PRAGMA journal_mode=WAL")

            db.execute("""
                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY,
                    room TEXT NOT NULL,
                    category TEXT NOT NULL,
                    details TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    input_mode TEXT NOT NULL DEFAULT 'unknown',
                    user_id TEXT NOT NULL DEFAULT '',
                    lang TEXT NOT NULL DEFAULT 'en',
                    started_at TEXT
                )
            """)

            # Upgrade an existing database without deleting rows.
            columns = {
                row["name"]
                for row in db.execute(
                    "PRAGMA table_info(requests)"
                )
            }

            migrations = {
                "input_mode": "TEXT NOT NULL DEFAULT 'unknown'",
                "user_id": "TEXT NOT NULL DEFAULT ''",
                "lang": "TEXT NOT NULL DEFAULT 'en'",
                "started_at": "TEXT"
            }

            for name, definition in migrations.items():
                if name not in columns:
                    db.execute(
                        f"ALTER TABLE requests ADD COLUMN "
                        f"{name} {definition}"
                    )

    @staticmethod
    def _as_dict(row):
        return dict(row)

    def _list_requests(self, session):
        if session.role not in {"patient", "nurse"}:
            raise ValueError(
                "Vision cannot read patient requests"
            )

        with self._db_lock, connection(self.db_path) as db:

            if session.role == "nurse":
                rows = db.execute("""
                    SELECT * FROM requests
                    ORDER BY created_at DESC
                    LIMIT 200
                """).fetchall()
            else:
                rows = db.execute("""
                    SELECT * FROM requests
                    WHERE room = ?
                    ORDER BY created_at DESC
                    LIMIT 50
                """, (session.room,)).fetchall()

        return [self._as_dict(row) for row in rows]

    # ------------------------------------------
    # PATIENT REQUESTS
    # ------------------------------------------

    def _create(self, session, msg, *, gesture_confirmed=False):

        if session.role != "patient":
            raise ValueError(
                "Only a patient can create a request"
            )

        category = str(
            msg.get("category", "")
        ).upper().strip()

        if category not in CATEGORIES:
            raise ValueError("Unknown request category")

        details = msg.get("details", "")

        if not isinstance(details, str) or len(details) > 240:
            raise ValueError(
                "Details must be text with at most 240 characters"
            )

        if category == "EMERGENCY":
            if not gesture_confirmed and msg.get("confirmations") != 2:
                raise ValueError(
                    "Emergency requires two confirmations"
                )

        input_mode = str(
            msg.get("input_mode", "unknown")
        ).lower().strip()

        if input_mode not in INPUT_MODES:
            raise ValueError(
                "input_mode must be hand, card, auto, demo or unknown"
            )

        started_at = msg.get("started_at")

        if started_at is not None:
            if not isinstance(started_at, str):
                raise ValueError(
                    "started_at must be an ISO-8601 datetime string"
                )

            try:
                started = datetime.fromisoformat(
                    started_at.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise ValueError(
                    "Invalid started_at timestamp"
                ) from exc

            if started.tzinfo is None or started.utcoffset() is None:
                raise ValueError(
                    "started_at must include a time zone"
                )

            if started > datetime.now(timezone.utc):
                raise ValueError(
                    "started_at must not be in the future"
                )

        stamp = now_iso()

        item = {
            "id": uuid4().hex[:12],
            "room": session.room,
            "category": category,
            "details": details.strip(),
            "priority": priority(category),
            "status": "SENT",
            "created_at": stamp,
            "updated_at": stamp,
            "input_mode": input_mode,
            "user_id": session.user_id,
            "lang": session.lang,
            "started_at": started_at
        }

        with self._db_lock, connection(self.db_path) as db:

            # Prevent sending the same open request twice.
            # A different detail (Pain: Head, then Chest) is a new request.
            existing = db.execute("""
                SELECT * FROM requests
                WHERE room = ?
                AND category = ?
                AND details = ?
                AND status IN (
                    'SENT',
                    'RECEIVED',
                    'ACKNOWLEDGED'
                )
                ORDER BY created_at DESC
                LIMIT 1
            """, (
                session.room,
                category,
                item["details"]
            )).fetchone()

            if existing is None:
                db.execute("""
                    INSERT INTO requests (
                        id, room, category, details,
                        priority, status, created_at,
                        updated_at, input_mode,
                        user_id, lang, started_at
                    )
                    VALUES (
                        :id, :room, :category, :details,
                        :priority, :status, :created_at,
                        :updated_at, :input_mode,
                        :user_id, :lang, :started_at
                    )
                """, item)

        if existing is not None:
            duplicate = self._as_dict(existing)

            response = {
                "type": "request_duplicate",
                "request": duplicate,
                "message": "Already sent - waiting for nurse"
            }
            if gesture_confirmed:
                self._broadcast(response, room=session.room)
            else:
                session.send(response)

            return duplicate

        self._broadcast(
            {"type": "request_new", "request": item},
            nurse_only=True
        )

        self._broadcast(
            {"type": "request_created", "request": item},
            room=session.room
        )

        return item

    # ------------------------------------------
    # NURSE STATUS UPDATES
    # ------------------------------------------

    def _update(self, session, msg):

        if session.role != "nurse":
            raise ValueError(
                "Only a nurse can change request status"
            )

        request_id = str(msg.get("request_id", ""))
        target = str(msg.get("status", "")).upper()

        if target not in {
            "RECEIVED", "ACKNOWLEDGED", "RESOLVED"
        }:
            raise ValueError("Unsupported status")

        with self._db_lock, connection(self.db_path) as db:

            row = db.execute(
                "SELECT * FROM requests WHERE id = ?",
                (request_id,)
            ).fetchone()

            if row is None:
                raise ValueError("Request not found")

            old = row["status"]

            if (
                target != old
                and target not in VALID_TRANSITIONS[old]
            ):
                raise ValueError(
                    f"Invalid status transition {old} -> {target}"
                )

            if target != old:
                db.execute("""
                    UPDATE requests
                    SET status = ?, updated_at = ?
                    WHERE id = ?
                """, (
                    target,
                    now_iso(),
                    request_id
                ))

            item = self._as_dict(
                db.execute(
                    "SELECT * FROM requests WHERE id = ?",
                    (request_id,)
                ).fetchone()
            )

        event = {
            "type": "status_updated",
            "request": item
        }

        self._broadcast(event, nurse_only=True)
        self._broadcast(event, room=item["room"])

        return item

    # ------------------------------------------
    # VISION / GESTURE EVENTS
    # ------------------------------------------

    def _input_event(self, session, msg):

        if session.role not in {"vision", "nurse_vision"}:
            raise ValueError(
                "Only vision clients can send input_event"
            )

        if "room" in msg:
            if str(msg["room"]) != session.room:
                raise ValueError(
                    "Vision event room does not match session room"
                )

        command = str(
            msg.get("command", "")
        ).upper().strip()

        source = str(
            msg.get("source", "")
        ).lower().strip()

        score = msg.get("score")

        if command not in GESTURE_COMMANDS:
            raise ValueError("Unknown gesture command")

        if source not in {"hand", "card", "auto"}:
            raise ValueError(
                "source must be hand, card or auto"
            )

        if score is not None:
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not 0 <= score <= 1
            ):
                raise ValueError(
                    "score must be between 0 and 1"
                )

        metadata = {}
        if command in {"EMERGENCY_SHORTCUT", "CALL_NURSE_SHORTCUT"}:
            allowed = {"L Palm", "R Palm"} if command == "EMERGENCY_SHORTCUT" else {"Upper Body"}
            if session.role != "vision" or session.room == "0" or source != "auto" or msg.get("channel") not in allowed or msg.get("distance") is not None:
                raise ValueError("Invalid patient shortcut or tracking channel")
            metadata = {"channel": msg["channel"], "distance": None}
        elif source == "auto":
            channel = msg.get("channel")
            distance = msg.get("distance")
            if channel not in {"Object", "L Palm", "R Palm", "L Wrist", "R Wrist", "L Elbow", "R Elbow", "L Finger", "R Finger"}:
                raise ValueError("Invalid automatic tracking channel")
            if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not 0 <= distance <= 1:
                raise ValueError("Invalid DTW distance")
            metadata = {"channel": channel, "distance": distance}
        event = {
            **metadata,
            "type": "input_event",
            "room": session.room,
            "command": command,
            "source": source,
            "score": score,
            "timestamp": now_iso()
        }

        if command in {"EMERGENCY_SHORTCUT", "CALL_NURSE_SHORTCUT"}:
            # A validated held index or bilateral X is explicit confirmation.
            # Create on the server, not via a second browser command. Require
            # an active patient session for this room; never use room zero.
            with self._clients_lock:
                patients = [p for p in self._clients
                            if p.role == "patient" and p.room == session.room]
            if not patients:
                raise ValueError("No active patient session for patient shortcut")
            # The current demo identifies requests by room. Refuse ambiguous
            # identities rather than choosing an unrelated patient's profile.
            if len({p.user_id for p in patients}) > 1:
                raise ValueError("Ambiguous patient identity for patient shortcut")
            patient = patients[0]
            urgent = command == "EMERGENCY_SHORTCUT"
            self._create(patient, {
                "category": "EMERGENCY" if urgent else "NURSE",
                "details": ("مساعدة عاجلة" if patient.lang == "ar" else "Urgent assistance") if urgent else ("أحتاج الممرضة الآن" if patient.lang == "ar" else "I need a nurse now"),
                "input_mode": "auto"
            }, gesture_confirmed=True)
        elif session.role == "nurse_vision":
            self._broadcast(event, nurse_only=True)
        else:
            self._broadcast(event, room=session.room)

        session.send({
            "type": "input_event_accepted",
            "room": session.room,
            "command": command
        })

    # ------------------------------------------
    # SOCKET BROADCAST
    # ------------------------------------------

    def _broadcast(
        self,
        payload,
        *,
        nurse_only=False,
        room=None
    ):

        with self._clients_lock:
            targets = [
                s for s in self._clients
                if (
                    s.role == "nurse"
                    if nurse_only
                    else (
                        s.role == "patient"
                        and s.room == room
                    )
                )
            ]

        for target in targets:
            try:
                target.send(payload)
            except OSError:
                self._remove(target)

    def _remove(self, session):

        with self._clients_lock:
            self._clients.discard(session)

        try:
            session.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

        session.sock.close()

    # ------------------------------------------
    # MESSAGE ROUTER
    # ------------------------------------------

    def _handle_message(self, session, msg):

        action = msg.get("type")

        try:
            if action == "request_create":
                self._create(session, msg)

            elif action == "status_update":
                self._update(session, msg)

            elif action == "input_event":
                self._input_event(session, msg)

            elif action == "request_list":
                session.send({
                    "type": "request_list",
                    "requests": self._list_requests(session)
                })

            elif action == "ping":
                session.send({"type": "pong"})

            else:
                raise ValueError("Unknown message type")

        except (ValueError, sqlite3.Error) as exc:
            session.send({
                "type": "error",
                "message": str(exc)
            })

    # ------------------------------------------
    # CLIENT CONNECTION
    # ------------------------------------------

    def _handle_client(self, sock, address):

        session = Session(sock)

        try:
            with sock.makefile("rb") as stream:

                first = stream.readline(
                    MAX_MESSAGE_BYTES + 1
                )

                if not first or len(first) > MAX_MESSAGE_BYTES:
                    return

                try:
                    hello = json.loads(first)
                except (ValueError, UnicodeError):
                    session.send({
                        "type": "error",
                        "message": "Invalid hello JSON"
                    })
                    return

                if (
                    not isinstance(hello, dict)
                    or hello.get("type") != "hello"
                ):
                    session.send({
                        "type": "error",
                        "message": "First message must be hello"
                    })
                    return

                role = hello.get("role")
                room = str(
                    hello.get("room", "")
                ).strip()
                key = hello.get("key")

                if (
                    role not in self.demo_keys
                    or key != self.demo_keys[role]
                ):
                    session.send({
                        "type": "error",
                        "message": "Invalid role or demo key"
                    })
                    return

                if role in {"patient", "vision"}:
                    if not room.isdigit() or len(room) > 8:
                        session.send({
                            "type": "error",
                            "message": "Patient/vision requires numeric room"
                        })
                        return

                user_id = hello.get("user_id", "")
                lang = hello.get("lang", "en")

                if (
                    not isinstance(user_id, str)
                    or (
                        user_id
                        and not re.fullmatch(
                            r"[A-Za-z0-9_-]{1,64}",
                            user_id
                        )
                    )
                ):
                    session.send({
                        "type": "error",
                        "message": "Invalid demo user_id"
                    })
                    return

                if lang not in {"ar", "en"}:
                    session.send({
                        "type": "error",
                        "message": "lang must be ar or en"
                    })
                    return

                session.role = role
                session.room = room
                session.user_id = user_id
                session.lang = lang

                with self._clients_lock:
                    self._clients.add(session)

                session.send({
                    "type": "welcome",
                    "role": role,
                    "room": room,
                    "user_id": user_id,
                    "lang": lang,
                    "thread": threading.current_thread().name
                })

                if role in {"patient", "nurse"}:
                    session.send({
                        "type": "request_list",
                        "requests": self._list_requests(session)
                    })

                print(
                    f"[CONNECTED] {address} "
                    f"role={role} room={room} "
                    f"thread={threading.current_thread().name}"
                )

                while not self._stop.is_set():

                    line = stream.readline(
                        MAX_MESSAGE_BYTES + 1
                    )

                    if not line:
                        break

                    if len(line) > MAX_MESSAGE_BYTES:
                        session.send({
                            "type": "error",
                            "message": "Message is too large"
                        })
                        break

                    try:
                        message = json.loads(line)

                        if not isinstance(message, dict):
                            raise ValueError(
                                "Expected JSON object"
                            )

                    except (ValueError, UnicodeError) as exc:
                        session.send({
                            "type": "error",
                            "message": f"Invalid JSON: {exc}"
                        })
                        continue

                    self._handle_message(
                        session,
                        message
                    )

        except OSError as exc:
            print(
                f"[DISCONNECTED] {address}: {exc}"
            )

        finally:
            self._remove(session)

    # ------------------------------------------
    # MULTITHREADING
    # ------------------------------------------

    def _accept_loop(self):

        assert self._listen is not None

        while not self._stop.is_set():

            try:
                conn, addr = self._listen.accept()

            except socket.timeout:
                continue

            except OSError:
                break

            threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                daemon=True,
                name=f"Client-{addr[1]}"
            ).start()

    # ------------------------------------------
    # START / STOP
    # ------------------------------------------

    def start(self):

        self._listen = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM
        )

        self._listen.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1
        )

        self._listen.bind(
            (self.host, self.port)
        )

        self._listen.listen(50)
        self._listen.settimeout(0.2)

        self.port = self._listen.getsockname()[1]

        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="AcceptLoop",
            daemon=True
        )

        self._accept_thread.start()

        print(
            f"LifeLink TCP Server listening on "
            f"{self.host}:{self.port}"
        )

        return self.port

    def stop(self):

        self._stop.set()

        if self._listen:
            self._listen.close()

        with self._clients_lock:
            clients = list(self._clients)

        for session in clients:
            self._remove(session)

        if self._accept_thread:
            self._accept_thread.join(timeout=2)


def main():

    parser = argparse.ArgumentParser(
        description="LifeLink AAC multithreaded socket server"
    )

    parser.add_argument(
        "--host", default="127.0.0.1"
    )

    parser.add_argument(
        "--port", type=int, default=5050
    )

    parser.add_argument(
        "--db", default="lifelink.db"
    )

    args = parser.parse_args()

    server = LifeLinkServer(
        args.host,
        args.port,
        args.db
    )

    server.start()

    try:
        threading.Event().wait()

    except KeyboardInterrupt:
        print("\nStopping LifeLink server...")

    finally:
        server.stop()


if __name__ == "__main__":
    main()
