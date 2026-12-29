"""LifeLink nurse YOLO/object vision client (university demo).

Runs the proven yolo_object_socket detector but sends navigation commands to
role=nurse_vision, room=station, source=card. Never updates requests directly.
Default TCP port is 5050; configure LIFELINK_NURSE_TCP_PORT for a future
separate nurse server once that server and request synchronization exist.
"""
from __future__ import annotations

import json
import os
import socket
import threading

import yolo_object_socket as detector


# Separate settings for future two-port operation. Default shares the current
# TCP server, which already routes nurse_vision only to the nurse dashboard.
NURSE_HOST = os.environ.get("LIFELINK_NURSE_TCP_HOST", "127.0.0.1")
NURSE_PORT = int(os.environ.get("LIFELINK_NURSE_TCP_PORT", "5050"))
NURSE_ROOM = os.environ.get("LIFELINK_NURSE_ROOM", "station")
NURSE_KEY = os.environ.get("LIFELINK_NURSE_VISION_KEY", "nurse-vision-demo")


def connect_nurse_vision():
    sock = socket.create_connection((NURSE_HOST, NURSE_PORT), timeout=5)
    reader = sock.makefile("r", encoding="utf-8")
    try:
        hello = {
            "type": "hello", "role": "nurse_vision", "room": NURSE_ROOM,
            "key": NURSE_KEY, "user_id": "", "lang": "en",
        }
        sock.sendall((json.dumps(hello) + "\n").encode("utf-8"))
        response = reader.readline()
        if not response:
            raise RuntimeError("TCP server closed nurse object connection")
        welcome = json.loads(response)
        if welcome.get("type") != "welcome" or welcome.get("role") != "nurse_vision":
            raise RuntimeError(f"Nurse object connection rejected: {welcome}")
    except Exception:
        reader.close()
        sock.close()
        raise

    sock.settimeout(None)
    print("[NURSE OBJECT CONNECTED]", welcome, flush=True)

    def receive():
        try:
            for line in reader:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "error":
                    print("[NURSE OBJECT SERVER ERROR]", event, flush=True)
                elif event.get("type") == "input_event_accepted":
                    print("[NURSE OBJECT COMMAND ACCEPTED]", event.get("command"), flush=True)
        except (OSError, ValueError):
            pass
        finally:
            reader.close()
            print("[NURSE OBJECT DISCONNECTED]", flush=True)

    threading.Thread(target=receive, daemon=True, name="nurse-object-responses").start()
    return sock


def main():
    # The original object_socket_test.py uses these module globals for outgoing
    # input_event; change them only within this independent Python process.
    detector.lifelink.ROOM = NURSE_ROOM
    detector.lifelink.TCP_HOST = NURSE_HOST
    detector.lifelink.TCP_PORT = NURSE_PORT
    detector.lifelink.WINDOW = "LifeLink - Nurse Object Control"
    detector.lifelink.connect_vision = connect_nurse_vision
    detector.ALLOW_UNKNOWN_OBJECTS = False
    detector.SEND_COMMANDS = True

    print("[NURSE OBJECT] YOLO -> nurse_vision / station", flush=True)
    print(f"[NURSE OBJECT] TCP: {NURSE_HOST}:{NURSE_PORT}", flush=True)
    print("[NURSE OBJECT] NEXT / PREVIOUS / CONFIRM / BACK", flush=True)
    detector.main()


if __name__ == "__main__":
    main()
