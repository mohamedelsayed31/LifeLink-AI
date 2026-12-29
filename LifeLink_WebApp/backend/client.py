
"""LifeLink AAC - Patient, Nurse and Vision test client."""

import argparse
from datetime import datetime, timezone
import json
import os
import socket
import threading


def main():

    parser = argparse.ArgumentParser(
        description="LifeLink TCP Demo Client"
    )

    parser.add_argument(
        "--role",
        choices=["patient", "nurse", "vision"],
        required=True
    )

    parser.add_argument("--room", default="204")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--user-id", default="")
    parser.add_argument(
        "--lang",
        choices=["en", "ar"],
        default="en"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "hand", "card"],
        default="demo"
    )
    parser.add_argument(
        "--source",
        choices=["hand", "card"],
        default="hand"
    )

    args = parser.parse_args()

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    )

    sock.settimeout(5)
    try:
        sock.connect((args.host, args.port))
    except OSError:
        sock.close()
        raise
    sock.settimeout(None)

    send_lock = threading.Lock()

    def send(obj):
        data = (
            json.dumps(obj, ensure_ascii=False) + "\n"
        ).encode("utf-8")

        with send_lock:
            sock.sendall(data)

    def reader():

        try:
            with sock.makefile(
                "r", encoding="utf-8"
            ) as stream:

                for line in stream:

                    data = json.loads(line)

                    print(
                        "\n[SOCKET RECEIVED]",
                        json.dumps(
                            data,
                            indent=2,
                            ensure_ascii=False
                        )
                    )

                    if (
                        args.role == "nurse"
                        and data.get("type") == "request_new"
                    ):
                        send({
                            "type": "status_update",
                            "request_id": data["request"]["id"],
                            "status": "RECEIVED"
                        })

                    print(
                        "LifeLink> ",
                        end="",
                        flush=True
                    )

        except (OSError, ValueError):
            print("\nConnection closed.")

    key = os.environ.get(
        f"LIFELINK_{args.role.upper()}_KEY",
        f"{args.role}-demo"
    )

    send({
        "type": "hello",
        "role": args.role,
        "room": (
            args.room
            if args.role in {"patient", "vision"}
            else ""
        ),
        "key": key,
        "user_id": args.user_id,
        "lang": args.lang
    })

    threading.Thread(
        target=reader,
        daemon=True,
        name="ReceiveThread"
    ).start()

    if args.role == "patient":
        print(
            "PATIENT: send PAIN | Moderate pain; "
            "list; quit"
        )

    elif args.role == "nurse":
        print(
            "NURSE: list; ack REQUEST_ID; "
            "resolve REQUEST_ID; quit"
        )

    else:
        print(
            "VISION SIMULATOR: "
            "next; previous; confirm; back; quit"
        )
        print(
            "Simulated input only, not real MediaPipe."
        )

    try:
        while True:

            command = input("LifeLink> ").strip()

            if command.lower() in {"quit", "exit"}:
                break

            if command == "list" and args.role != "vision":
                send({"type": "request_list"})

            elif (
                args.role == "vision"
                and command.lower() in {
                    "next", "previous", "confirm", "back"
                }
            ):
                send({
                    "type": "input_event",
                    "room": args.room,
                    "command": command.upper(),
                    "source": args.source,
                    "score": 0.91
                })

            elif (
                args.role == "patient"
                and command.lower().startswith("send ")
            ):

                started_at = datetime.now(
                    timezone.utc
                ).isoformat(timespec="seconds")

                parts = command[5:].split("|", 1)

                category = (
                    parts[0].strip().upper()
                    .replace(" ", "_")
                )

                details = (
                    parts[1].strip()
                    if len(parts) > 1
                    else ""
                )

                print(
                    f"Review: {category} - {details}"
                )

                confirm = input(
                    "Confirm request? (yes/no): "
                ).strip().lower()

                if confirm != "yes":
                    print("Cancelled.")
                    continue

                confirmations = 1

                if category == "EMERGENCY":

                    second = input(
                        "Second emergency confirmation? "
                        "(yes/no): "
                    ).strip().lower()

                    if second != "yes":
                        print("Emergency cancelled.")
                        continue

                    confirmations = 2

                send({
                    "type": "request_create",
                    "category": category,
                    "details": details,
                    "confirmations": confirmations,
                    "input_mode": args.mode,
                    "started_at": started_at
                })

            elif (
                args.role == "nurse"
                and command.startswith("ack ")
            ):
                send({
                    "type": "status_update",
                    "request_id": command[4:].strip(),
                    "status": "ACKNOWLEDGED"
                })

            elif (
                args.role == "nurse"
                and command.startswith("resolve ")
            ):
                send({
                    "type": "status_update",
                    "request_id": command[8:].strip(),
                    "status": "RESOLVED"
                })

            else:
                print(
                    "Unknown command for this role."
                )

    except (KeyboardInterrupt, EOFError):
        pass

    finally:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

        sock.close()


if __name__ == "__main__":
    main()
