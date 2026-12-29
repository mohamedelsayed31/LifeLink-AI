"""Create a synthetic request via the running localhost TCP backend, not SQL."""
import argparse
import json
import os
import socket

EXAMPLES = {
    "water": ("COMFORT", "Thirst / water"),
    "pain": ("PAIN", "Right arm"),
    "emergency": ("EMERGENCY", "Urgent assistance"),
}


def send_request(room, kind, details=None, port=5050):
    category, default_details = EXAMPLES[kind]
    details = default_details if details is None else details
    if len(details) > 240:
        raise ValueError("Details exceed the WebApp limit.")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock, sock.makefile("r", encoding="utf-8") as reader:
        def send(message):
            sock.sendall((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
        def await_type(types):
            while True:
                line = reader.readline()
                if not line:
                    raise RuntimeError("LifeLink TCP backend disconnected.")
                message = json.loads(line)
                if message.get("type") == "error":
                    raise RuntimeError(message.get("message", "Backend rejected request."))
                if message.get("type") in types:
                    return message
        send({"type":"hello", "role":"patient", "room":room,
              "key":os.environ.get("LIFELINK_PATIENT_KEY","patient-demo"),
              "user_id":"ar-demo-test", "lang":"en"})
        await_type({"welcome"})
        send({"type":"request_create","category":category,"details":details,
              "confirmations":2 if kind=="emergency" else 1,"input_mode":"demo"})
        result = await_type({"request_created","request_duplicate"})
        return result["type"], result["request"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", choices=["204","205"], required=True)
    parser.add_argument("--kind", choices=EXAMPLES, required=True)
    parser.add_argument("--details", help="Optional synthetic pain/request text (no personal data)")
    parser.add_argument("--confirm-demo-emergency", action="store_true")
    args = parser.parse_args()
    if args.kind=="emergency" and not args.confirm_demo_emergency:
        parser.error("This is a synthetic alarm test. Add --confirm-demo-emergency to proceed.")
    try:
        result, item = send_request(args.room, args.kind, args.details)
        print(result.upper())
        print(json.dumps({k:item[k] for k in ("id","room","category","details","priority","status")}, ensure_ascii=False))
        if result=="request_duplicate":
            print("Existing active request reused; resolve it in Nurse Dashboard before retesting this category.")
        print("Acknowledge and resolve this test request in the normal Nurse Dashboard.")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Demo request failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
