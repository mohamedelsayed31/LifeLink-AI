"""Run: python -m unittest discover -s tests -v"""
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import LifeLinkServer


class Peer:
    def __init__(self, port, role="patient", room="204", key=None):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=4)
        self.sock.settimeout(4)
        self.stream = self.sock.makefile("rb")
        self.send({"type": "hello", "role": role, "room": room,
                   "key": key or ("nurse-demo" if role == "nurse" else "patient-demo")})
        self.expect("welcome")
        self.expect("request_list")

    def send(self, obj):
        self.sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))

    def expect(self, event_type):
        for _ in range(10):
            line = self.stream.readline()
            if not line:
                raise AssertionError("Socket closed unexpectedly")
            msg = json.loads(line)
            if msg.get("type") == event_type:
                return msg
        raise AssertionError(f"Did not see event {event_type}")

    def close(self):
        self.stream.close()
        self.sock.close()


class LifeLinkSocketTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.server = LifeLinkServer(port=0, db_path=str(Path(self.tmp.name) / "test.db"))
        self.port = self.server.start()
        self.peers = []

    def tearDown(self):
        for client in self.peers:
            client.close()
        self.server.stop()
        self.tmp.cleanup()

    def client(self, *args, **kwargs):
        p = Peer(self.port, *args, **kwargs)
        self.peers.append(p)
        return p

    def test_patient_to_nurse_and_back(self):
        nurse = self.client(role="nurse")
        patient = self.client(room="204")
        patient.send({"type": "request_create", "category": "PAIN", "details": "Moderate pain in right arm"})
        created = patient.expect("request_created")["request"]
        new_request = nurse.expect("request_new")["request"]
        self.assertEqual(created["id"], new_request["id"])
        self.assertEqual(new_request["priority"], "NORMAL")
        self.assertEqual(new_request["status"], "SENT")
        nurse.send({"type": "status_update", "request_id": created["id"], "status": "RECEIVED"})
        self.assertEqual(patient.expect("status_updated")["request"]["status"], "RECEIVED")
        nurse.expect("status_updated")
        nurse.send({"type": "status_update", "request_id": created["id"], "status": "ACKNOWLEDGED"})
        self.assertEqual(patient.expect("status_updated")["request"]["status"], "ACKNOWLEDGED")
        nurse.expect("status_updated")
        nurse.send({"type": "status_update", "request_id": created["id"], "status": "RESOLVED"})
        self.assertEqual(patient.expect("status_updated")["request"]["status"], "RESOLVED")
        nurse.expect("status_updated")
        patient.send({"type": "request_list"})
        self.assertEqual(patient.expect("request_list")["requests"][0]["status"], "RESOLVED")

    def test_two_different_requests_in_same_category_both_reach_nurse(self):
        nurse = self.client(role="nurse")
        patient = self.client()
        for details in ("Head", "Chest"):
            patient.send({"type": "request_create", "category": "PAIN", "details": details})
            self.assertEqual(patient.expect("request_created")["request"]["details"], details)
            self.assertEqual(nurse.expect("request_new")["request"]["details"], details)

    def test_same_open_request_is_not_sent_twice(self):
        patient = self.client()
        patient.send({"type": "request_create", "category": "PAIN", "details": "Head"})
        first = patient.expect("request_created")["request"]
        patient.send({"type": "request_create", "category": "PAIN", "details": "Head"})
        self.assertEqual(patient.expect("request_duplicate")["request"]["id"], first["id"])

    def test_emergency_requires_two_confirmations(self):
        patient = self.client()
        patient.send({"type": "request_create", "category": "EMERGENCY", "details": "Urgent help", "confirmations": 1})
        self.assertIn("two confirmations", patient.expect("error")["message"])
        patient.send({"type": "request_create", "category": "EMERGENCY", "details": "Urgent help", "confirmations": 2})
        created = patient.expect("request_created")["request"]
        self.assertEqual(created["priority"], "URGENT")

    def test_multiple_clients_threads_room_isolation(self):
        nurse = self.client(role="nurse")
        patients = [self.client(room=str(204 + i)) for i in range(5)]
        threads = [threading.Thread(target=p.send, args=({"type": "request_create", "category": "BREATHING", "details": f"Example {i}"},))
                   for i, p in enumerate(patients)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        ids = {p.expect("request_created")["request"]["id"] for p in patients}
        self.assertEqual(len(ids), 5)
        received_ids = {nurse.expect("request_new")["request"]["id"] for _ in range(5)}
        self.assertEqual(ids, received_ids)
        nurse.send({"type": "request_list"})
        self.assertEqual(len(nurse.expect("request_list")["requests"]), 5)
        for p in patients:
            p.send({"type": "request_list"})
            self.assertEqual(len(p.expect("request_list")["requests"]), 1)

    def test_role_enforcement(self):
        nurse = self.client(role="nurse")
        nurse.send({"type": "request_create", "category": "PAIN", "details": "Not allowed"})
        self.assertIn("patient", nurse.expect("error")["message"])
        patient = self.client()
        patient.send({"type": "status_update", "request_id": "missing", "status": "RESOLVED"})
        self.assertIn("nurse", patient.expect("error")["message"])


if __name__ == "__main__":
    unittest.main()
