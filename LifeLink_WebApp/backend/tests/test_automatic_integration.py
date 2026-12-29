"""Real TCP + FastAPI WebSocket integration, no camera required."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'vision'))
from server import LifeLinkServer
from automatic_runtime import CommandLink
import bridge
from fastapi.testclient import TestClient
from vision_runtime import VisionRuntime

class AutomaticIntegration(unittest.TestCase):
    def test_command_and_request_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            server=LifeLinkServer(port=0,db_path=str(Path(tmp)/'demo.db'))
            port=server.start()
            try:
                with patch.object(bridge,'TCP_PORT',port), patch.dict(os.environ,{'LIFELINK_AUTO_VISION':'0'}):
                    with TestClient(bridge.app) as api:
                        with api.websocket_connect('/ws/patient/0') as welcome, api.websocket_connect('/ws/patient/204') as patient, api.websocket_connect('/ws/nurse/station') as nurse:
                            for ws in (welcome,patient,nurse):
                                self.assertEqual(ws.receive_json()['type'],'welcome')
                                self.assertEqual(ws.receive_json()['type'],'request_list')
                            with self.subTest('welcome isolated from patient'):
                                link=CommandLink('vision','0',server.demo_keys['vision'],port)
                                try:
                                    self.assertTrue(link(('NEXT','L Palm',.1,'match')))
                                    self.assertEqual(welcome.receive_json()['room'],'0')
                                finally: link.close()
                            link=CommandLink('vision','204',server.demo_keys['vision'],port)
                            try:
                                self.assertFalse(link(('REJECTED','-',None,'tracking lost')))
                                for cmd,channel in [('NEXT','L Palm'),('PREVIOUS','L Elbow'),('CONFIRM','Object'),('BACK','L Wrist')]:
                                    self.assertTrue(link((cmd,channel,.12,'match')))
                                    msg=patient.receive_json()
                                    self.assertEqual((msg['type'],msg['room'],msg['command'],msg['source'],msg['channel']),('input_event','204',cmd,'auto',channel))
                                    self.assertAlmostEqual(msg['distance'],.12)
                                patient.send_json(dict(type='request_create',category='EMERGENCY',details='Demo',confirmations=1,input_mode='auto'))
                                self.assertEqual(patient.receive_json()['type'],'error')
                                patient.send_json(dict(type='request_create',category='PAIN',details='Demo',input_mode='auto'))
                                created=patient.receive_json(); self.assertEqual(created['type'],'request_created')
                                req=created['request']; self.assertEqual(req['input_mode'],'auto')
                                self.assertEqual(nurse.receive_json()['request']['id'],req['id'])
                            finally: link.close()
                            link=CommandLink('nurse_vision','station',server.demo_keys['nurse_vision'],port)
                            try:
                                for cmd in ('NEXT','PREVIOUS','CONFIRM','BACK'):
                                    self.assertTrue(link((cmd,'Object',.11,'match')))
                                    msg=nurse.receive_json(); self.assertEqual((msg['room'],msg['command'],msg['source']),('station',cmd,'auto'))
                                for status in ('ACKNOWLEDGED','RESOLVED'):
                                    nurse.send_json(dict(type='status_update',request_id=req['id'],status=status))
                                    self.assertEqual(patient.receive_json()['request']['status'],status)
                                    self.assertEqual(nurse.receive_json()['request']['status'],status)
                            finally: link.close()
            finally: server.stop()
    def test_profile_routing(self):
        runtime=VisionRuntime()
        self.assertEqual(runtime._profile_for('patient','204').name,'demo_multimodal.json')
        self.assertEqual(runtime._profile_for('nurse','station').name,'demo_multimodal.json')
        with self.assertRaises(ValueError): runtime._profile_for('patient','205')
        with self.assertRaises(ValueError): runtime.start('patient','0')
        self.assertEqual(runtime.stop()['state'],'STOPPED')
