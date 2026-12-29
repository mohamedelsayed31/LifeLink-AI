"""Single-camera supervisor for the local LifeLink academic demo."""
from __future__ import annotations
import json
import hashlib
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
VISION_DIR = Path(os.environ.get('LIFELINK_VISION_DIR', str(ROOT.parent / 'LifeLink_MediaPipe_Test'))).resolve()
ENGINE_DIR = ROOT / 'vision'
PYTHON = VISION_DIR / '.venv_yolo' / 'Scripts' / 'python.exe'
WEIGHTS = Path(os.environ.get('LIFELINK_YOLO_WEIGHTS', str(VISION_DIR / 'yolo26n.pt')))
# Face identification (Mazen): face_id/identify.py needs opencv-contrib (cv2.face), which the
# MediaPipe venv (.venv) installs. The YOLO venv is only a fallback.
FACE_DIR = ROOT / 'face_id'
FACE_PYTHONS = (VISION_DIR / '.venv' / 'Scripts' / 'python.exe', PYTHON)
FACE_CAMERA = os.environ.get('LIFELINK_FACE_CAMERA', '0')

def draft_fingerprint(draft):
    relevant={k:draft[k] for k in ('channels','mapping','samples')}
    # JSON round-tripping normalizes tuple/list paths in the captured bank.
    return hashlib.sha256(json.dumps(relevant,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()


class VisionRuntime:
    def __init__(self):
        self._lock = threading.RLock()
        self._process = None
        self._generation = 0
        self.state = 'STOPPED'
        self.mode = 'auto'
        self.role = None
        self.room = None
        self.profile = None
        self.error = None
        self.telemetry = {}
        self.frame = None  # latest camera picture for the web page (memory only)
        self.face = None; self.face_seq = 0  # latest emotion and gaze numbers (memory only)
        self._last_status = None
        self.patient_id = None; self.revision = None; self.calibration = None
        self.face_scanning = False

    def _stop_locked(self):
        self._generation += 1
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=3)
            time.sleep(.6)
        self.telemetry = {}; self._last_status = None; self.frame = None; self.face = None

    def _profile_for(self, role, room):
        config = json.loads((ENGINE_DIR / 'profiles.json').read_text(encoding='utf-8'))
        value = config.get('patients', {}).get(room) if role == 'patient' else config.get(role)
        if not value: raise ValueError('No calibrated profile configured for this demo station')
        path = (ENGINE_DIR / value).resolve()
        if not path.is_relative_to(ENGINE_DIR.resolve()) or not path.is_file():
            raise ValueError('Configured calibration profile is unavailable')
        return path

    def start(self, role, room='204', profile_id=None, mode='auto'):
        if not isinstance(role, str) or role not in {'welcome','patient','nurse'}: raise ValueError('Invalid station')
        if not isinstance(mode,str) or mode not in ('auto','air_cursor','universal') or (mode=='air_cursor' and role!='nurse') or (mode=='universal' and role!='welcome'): raise ValueError('Invalid control mode for this station')
        room = '0' if role == 'welcome' else 'station' if role == 'nurse' else str(room)
        if role == 'patient' and (not room.isdigit() or len(room)>8 or int(room)==0): raise ValueError('Invalid patient room')
        with self._lock:
            if self.calibration and self.calibration['state']=='RECORDING': raise ValueError('Calibration owns the camera')
            if self.face_scanning: raise ValueError('Face identification owns the camera')
            path,revision=None,None
            if role=='patient' and profile_id:
                from patient_controls import materialize_profile
                try: path,revision=materialize_profile(profile_id)
                except Exception:
                    self._stop_locked(); self.role=self.room=self.profile=self.patient_id=self.revision=None; self.state='STOPPED'; raise
            if self.role == role and self.room == room and self.patient_id==profile_id and self.revision==revision and self.mode==mode and self._process and self._process.poll() is None:
                return self.status()
            self._stop_locked()
            self.role, self.room, self.profile, self.error = role, room, None, None
            self.patient_id,self.revision=profile_id,revision; self.calibration=None; self.mode=mode
            try:
                if mode=='air_cursor':
                    script=ENGINE_DIR/'air_cursor.py'
                    for required in (PYTHON,script):
                        if not required.is_file(): raise FileNotFoundError(f'Missing: {required}')
                    self.profile='nurse_air_cursor'
                    # No TCP gesture connection or YOLO process in air cursor mode.
                    args=[str(PYTHON),'-u',str(script)]
                else:
                    profile = path or self._profile_for(role, room)
                    for required in (PYTHON, WEIGHTS, ENGINE_DIR/'automatic_runtime.py'):
                        if not required.is_file(): raise FileNotFoundError(f'Missing: {required}')
                    self.profile = profile.stem
                    args = [str(PYTHON), '-u', str(ENGINE_DIR/'automatic_runtime.py'), '--profile', str(profile), '--weights', str(WEIGHTS), '--room', room, '--role', 'nurse_vision' if role=='nurse' else 'vision', '--connect']
                    if mode=='universal':
                        if not (ENGINE_DIR/'air_cursor.py').is_file(): raise FileNotFoundError('Missing vision/air_cursor.py from the previous air cursor update')
                        args.append('--universal')
                self._process = subprocess.Popen(args, cwd=str(ENGINE_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
                self.state = 'STARTING'
                threading.Thread(target=self._monitor, args=(self._process,self._generation), daemon=True).start()
            except (OSError, ValueError) as exc:
                self.state, self.error = 'ERROR', str(exc)
            return self.status()

    def _monitor(self, process, generation):
        assert process.stdout is not None
        for line in process.stdout:
            line=line.strip()
            if line.startswith('[STATUS] '):
                try: data=json.loads(line[9:])
                except ValueError: continue
                with self._lock:
                    if generation != self._generation: continue
                    self.telemetry=data; self._last_status=time.monotonic(); self.state='RUNNING'
            elif line.startswith('[FRAME] '):
                with self._lock:
                    if generation == self._generation: self.frame=line[8:]
            elif line.startswith('[FACE] '):
                try: face=json.loads(line[7:])
                except ValueError: continue
                with self._lock:
                    if generation == self._generation: self.face=face; self.face_seq+=1
            elif line.startswith('[CALIBRATION] '):
                try: result=json.loads(line[14:])
                except ValueError: continue
                with self._lock:
                    if generation==self._generation and self.calibration: self.calibration.update(result)
            elif line:
                print('[CAMERA]',line,flush=True)
        process.stdout.close()
        code=process.wait()
        with self._lock:
            if generation==self._generation and process is self._process:
                if self.calibration and self.calibration['state']=='RECORDING': self.calibration.update(state='REJECTED',error='Capture stopped before completion')
                self.state='ERROR' if code else 'STOPPED'
                self.error=f'Camera process exited (code {code}). See bridge log.' if code else None
                self.telemetry={}; self._last_status=None; self.frame=None; self.face=None

    def stop(self):
        with self._lock:
            self._stop_locked(); self.state='STOPPED'; self.role=self.room=self.profile=self.error=None; self.patient_id=self.revision=None; self.calibration=None; self.mode='auto'
            return self.status()

    def status(self):
        with self._lock:
            running=bool(self._process and self._process.poll() is None)
            stale=self._last_status is not None and time.monotonic()-self._last_status>(.35 if self.mode in ('air_cursor','universal') else 3)
            return dict(state=self.state, mode=self.mode if running else None, role=self.role, room=self.room, profile=self.profile, patient_id=self.patient_id, revision=self.revision, error=self.error, process_running=running, telemetry={} if stale or not running else dict(self.telemetry), telemetry_stale=stale)

    def start_calibration(self,pid,direction,channel,draft):
        with self._lock:
            if self.calibration and self.calibration['state']=='RECORDING': raise ValueError('Capture already running')
            for path in (PYTHON, ENGINE_DIR/'automatic_runtime.py'):
                if not path.is_file(): raise ValueError(f'Missing: {path}')
            if channel=='Object' and not WEIGHTS.is_file(): raise ValueError('YOLO weights unavailable')
            profile=self._profile_for('welcome','0')
            self._stop_locked(); self.role='calibration'; self.mode='auto'; self.room=None; self.profile=pid; self.patient_id=pid; self.revision=None; self.error=None
            self.calibration=dict(patient_id=pid,capture_id=uuid.uuid4().hex,state='RECORDING',draft_signature=draft_fingerprint(draft))
            args=[str(PYTHON),'-u',str(ENGINE_DIR/'automatic_runtime.py'),'--profile',str(profile),'--weights',str(WEIGHTS),'--calibration-direction',direction,'--calibration-channel',channel,'--calibration-draft-stdin']
            try:
                self._process=subprocess.Popen(args,cwd=str(ENGINE_DIR),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
                # Only movement samples are shared with the local camera process.
                self._process.stdin.write(json.dumps({'samples':draft['samples']}))
                self._process.stdin.close()
            except (OSError,ValueError):
                self._stop_locked(); self.calibration=None; self.state='ERROR'; raise
            self.state='STARTING'
            threading.Thread(target=self._monitor,args=(self._process,self._generation),daemon=True).start()
            return self.calibration_status(pid)

    def calibration_status(self,pid):
        with self._lock:
            if not self.calibration or self.calibration['patient_id']!=pid: return {'state':'IDLE'}
            return dict(self.calibration)

    def cancel_calibration(self,pid):
        with self._lock:
            if self.calibration and self.calibration['patient_id']==pid: self.stop()

    def validate_calibration(self,draft):
        try:
            result=subprocess.run([str(PYTHON),str(ENGINE_DIR/'calibration_tools.py')],input=json.dumps(draft),capture_output=True,text=True,timeout=45,cwd=str(ENGINE_DIR))
            return json.loads(result.stdout) if result.returncode==0 else {'passed':False,'message':result.stderr[-500:]}
        except (OSError,ValueError,subprocess.TimeoutExpired) as exc: return {'passed':False,'message':str(exc)}

    # Old endpoints remain compatible, but all use the one automatic engine.
    # === FACE IDENTIFICATION (Mazen) ===
    def scan_face(self, timeout=8.0):
        """Lend the single camera to face_id/identify.py for one stable result, then restore
        the previous camera mode. Returns identify.py's record (user_id, identified, distance ...)."""
        with self._lock:
            if self.calibration and self.calibration['state']=='RECORDING': raise ValueError('Calibration owns the camera')
            if self.face_scanning: raise ValueError('Face identification is already running')
            running = bool(self._process and self._process.poll() is None)
            previous = (self.role, self.room, self.patient_id, self.mode) if running and self.role else None
            self._stop_locked()
            self.face_scanning = True; self.state = 'FACE_SCAN'; self.error = None
        try:
            return self._run_face(timeout)
        finally:
            with self._lock:
                self.face_scanning = False; self.state = 'STOPPED'
            if previous:
                role, room, pid, mode = previous
                try: self.start(role, room, pid, mode)
                except Exception as exc:
                    with self._lock: self.error = f'Camera not restored after face scan: {exc}'

    def enroll_face(self, user_id, timeout=75):
        """Lend the camera to Mazen's enroll.py for the face photos of a new patient."""
        with self._lock:
            if self.calibration and self.calibration['state']=='RECORDING': raise ValueError('Calibration owns the camera')
            if self.face_scanning: raise ValueError('Face identification is already running')
            self._stop_locked()
            self.face_scanning = True; self.state = 'FACE_SCAN'; self.error = None
        try:
            self._face_script(['enroll_app.py', '--user', user_id, '--camera', FACE_CAMERA], timeout)
        finally:
            with self._lock: self.face_scanning = False; self.state = 'STOPPED'

    def train_faces(self): self._face_script(['train.py'], 60)

    def _face_script(self, args, timeout):
        python = next((p for p in FACE_PYTHONS if Path(p).is_file()), None)
        if python is None: raise RuntimeError('No Python environment found (run START_LIFELINK.bat once)')
        try:
            done = subprocess.run([str(python), '-u', *args], cwd=str(FACE_DIR), capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError('No clear face was seen in time. Look at the camera and try again.') from None
        if done.returncode:
            print('[FACE]', args[0], (done.stdout + done.stderr)[-800:], flush=True)
            raise RuntimeError('Face recognition did not work. Check the camera and try again.')

    def _run_face(self, timeout):
        script = FACE_DIR / 'identify.py'
        if not script.is_file(): raise RuntimeError(f'Missing: {script}')
        if not (FACE_DIR / 'model' / 'lbph.yml').is_file():
            raise RuntimeError('No face model yet. Enroll and train first: face_id\\1_ENROLL.bat then face_id\\2_TRAIN.bat')
        errors = []
        for python in FACE_PYTHONS:
            if not Path(python).is_file(): continue
            try:
                done = subprocess.run([str(python), '-u', str(script), '--once', '--headless', '--timeout', str(timeout), '--camera', FACE_CAMERA],
                                      cwd=str(FACE_DIR), capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout + 25)
            except subprocess.TimeoutExpired:
                errors.append('face scan timed out'); continue
            for line in done.stdout.splitlines():
                if line.startswith('[FACE] '):
                    try: return json.loads(line[7:])
                    except ValueError: break
            tail = (done.stdout + done.stderr).strip().splitlines()
            errors.append(tail[-1] if tail else f'exit code {done.returncode}')
        raise RuntimeError('Face identification failed: ' + ('; '.join(errors) or 'no Python environment found (run START_LIFELINK.bat once)'))

    def start_welcome(self): return self.start('welcome',mode='universal')
    def start_selection(self): return self.start('welcome',mode='universal')
    def start_nurse_hand(self): return self.start('nurse')
    def start_nurse_object(self): return self.start('nurse')
