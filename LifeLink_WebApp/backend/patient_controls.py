"""Local academic demo: per-patient directional templates, never clinical diagnosis."""
import json, os, re, tempfile, uuid
from pathlib import Path
from contextlib import closing
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from profile_api import database, profile_by_id, local_only
from vision_runtime import draft_fingerprint

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / 'vision'
DIRECTIONS = ('NEXT','PREVIOUS','CONFIRM','BACK')
CHANNELS = ('L Palm','R Palm','L Finger','R Finger','L Wrist','R Wrist','L Elbow','R Elbow','Object')
SIGNS = ('thumb','fist','index','cross')
DIRECTION_POLICY = 'calibrated-directions-v2'
COORD = 'mirrored 640x480; palm/object absolute; finger wrist-relative; wrist/elbow shoulder-relative'
router = APIRouter(prefix='/api/patient-controls', tags=['personalized controls'])
runtime = None

def bind_runtime(value):
    global runtime
    runtime = value

def guard(request):
    local_only(request)
    if request.headers.get('origin') not in (None,'http://localhost:8443','http://127.0.0.1:8443'):
        raise HTTPException(403,'Invalid station origin')

def db_open():
    db=database()
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS patient_controls (id TEXT PRIMARY KEY, draft TEXT NOT NULL, active TEXT)')
    return db

def empty():
    return dict(condition='',channels=[],signs=[],mapping={},channel_directions={},samples={d:[] for d in DIRECTIONS})

def patient(pid):
    p=profile_by_id(pid)
    if p['role']!='patient': raise HTTPException(400,'Patient profile required')
    return p

def get_record(pid):
    patient(pid)
    with closing(db_open()) as db:
        row=db.execute('SELECT draft, active FROM patient_controls WHERE id=?',(pid,)).fetchone()
    return (json.loads(row['draft']),json.loads(row['active']) if row['active'] else None) if row else (empty(),None)

def save_draft(pid,draft):
    with closing(db_open()) as db, db:
        # Avoid recreating a draft if a parallel management request deleted
        # the patient after the original read.
        db.execute('BEGIN IMMEDIATE')
        if not db.execute("SELECT 1 FROM profiles WHERE id=? AND role='patient'",(pid,)).fetchone():
            raise HTTPException(404,'Unknown patient profile')
        db.execute('INSERT INTO patient_controls(id,draft) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET draft=excluded.draft',(pid,json.dumps(draft)))

def channel_plan(draft):
    # Older drafts contain one channel per direction. Preserve their samples
    # and offer every selected channel for each mapped physical direction.
    configured=draft.get('channel_directions')
    return {c:[d for d in DIRECTIONS if d in draft['mapping'] and
        (configured is None or d in configured.get(c,[]))] for c in draft['channels']}

def sample_channel(sample):
    names=sample.get('candidate_channels',[])
    return names[0] if len(names)==1 else None

def pair_counts(draft):
    plan=channel_plan(draft)
    return {c:{d:sum(sample_channel(s)==c for s in draft['samples'][d])
        for d in ds} for c,ds in plan.items()}

def next_pair(draft):
    for c,counts in pair_counts(draft).items():
        for d,count in counts.items():
            if count<5: return {'channel':c,'direction':d,'count':count}
    return None

def summary(pid):
    draft,active=get_record(pid)
    plan=channel_plan(draft)
    counts=pair_counts(draft)
    total=sum(len(ds)*5 for ds in plan.values())
    saved=sum(sum(ds.values()) for ds in counts.values())
    return dict(patient_id=pid,condition=draft['condition'],channels=draft['channels'],signs=draft['signs'],mapping=draft['mapping'],
        channel_directions=plan,channel_counts=counts,next_pair=next_pair(draft),sample_count=saved,sample_target=total,
        counts={d:sum(ds.get(d,0) for ds in counts.values()) for d in DIRECTIONS},
        ready=active is not None,revision=active.get('revision') if active else None)

def ensure_not_capturing():
    if runtime.calibration and runtime.calibration.get('state') in ('RECORDING','COMPLETE'):
        raise HTTPException(409,'Finish or cancel the pending calibration sample first')

class NewPatient(BaseModel):
    name:str=Field(min_length=1,max_length=80)
    gender:str
class Setup(BaseModel):
    condition:str=Field(default='',max_length=200)
    channels:list[str]
    signs:list[str]
    mapping:dict[str,str]
    channel_directions:dict[str,list[str]]|None=None
class Capture(BaseModel):
    direction:str
    channel:str
class CaptureID(BaseModel):
    capture_id:str

def validate_setup(data):
    if not data.channels or len(set(data.channels))!=len(data.channels) or not set(data.channels)<=set(CHANNELS): raise HTTPException(400,'Select valid movement channels')
    if not set(data.signs)<=set(SIGNS) or len(set(data.signs))!=len(data.signs): raise HTTPException(400,'Invalid static gestures')
    if set(data.signs)&{'thumb','fist','index'} and not any(c.startswith(('L ','R ')) for c in data.channels): raise HTTPException(400,'Static hand gestures need a selected hand/arm side')
    if 'cross' in data.signs and not all(any(c.startswith(side+' ') for c in data.channels) for side in ('L','R')): raise HTTPException(400,'Cross arms requires both arm sides')
    if not data.mapping or not set(data.mapping)<=set(DIRECTIONS) or not set(data.mapping.values())<=set(DIRECTIONS): raise HTTPException(400,'Invalid direction mapping')
    if len(set(data.mapping.values()))!=len(data.mapping): raise HTTPException(400,'Direction mapping must be unique')
    cover=set(data.mapping.values()) | ({'CONFIRM'} if 'thumb' in data.signs else set()) | ({'BACK'} if 'fist' in data.signs else set())
    if cover!=set(DIRECTIONS): raise HTTPException(400,'All four navigation commands need a reachable control')
    plan=data.channel_directions
    if plan is not None:
        if set(plan)!=set(data.channels): raise HTTPException(400,'Every selected channel needs a direction plan')
        if any(not ds or len(set(ds))!=len(ds) or not set(ds)<=set(data.mapping) for ds in plan.values()):
            raise HTTPException(400,'Each selected channel needs at least one valid mapped direction')
        if set().union(*(set(ds) for ds in plan.values()))!=set(data.mapping):
            raise HTTPException(400,'Every mapped direction must be supported by at least one channel')
    # The index-only emergency pose overlaps a finger-control channel.
    # Reserve it to an independently configured side; other shortcuts stay
    # available and existing activated profiles keep their original policy.
    finger_sides={c[0] for c in data.channels if c.endswith('Finger')}
    hand_sides={c[0] for c in data.channels if c.startswith(('L ','R '))}
    if 'index' in data.signs and finger_sides and not (hand_sides-finger_sides):
        raise HTTPException(400,'Index emergency conflicts with finger control. Turn off this optional shortcut or enable a non-Finger channel on the other hand.')

def materialize_profile(pid):
    """Only an activated calibration can be used; demos retain legacy default."""
    _,active=get_record(pid)
    if active is None:
        if pid in ('demo-patient-male','demo-patient-female'): return None,None
        raise ValueError('Patient not calibrated. Use manual controls or complete calibration first.')
    directory=VISION/'profiles'/'personalized'; directory.mkdir(parents=True,exist_ok=True)
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',pid): raise ValueError('Invalid patient ID')
    path=directory/(pid+'.json')
    # Keep old activated profiles readable without converting them. Newly
    # activated profiles declare the exact independent channel/direction plan.
    schema=2 if 'channel_directions' in active else 1
    control=dict(patient_id=pid,revision=active['revision'],channels=active['channels'],signs=active['signs'],mapping=active['mapping'],gesture_policy=active.get('gesture_policy','legacy'))
    if schema==2: control['channel_directions']=channel_plan(active)
    data=dict(schema=schema,profile=pid,coordinate_system=COORD,samples=active['samples'],control=control)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=directory,delete=False) as f:
        json.dump(data,f); tmp=f.name
    os.replace(tmp,path)
    return path,active['revision']

@router.post('/register')
def register(data:NewPatient,request:Request):
    guard(request)
    name=data.name.strip()
    if not name or data.gender not in ('male','female'): raise HTTPException(400,'Invalid name or gender')
    pid='patient-'+uuid.uuid4().hex[:16]
    with closing(db_open()) as db, db:
        db.execute('INSERT INTO profiles(id,role,gender,display_name,theme) VALUES(?,?,?,?,?)',(pid,'patient',data.gender,name,'patient-'+data.gender))
        db.execute('INSERT INTO patient_controls(id,draft) VALUES(?,?)',(pid,json.dumps(empty())))
    return profile_by_id(pid)

@router.post('/{pid}/delete')
def delete_patient(pid:str,request:Request):
    guard(request)
    # Only registrations issued by this module can be removed. Seeded
    # patient/nurse identities and other profile IDs are protected.
    if not re.fullmatch(r'patient-[0-9a-f]{16}',pid):
        raise HTTPException(403,'Only registered demo patients can be deleted')
    with runtime._lock:
        if runtime.patient_id==pid and runtime.status().get('process_running'):
            raise HTTPException(409,'Leave the active patient camera or finish recording before deleting')
        if runtime.calibration and runtime.calibration.get('patient_id')==pid and runtime.calibration.get('state')=='RECORDING':
            raise HTTPException(409,'Finish or cancel the recording before deleting')
        try:
            with closing(db_open()) as db,db:
                db.execute('BEGIN IMMEDIATE')
                row=db.execute("SELECT role FROM profiles WHERE id=?",(pid,)).fetchone()
                if row is None: raise HTTPException(404,'Unknown patient profile')
                if row['role']!='patient': raise HTTPException(403,'Only registered demo patients can be deleted')
                db.execute('DELETE FROM patient_controls WHERE id=?',(pid,))
                db.execute('DELETE FROM profiles WHERE id=?',(pid,))
                # Remove only this patient's derived runtime template. If
                # cleanup fails, the database deletion is rolled back.
                (VISION/'profiles'/'personalized'/(pid+'.json')).unlink(missing_ok=True)
        except OSError as exc:
            raise HTTPException(500,'Could not remove the saved calibration template; retry after closing the camera') from exc
        if runtime.calibration and runtime.calibration.get('patient_id')==pid:
            runtime.calibration=None
    from face_api import forget_face
    try: forget_face(pid,runtime)
    except (OSError,ValueError,RuntimeError) as exc:
        raise HTTPException(500,'The patient was deleted, but the face photos were not fully removed') from exc
    return {'deleted':True,'patient_id':pid}


@router.get('/{pid}')
def read(pid:str,request:Request):
    guard(request); return summary(pid)

@router.post('/{pid}/setup')
def setup(pid:str,data:Setup,request:Request):
    guard(request); validate_setup(data)
    with runtime._lock:
        ensure_not_capturing()
        draft,_=get_record(pid)
        # A new action assignment invalidates the draft. Otherwise keep all
        # unchanged channel/direction recordings and only prune removed pairs.
        changed=draft['mapping']!=data.mapping
        values=data.model_dump() if hasattr(data,'model_dump') else data.dict()
        values['channel_directions']={c:[d for d in DIRECTIONS if d in data.mapping and
            (data.channel_directions is None or d in data.channel_directions[c])] for c in data.channels}
        draft.update(values)
        plan=channel_plan(draft)
        draft['samples']={d:[] if changed else [s for s in draft['samples'][d]
            if d in plan.get(sample_channel(s),[])] for d in DIRECTIONS}
        save_draft(pid,draft)
        return summary(pid)

@router.post('/{pid}/capture')
def capture(pid:str,data:Capture,request:Request):
    guard(request)
    with runtime._lock:
        ensure_not_capturing()
        draft,_=get_record(pid)
        plan=channel_plan(draft)
        if data.direction not in plan.get(data.channel,[]): raise HTTPException(400,'Unconfigured channel or direction')
        expected=next_pair(draft)
        if not expected: raise HTTPException(400,'All samples recorded. Validate or reset a pair.')
        if (data.channel,data.direction)!=(expected['channel'],expected['direction']):
            raise HTTPException(409,'Complete the current channel/direction first: '+expected['channel']+' / '+expected['direction'])
        try: return runtime.start_calibration(pid,data.direction,data.channel,draft)
        except (ValueError,OSError) as exc: raise HTTPException(409,str(exc)) from exc

@router.get('/{pid}/capture/status')
def capture_status(pid:str,request:Request):
    guard(request); patient(pid); return runtime.calibration_status(pid)

@router.post('/{pid}/capture/save')
def save_capture(pid:str,data:CaptureID,request:Request):
    guard(request)
    with runtime._lock:
        draft,_=get_record(pid)
        if any(s.get('capture_id')==data.capture_id for group in draft['samples'].values() for s in group): return summary(pid)
        state=runtime.calibration_status(pid)
        if state.get('capture_id')!=data.capture_id or state.get('state')!='COMPLETE': raise HTTPException(409,'No completed sample')
        if state.get('draft_signature')!=draft_fingerprint(draft):
            raise HTTPException(409,'Calibration changed during capture; record the sample again')
        for sample in state['samples']:
            d=sample['command']; channel=sample_channel(sample)
            expected=next_pair(draft)
            if not expected or (channel,d)!=(expected['channel'],expected['direction']):
                raise HTTPException(409,'Draft changed, pair full, or incorrect recording order')
            sample['capture_id']=data.capture_id; draft['samples'][d].append(sample)
        save_draft(pid,draft)
        runtime.calibration=None
        return summary(pid)

def reset_pair(pid,direction,channel):
    with runtime._lock:
        ensure_not_capturing()
        draft,_=get_record(pid)
        if direction not in channel_plan(draft).get(channel,[]): raise HTTPException(400,'Invalid calibration pair')
        draft['samples'][direction]=[s for s in draft['samples'][direction] if sample_channel(s)!=channel]
        save_draft(pid,draft)
        return summary(pid)

@router.post('/{pid}/reset/{direction}/{channel}')
def reset_channel_direction(pid:str,direction:str,channel:str,request:Request):
    guard(request)
    return reset_pair(pid,direction,channel)

@router.post('/{pid}/reset/{direction}')
def reset(pid:str,direction:str,request:Request):
    # Compatibility for a legacy single-channel screen; avoid deleting all
    # independent recordings accidentally if a browser still has old assets.
    guard(request)
    with runtime._lock:
        draft,_=get_record(pid)
        channels=[c for c,ds in channel_plan(draft).items() if direction in ds]
        if len(channels)!=1: raise HTTPException(400,'Specify the movement channel to reset')
        return reset_pair(pid,direction,channels[0])

@router.post('/{pid}/activate')
def activate(pid:str,request:Request):
    guard(request)
    with runtime._lock:
        ensure_not_capturing()
        draft,_=get_record(pid)
        draft['channel_directions']=channel_plan(draft)
        validate_setup(Setup(**{k:draft[k] for k in ('condition','channels','signs','mapping','channel_directions')}))
        counted=pair_counts(draft)
        if (any(count!=5 for ds in counted.values() for count in ds.values())
                or sum(len(group) for group in draft['samples'].values())!=sum(sum(ds.values()) for ds in counted.values())):
            raise HTTPException(400,'Record exactly five accepted samples for every configured channel/direction; remove unexpected templates')
        # Independent held-out $1/DTW tests; previous active revision is kept
        # until every enabled pair passes.
        report=runtime.validate_calibration(draft)
        if not report.get('passed'): raise HTTPException(400,'Calibration validation failed: '+str(report.get('message','repeat inconsistent samples')))
        draft['gesture_policy']=DIRECTION_POLICY
        draft['revision']=uuid.uuid4().hex[:12]
        with closing(db_open()) as db,db:
            db.execute('UPDATE patient_controls SET active=? WHERE id=?',(json.dumps(draft),pid))
        return {**summary(pid),'validation':report}

@router.post('/{pid}/cancel')
def cancel(pid:str,request:Request):
    guard(request); patient(pid); runtime.cancel_calibration(pid); return summary(pid)

@router.get('/{pid}/active')
def active_controls(pid:str,request:Request):
    guard(request); _,active=get_record(pid)
    if active is None: return {'patient_id':pid,'ready':False,'legacy_demo':pid in ('demo-patient-male','demo-patient-female')}
    calibrated_plan=active.get('channel_directions')
    if calibrated_plan is None:
        # For a legacy active revision report only what was actually trained.
        calibrated_plan={c:[d for d in DIRECTIONS if any(sample_channel(s)==c for s in active['samples'][d])] for c in active['channels']}
    return {'patient_id':pid,'ready':True,'channel_directions':calibrated_plan,**{k:active[k] for k in ('revision','channels','signs','mapping')}}
