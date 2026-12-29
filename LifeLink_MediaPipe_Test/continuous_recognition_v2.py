"""LifeLink continuous personalized recognition, local diagnostic only.
Requires multimodal_recognition_v3.py and the schema-1 profile. No sockets.
Move from a comfortable neutral position, pause, return to neutral, pause.
"""
import argparse
import json
from collections import deque, defaultdict
from pathlib import Path
from statistics import median
import time
from multimodal_recognition_v3 import build, load_profile, predict, query_features, dist, choose_bottle

ROOT = Path(__file__).resolve().parent

class Track:
    def __init__(self,name,typical,min_gate):
        self.name=name; self.gap=.70 if name=='Object' else .32
        self.radius=max(4.,min(12.,typical*.035))
        if name=='Object': self.radius=max(12.,self.radius)
        self.onset=max(8.,min(22.,min_gate*.24)); self.min_gate=min_gate
        self.reset()
    def reset(self):
        self.last=None; self.anchor=None; self.smooth=None; self.history=deque(); self.raw=[]; self.state='WAIT_REST'
        self.anchor_time=None; self.stable=False; self.peak=0.
    def update(self,t,p):
        if self.last is not None and t-self.last>self.gap:
            self.history.clear(); self.smooth=None
        self.last=t
        self.smooth=p if self.smooth is None else tuple(.55*a+.45*b for a,b in zip(p,self.smooth))
        self.history.append((t,self.smooth,p))
        while len(self.history)>1 and self.history[1][0]<=t-.55: self.history.popleft()
        self.stable=len(self.history)>=3 and t-self.history[0][0]>=.50 and max(dist(x,self.smooth) for _,x,_ in self.history)<=self.radius
    def fresh(self,t): return self.last is not None and t-self.last<=self.gap
    def displacement(self): return dist(self.smooth,self.anchor) if self.smooth is not None and self.anchor is not None else 0.
    def arm(self,t):
        if self.stable and self.fresh(t) and self.anchor is None:
            self.anchor=tuple(median(x[k] for _,x,_ in self.history) for k in (0,1)); self.anchor_time=self.history[0][0]; self.state='ARMED'

class Continuous:
    """One automatic capture per physical motion, using V3's unchanged predictor."""
    def __init__(self,bank):
        self.bank=bank
        sizes=defaultdict(list); groups=defaultdict(list)
        for cmd,name,p in bank:
            sizes[name].append(p['amplitude']); groups[name,cmd].append(p['amplitude'])
        self.tracks={n:Track(n,median(a),min(.45*median(v) for (name,_),v in groups.items() if name==n)) for n,a in sizes.items()}
        self.events=0; self.records=[]; self.reset()
    def reset(self):
        for tr in self.tracks.values(): tr.reset()
        self.state='WAIT'; self.start=None; self.trigger=None; self.buffer=deque(); self.last_paths={}; self.lock_names=set(); self.quiet_since=None; self.start_anchors={}
    def finish(self,t,decision):
        self.last_paths={n:list(tr.raw) for n,tr in self.tracks.items() if tr.raw}
        # Lock the channel that triggered the event and the matched channel (if different).
        self.lock_names={self.trigger} if self.trigger else set()
        if decision[1] in self.tracks: self.lock_names.add(decision[1])
        self.lock_names={n for n in self.lock_names if n in self.start_anchors}
        for n,tr in self.tracks.items(): tr.state='LOCKED' if n in self.lock_names else 'WAIT_REST'
        self.state='LOCKED'; self.quiet_since=None
        if decision[0]!='REJECTED': self.events+=1
        return decision
    def update(self,t,observations):
        for n,p in observations.items():
            if n in self.tracks: self.tracks[n].update(t,p)
        if self.state=='LOCKED':
            # No reacquisition at an endpoint after a tracking loss; return or reset explicitly.
            returned=bool(self.lock_names) and all(self.tracks[n].fresh(t) and self.tracks[n].stable and dist(self.tracks[n].smooth,self.start_anchors[n])<=max(2*self.tracks[n].radius,self.tracks[n].onset) for n in self.lock_names)
            if returned:
                if self.quiet_since is None: self.quiet_since=t
                elif t-self.quiet_since>=.25: self.reset()
            else: self.quiet_since=None
            return None
        self.buffer.append((t,dict(observations)))
        while self.buffer and self.buffer[0][0]<t-1.2: self.buffer.popleft()
        if self.state=='WAIT':
            for tr in self.tracks.values():
                if not tr.fresh(t): tr.anchor=None; tr.state='WAIT_REST'
                else: tr.arm(t)
            candidates=[n for n,tr in self.tracks.items() if tr.fresh(t) and tr.anchor is not None and tr.displacement()>=tr.onset]
            if not candidates: return None
            self.trigger=max(candidates,key=lambda n:self.tracks[n].displacement()/self.tracks[n].min_gate)
            tr=self.tracks[self.trigger]; self.start=max(self.buffer[0][0],t-.9,tr.anchor_time)
            self.start_anchors={n:x.anchor for n,x in self.tracks.items() if x.anchor is not None and x.fresh(t)}
            self.state='CAPTURING'; self.started=t
            for n,x in self.tracks.items():
                x.raw=[(a-self.start,*o[n]) for a,o in self.buffer if a>=self.start and n in o]
                x.state='MOVING' if n in self.start_anchors else 'WAIT_REST'; x.peak=x.displacement()
        elif self.state=='CAPTURING':
            for n,p in observations.items():
                if n in self.tracks: self.tracks[n].raw.append((t-self.start,*p))
        for n in self.start_anchors:
            tr=self.tracks[n]; tr.peak=max(tr.peak,tr.displacement())
        # A lost channel cannot be interpolated across a gap. Losing the trigger aborts the event.
        primary=self.tracks[self.trigger]
        if not primary.fresh(t): return self.finish(t,('REJECTED','-',None,'trigger tracking lost'))
        if 'Object' in self.start_anchors:
            obj=self.tracks['Object']
            if obj.peak>=obj.onset and not obj.fresh(t): return self.finish(t,('REJECTED','-',None,'moving object tracking lost'))
        age=t-self.started
        significant=[tr for n,tr in self.tracks.items() if n in self.start_anchors and tr.fresh(t) and tr.displacement()>=.8*tr.min_gate]
        settled=bool(significant) and all(tr.stable for tr in significant if tr.displacement()/tr.min_gate>=.6*max(x.displacement()/x.min_gate for x in significant))
        if age>=1.1 and settled:
            if self.quiet_since is None: self.quiet_since=t
        else: self.quiet_since=None
        if age>=8:
            return self.finish(t,('REJECTED','-',None,'movement timeout'))
        if self.quiet_since is None or t-self.quiet_since<.30: return None
        query=query_features({n:tr.raw for n,tr in self.tracks.items() if n in self.start_anchors},t-self.start)
        decision=predict(query,self.bank)
        return self.finish(t,decision)
    @property
    def status(self):
        if self.state=='LOCKED': return 'RETURN TO NEUTRAL'
        if self.state=='CAPTURING': return 'CAPTURING'
        if any(tr.anchor is not None for tr in self.tracks.values()): return 'READY'
        return 'HOLD STILL TO ARM'

def live(data,camera):
    import cv2
    import numpy as np
    import mediapipe as mp
    from ultralytics import YOLO
    engine=Continuous(build(data)); use_object='Object' in engine.tracks
    if not engine.tracks: raise ValueError('No valid templates')
    model=YOLO(str(ROOT/'yolo26n.pt')) if use_object else None
    cap=cv2.VideoCapture(camera,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap.release(); cap=cv2.VideoCapture(camera)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera unavailable')
    api=mp.solutions.holistic; draw=mp.solutions.drawing_utils
    idx=0; target=None; last=('WAITING','-',None,''); fps=0
    session_start=time.perf_counter()
    print(f'[READY] {data["profile"]} | automatic continuous | LOCAL ONLY',flush=True)
    print('[CHANNELS] '+', '.join(engine.tracks),flush=True)
    print('[INFO] Hold neutral, move once, hold, return to neutral. Q exit; R reset.',flush=True)
    try:
        with api.Holistic(model_complexity=0,min_detection_confidence=.5,min_tracking_confidence=.5) as holistic:
            while True:
                ok,frame=cap.read(); t=time.perf_counter()
                if not ok: print('[ERROR] Camera read failed'); break
                frame=cv2.resize(cv2.flip(frame,1),(640,480)); rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=holistic.process(rgb); obs={}
                def xy(p): return p.x*640,p.y*480
                def valid(p): return 0<=p[0]<=640 and 0<=p[1]<=480
                def visible(p): return p.visibility>=.5 and valid(xy(p))
                def add(name,p,origin=(0,0)): obs[name]=(p[0]-origin[0],p[1]-origin[1])
                for side,hand,ids in [('L',result.left_hand_landmarks,(11,13,15)),('R',result.right_hand_landmarks,(12,14,16))]:
                    if hand:
                        lm=hand.landmark; palm=tuple(sum(xy(lm[i])[k] for i in (0,5,9,13,17))/5 for k in (0,1))
                        if valid(palm): add(f'{side} Palm',palm)
                        tip,w=xy(lm[8]),xy(lm[0])
                        if valid(tip) and valid(w): add(f'{side} Finger',tip,w)
                        draw.draw_landmarks(frame,hand,api.HAND_CONNECTIONS)
                    if result.pose_landmarks:
                        s,e,w=[result.pose_landmarks.landmark[i] for i in ids]
                        if visible(s):
                            for p,part in [(e,'Elbow'),(w,'Wrist')]:
                                if visible(p): add(f'{side} {part}',xy(p),xy(s))
                        for a,b in [(s,e),(e,w)]:
                            if visible(a) and visible(b): cv2.line(frame,tuple(map(int,xy(a))),tuple(map(int,xy(b))),(255,180,0),3)
                if use_object and idx%2==0:
                    pred=model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),imgsz=416,conf=.25,device='cpu',verbose=False)[0]
                    ds=[]
                    for b in pred.boxes:
                        if pred.names[int(b.cls[0].item())]!='bottle': continue
                        rect=tuple(map(int,b.xyxy[0].tolist())); p=((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
                        ds.append((float(b.conf[0].item()),rect,p))
                    active=engine.status in ('CAPTURING','RETURN TO NEUTRAL')
                    d=choose_bottle(ds,target,t,active)
                    if d is not None:
                        target=(t,d); add('Object',d[2])
                    elif target is not None and t-target[0]>.65 and not active: target=None
                idx+=1
                if target and t-target[0]<=.65:
                    _,(x1,y1,x2,y2),_=target[1]; cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),2)
                event=engine.update(t,obs)
                if event:
                    last=event
                    engine.records.append(dict(time_s=t-session_start,command=event[0],source=event[1],distance=event[2],reason=event[3]))
                    print(f'[EVENT] {event[0]} | {event[1]} | distance={event[2]} | {event[3]} | LOCAL ONLY',flush=True)
                panel=np.full((480,430,3),24,dtype=np.uint8)
                def text(s,y,color=(225,225,225),scale=.48): cv2.putText(panel,s,(12,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                text('LifeLink | Continuous DTW V3',26,scale=.68); text(data['profile'],50)
                text(engine.status,82,(100,240,100),.62)
                for i,(name,tr) in enumerate(engine.tracks.items()):
                    text(f'{name:10} {tr.state}',120+i*25)
                # Draw real trajectories of absolute-coordinate channels on camera.
                for name,tr in engine.tracks.items():
                    if name!='Object' and not name.endswith('Palm'): continue
                    path=tr.raw if tr.state=='MOVING' else engine.last_paths.get(name,[])
                    color=(0,165,255) if name=='Object' else (70,230,100)
                    for a,b in zip(path,path[1:]):
                        cv2.line(frame,(int(a[1]),int(a[2])),(int(b[1]),int(b[2])),color,2)
                text('LAST: '+last[0],335,(100,240,100) if last[0]!='REJECTED' else (0,180,255),.7)
                text('Matched channel: '+last[1],363); text('DTW distance: '+(f'{last[2]:.3f}' if last[2] is not None else '-'),389)
                text(f'Accepted events: {engine.events} | FPS: {fps:.1f}',418); text('Q exit | R reset | LOCAL ONLY',454)
                cv2.imshow('LifeLink Continuous Recognition',np.hstack((frame,panel)))
                elapsed=time.perf_counter()-t; fps=.9*fps+.1/max(elapsed,1e-6)
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==ord('r'): engine.reset(); target=None; last=('RESET','-',None,''); print('[RESET] Neutral reacquisition',flush=True)
    finally:
        cap.release(); cv2.destroyAllWindows(); print(f'[STOPPED] accepted events={engine.events}; camera released',flush=True)
        path=ROOT/f'continuous_session_{time.time_ns()}.json'
        path.write_text(json.dumps(dict(profile=data['profile'],events=engine.records,accepted=engine.events,session_seconds=time.perf_counter()-session_start),indent=2),encoding='utf-8')
        print('[SAVED] '+str(path),flush=True)


def self_test():
    from multimodal_recognition_v3 import prepare
    bank=[]
    for cmd,(dx,dy) in {'NEXT':(100,0),'PREVIOUS':(-100,0),'CONFIRM':(0,-100),'BACK':(0,100)}.items():
        points=[(i*.05,dx*max(0,min(1,(i-12)/20)),dy*max(0,min(1,(i-12)/20))) for i in range(50)]
        f=prepare(points,points[-1][0],'L Palm'); assert f
        bank.append((cmd,'L Palm',f))
    for cmd,(dx,dy) in {'NEXT':(100,0),'PREVIOUS':(-100,0),'CONFIRM':(0,-100),'BACK':(0,100)}.items():
        engine=Continuous(bank); events=[]
        for i in range(150):
            f=max(0,min(1,(i-20)/20))-max(0,min(1,(i-80)/20))
            ev=engine.update(i*.05,{'L Palm':(dx*f,dy*f)})
            if ev: events.append(ev[0])
        assert events==[cmd],(cmd,events)
    # Simultaneous palm/wrist/object motions must produce just one event.
    multi=bank+[(cmd,name,f) for cmd,_,f in bank for name in ('L Wrist','Object')]
    engine=Continuous(multi); events=[]
    for i in range(150):
        f=max(0,min(1,(i-20)/20))-max(0,min(1,(i-80)/20))
        obs={'L Palm':(100*f,0),'L Wrist':(100*f,0)}
        if i%4==0: obs['Object']=(100*f,0)
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
    assert events==['NEXT'],events
    engine=Continuous(bank)
    assert all(engine.update(i*.05,{'L Palm':(i%2,0)}) is None for i in range(100))
    # Loss during movement must never emit an accepted command.
    engine=Continuous(bank); events=[]
    for i in range(40):
        obs={'L Palm':(max(0,i-20)*5,0)} if i<28 else {}
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
    assert events==['REJECTED'],events
    # Reappearance at the endpoint after loss must not re-arm a reverse gesture.
    for i in range(40,150):
        f=1 if i<65 else max(0,1-(i-65)/20)
        ev=engine.update(i*.05,{'L Palm':(100*f,0)})
        assert ev is None,ev
    print('[PASS] Four directions, neutral return suppression, three-channel fusion, stillness, tracking loss and reappearance')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--profile',default=str(ROOT/'gesture_profiles'/'patient_A_multimodal.json')); parser.add_argument('--camera',type=int,default=0); parser.add_argument('--self-test',action='store_true'); args=parser.parse_args()
    if args.self_test: self_test()
    else: live(load_profile(args.profile),args.camera)
