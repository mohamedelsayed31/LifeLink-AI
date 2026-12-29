"""LifeLink calibration prototype: local coordinate data only, no network commands.
Requires motion_fusion_test.py and yolo26n.pt beside this file.
"""
import argparse
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from motion_fusion_test import Motion, MODEL, distance

COMMANDS = [('NEXT', 'RIGHT'), ('PREVIOUS', 'LEFT'), ('CONFIRM', 'UP'), ('BACK', 'DOWN')]
SAMPLES = 5


def features(points, direction, duration):
    # Reject fragmented tracks; never interpolate over missing detections.
    if len(points) < 5 or points[0][0] > .65 or points[-1][0] < duration-.65:
        return None
    gap = .70 if points[0][3] == 'Object' else .32
    if any(b[0]-a[0] > gap for a,b in zip(points,points[1:])):
        return None
    # Median start/end over short windows, followed by mild smoothing for path length.
    from statistics import median
    first = [p for p in points if p[0] <= points[0][0]+.25]
    last = [p for p in points if p[0] >= points[-1][0]-.25]
    a = tuple(median(p[k] for p in first) for k in (1,2))
    b = tuple(median(p[k] for p in last) for k in (1,2))
    dx,dy = b[0]-a[0],b[1]-a[1]
    net = math.hypot(dx,dy)
    axis = {'RIGHT':dx,'LEFT':-dx,'UP':-dy,'DOWN':dy}[direction]
    smooth=[]
    for _,x,y,_ in points:
        if smooth:
            x=.4*x+.6*smooth[-1][0]; y=.4*y+.6*smooth[-1][1]
        smooth.append((x,y))
    length=sum(distance(a,b) for a,b in zip(smooth,smooth[1:]))
    straight=min(1.,net/max(length,1e-9))
    # A low provisional floor, NOT a patient-specific threshold yet.
    candidate=net>=8 and axis>=.78*net and straight>=.48
    return {'displacement_px':round(net,3),'dx_px':round(dx,3),'dy_px':round(dy,3),
            'straightness':round(straight,3),'capture_span_s':round(points[-1][0]-points[0][0],3),
            'direction_candidate':candidate}


class Calibration:
    def __init__(self, path, seconds):
        self.path=path; self.seconds=seconds
        self.data={'schema':1,'profile':path.stem,'coordinate_system':'mirrored 640x480; palm/object absolute; finger wrist-relative; wrist/elbow shoulder-relative','samples':{c:[] for c,_ in COMMANDS}}
        if path.exists():
            saved=json.loads(path.read_text(encoding='utf-8'))
            if saved.get('schema')!=1 or saved.get('profile')!=path.stem or set(saved.get('samples',{}))!=set(self.data['samples']):
                raise ValueError('Existing profile has incompatible schema; use another --profile.')
            self.data=saved
        self.state='READY'; self.start=0; self.raw={}; self.pending=None; self.message='SPACE to start; use any comfortable movement'

    def current(self):
        return next(((c,d) for c,d in COMMANDS if len(self.data['samples'][c])<SAMPLES),None)

    def begin(self,t):
        if self.state=='READY' and self.current():
            self.start=t+2; self.raw={}; self.pending=None; self.state='COUNTDOWN'
            self.message='Hold still until GO'

    def update(self,t):
        if self.state=='COUNTDOWN' and t>=self.start:
            self.state='RECORD'; self.message='GO: move once, then hold the final position'
        if self.state=='RECORD' and t>=self.start+self.seconds:
            self.finish()

    def add(self,name,t,p,origin):
        if self.state=='RECORD' and self.start<=t<self.start+self.seconds:
            self.raw.setdefault(name,[]).append((round(t-self.start,4),round(p[0]-origin[0],3),round(p[1]-origin[1],3),name))

    def finish(self):
        command,direction=self.current(); channels={}
        for name,points in self.raw.items():
            f=features(points,direction,self.seconds)
            if f is not None:
                channels[name]={'features':f,'points':[list(p[:3]) for p in points]}
        candidates=[name for name,c in channels.items() if c['features']['direction_candidate']]
        if not candidates:
            self.state='READY'; self.message='No clear continuous motion. Retry with SPACE.'
            print('[RETRY] '+command+' | no continuous directional candidate',flush=True); return
        self.pending={'command':command,'expected_direction':direction,'recorded_at':datetime.now(timezone.utc).isoformat(),
                      'window_s':self.seconds,'candidate_channels':candidates,'channels':channels}
        self.state='REVIEW'; self.message='Y: save this sample | N: retry'
        print('[REVIEW] '+command+' | '+', '.join(candidates),flush=True)

    def save(self):
        if self.state!='REVIEW': return
        command=self.pending['command']; self.data['samples'][command].append(self.pending)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp'); temp.write_text(json.dumps(self.data,indent=2),encoding='utf-8'); temp.replace(self.path)
        n=len(self.data['samples'][command]); print(f'[SAVED] {command} {n}/{SAMPLES} | {self.path}',flush=True)
        self.pending=None; self.state='READY'; self.message='SPACE for next sample; return to comfortable start'
        if not self.current():
            self.state='DONE'; self.message='Calibration complete | Q to exit'; print('[COMPLETE] 20 samples saved',flush=True)

    def retry(self):
        if self.state in ('COUNTDOWN','RECORD','REVIEW'):
            self.state='READY'; self.pending=None; self.raw={}; self.message='SPACE to retry'


def self_test():
    import tempfile
    def path(dx,dy,gap=False):
        return [(i*.1,100+dx*max(0,min(1,(i-8)/20)),100+dy*max(0,min(1,(i-8)/20)),'L Palm') for i in range(50) if not gap or not 15<i<30]
    for _,d in COMMANDS:
        x,y={'RIGHT':(40,0),'LEFT':(-40,0),'UP':(0,-40),'DOWN':(0,40)}[d]
        assert features(path(x,y),d,5)['direction_candidate']
        assert not features(path(-x,-y),d,5)['direction_candidate']
    assert not features(path(0,0),'RIGHT',5)['direction_candidate']
    assert features(path(40,0,True),'RIGHT',5) is None
    assert features(path(10,0),'RIGHT',5)['direction_candidate']
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/'demo.json'; c=Calibration(p,5)
        c.begin(0); c.update(2)
        for t,x,y,_ in path(40,0): c.add('L Palm',t+2,(x,y),(0,0))
        c.update(7); assert c.state=='REVIEW'; c.save(); assert len(Calibration(p,5).data['samples']['NEXT'])==1
    print('[PASS] four directions, opposite, stillness, gap, small movement and profile persistence')


def main(profile,seconds):
    import cv2
    import numpy as np
    import mediapipe as mp
    from ultralytics import YOLO
    cal=Calibration(Path(__file__).resolve().parent/'gesture_profiles'/f'{profile}.json',seconds)
    if not cal.current():
        print('[COMPLETE] Existing profile already has 20 samples. Use a different profile for a new session.'); return
    if not MODEL.is_file(): raise FileNotFoundError(MODEL)
    model=YOLO(str(MODEL)); api=mp.solutions.holistic; draw=mp.solutions.drawing_utils
    cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap.release(); cap=cv2.VideoCapture(0)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera unavailable')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    count=0; target=None
    print(f'[READY] Calibration | {profile} | SPACE start, Y save, N retry, Q exit | local only',flush=True)
    try:
        with api.Holistic(model_complexity=0,min_detection_confidence=.5,min_tracking_confidence=.5) as holistic:
            while True:
                ok,frame=cap.read()
                if not ok: break
                t=time.perf_counter(); cal.update(t)
                frame=cv2.resize(cv2.flip(frame,1),(640,480)); rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); rgb.flags.writeable=False
                result=holistic.process(rgb)
                def xy(p): return p.x*640,p.y*480
                def pixel(p): return tuple(map(int,p))
                def valid(p): return 0<=p[0]<=640 and 0<=p[1]<=480
                def visible(p): return p.visibility>=.5 and valid(xy(p))
                for side,hand,ids in [('L',result.left_hand_landmarks,(11,13,15)),('R',result.right_hand_landmarks,(12,14,16))]:
                    if hand:
                        lm=hand.landmark; palm=tuple(sum(xy(lm[i])[k] for i in (0,5,9,13,17))/5 for k in (0,1))
                        if valid(palm): cal.add(f'{side} Palm',t,palm,(0,0))
                        tip,w=xy(lm[8]),xy(lm[0])
                        if valid(tip) and valid(w): cal.add(f'{side} Finger',t,tip,w)
                        draw.draw_landmarks(frame,hand,api.HAND_CONNECTIONS)
                    if result.pose_landmarks:
                        s,e,w=[result.pose_landmarks.landmark[i] for i in ids]
                        if visible(s):
                            for p,part in [(e,'Elbow'),(w,'Wrist')]:
                                if visible(p): cal.add(f'{side} {part}',t,xy(p),xy(s))
                        for a,b in [(s,e),(e,w)]:
                            if visible(a) and visible(b): cv2.line(frame,pixel(xy(a)),pixel(xy(b)),(255,180,0),3)
                        for p in (s,e,w):
                            if visible(p): cv2.circle(frame,pixel(xy(p)),5,(255,180,0),-1)
                if count%4==0:
                    pred=model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),imgsz=416,conf=.4,device='cpu',verbose=False)[0]; detections=[]
                    for b in pred.boxes:
                        if pred.names[int(b.cls[0].item())]!='bottle': continue
                        rect=tuple(map(int,b.xyxy[0].tolist())); p=((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
                        detections.append((float(b.conf[0].item()),rect,p))
                    if target and t-target[0]<=.65:
                        close=[d for d in detections if distance(d[2],target[1][2])<150]
                        if close:
                            d=min(close,key=lambda d:distance(d[2],target[1][2])); target=(t,d); cal.add('Object',t,d[2],(0,0))
                    elif detections:
                        d=max(detections,key=lambda d:d[0]); target=(t,d); cal.add('Object',t,d[2],(0,0))
                    else: target=None
                count+=1
                if target and t-target[0]<=.65:
                    _,(x1,y1,x2,y2),_=target[1]; cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),2)
                panel=np.full((480,480,3),24,dtype=np.uint8)
                def text(s,y,c=(230,230,230),size=.52): cv2.putText(panel,s,(12,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,1,cv2.LINE_AA)
                text('LifeLink | Personalized Calibration',28,size=.65); text('Profile: '+profile,55)
                cur=cal.current(); total=sum(len(v) for v in cal.data['samples'].values()); text(f'Total saved: {total}/20',85)
                if cur:
                    c,d=cur; text(f'{c} / {d} | sample {len(cal.data["samples"][c])+1}/5',125,(100,240,100),.72)
                text(cal.state,165,(0,190,255),.75)
                if cal.state=='COUNTDOWN': text(f'Hold still: {max(0,cal.start-t):.1f}s',205)
                if cal.state=='RECORD': text(f'GO | remaining: {max(0,cal.start+seconds-t):.1f}s',205,(100,240,100))
                if cal.pending:
                    for i,name in enumerate(cal.pending['candidate_channels'][:8]):
                        f=cal.pending['channels'][name]['features']; text(f'{name}: {f["displacement_px"]:.1f} px',230+i*22)
                text(cal.message,425,size=.43); text('SPACE start | Y save | N retry | Q exit',455,size=.48)
                cv2.imshow('LifeLink Calibration (LOCAL ONLY)',np.hstack((frame,panel)))
                key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27): break
                if key==32: cal.begin(time.perf_counter())
                if key==ord('y'): cal.save()
                if key==ord('n'): cal.retry()
    finally:
        cap.release(); cv2.destroyAllWindows(); print('[STOPPED] Camera released',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--profile',default='patient_demo'); parser.add_argument('--seconds',type=float,default=5); parser.add_argument('--self-test',action='store_true'); args=parser.parse_args()
    if args.self_test: self_test()
    else:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',args.profile): parser.error('Use letters, digits, underscore or hyphen for profile')
        if not 3<=args.seconds<=12: parser.error('--seconds must be 3 to 12')
        main(args.profile,args.seconds)
