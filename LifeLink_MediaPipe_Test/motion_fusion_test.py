"""LifeLink phase 5: local motion segmentation and fusion prototype; no network or commands.
Directions are in mirrored screen coordinates. All thresholds are provisional.
"""
from collections import deque
from pathlib import Path
import math
import time

WINDOW = 1.0
MIN_SHIFT = 18.0  # pixels at 640x480, not a clinical or personalized threshold
MIN_SPEED = 18.0
MODEL = Path(__file__).resolve().parent / 'yolo26n.pt'
OBJECTS = {'bottle', 'cup', 'cell phone', 'remote', 'book', 'mouse',
           'keyboard', 'sports ball', 'spoon', 'fork', 'bowl', 'banana', 'apple', 'orange'}


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


class Motion:
    def __init__(self, gap=0.30):
        self.samples = deque()
        self.gap = gap
        self.last = None
        self.draw_points = deque()
        self.segment = Segment(gap)
        self.events = []

    def add(self, t, p, origin=(0, 0)):
        if self.last is None or t-self.last > self.gap:
            self.samples.clear()
            self.draw_points.clear()
        x, y = p[0]-origin[0], p[1]-origin[1]
        if self.samples:
            _, a, b = self.samples[-1]
            x, y = 0.65*x+0.35*a, 0.65*y+0.35*b
        self.samples.append((t, x, y))
        self.draw_points.append((t, (x+origin[0], y+origin[1])))
        self.last = t
        event=self.segment.update(t,(x,y))
        if event: self.events.append(event)
        while self.samples and t-self.samples[0][0] > WINDOW:
            self.samples.popleft()
            self.draw_points.popleft()

    def metrics(self, now):
        if self.last is None or now-self.last > self.gap:
            return 'LOST', 0., 0., 0., 0.
        s = list(self.samples)
        duration = s[-1][0]-s[0][0]
        if len(s) < 4 or duration < 0.18:
            return 'WAIT', 0., 0., duration, 0.
        dx, dy = s[-1][1]-s[0][1], s[-1][2]-s[0][2]
        net = math.hypot(dx, dy)
        path = sum(distance(a[1:], b[1:]) for a,b in zip(s,s[1:]))
        straight = net/max(path, 1e-9)
        speed = net/duration
        if net < MIN_SHIFT or speed < MIN_SPEED:
            label = 'STILL/SMALL'
        elif straight < 0.65:
            label = 'IRREGULAR'
        elif abs(dx) >= 1.35*abs(dy):
            label = 'RIGHT' if dx > 0 else 'LEFT'
        elif abs(dy) >= 1.35*abs(dx):
            label = 'DOWN' if dy > 0 else 'UP'
        else:
            label = 'DIAGONAL'
        return label, net, speed, duration, straight



# Provisional event segmentation; no commands leave this diagnostic process.
REST_TIME = .32
REST_RADIUS = 9.0
ONSET = 17.0
MIN_EVENT = 30.0
MAX_EVENT = 3.5
DIRECTIONS = {'RIGHT':'NEXT','LEFT':'PREVIOUS','UP':'CONFIRM','DOWN':'BACK'}

class Segment:
    def __init__(self, gap=.30):
        self.gap=gap
        self.reset()

    def reset(self):
        self.history=deque()
        self.points=[]
        self.anchor=None
        self.last=None
        self.state='WAIT_REST'

    def update(self,t,p):
        if self.last is not None and t-self.last>self.gap:
            self.reset()
        self.last=t
        self.history.append((t,p))
        while len(self.history)>1 and self.history[1][0]<=t-REST_TIME:
            self.history.popleft()
        stable=(len(self.history)>=3 and t-self.history[0][0]>=REST_TIME and
                max(distance(q,p) for _,q in self.history)<=REST_RADIUS)
        if self.state=='WAIT_REST':
            if stable:
                self.anchor=p; self.state='ARMED'
        elif self.state=='ARMED':
            if distance(p,self.anchor)>=ONSET:
                self.points=[(self.history[0][0],self.anchor),(t,p)]
                self.state='MOVING'
            elif stable:
                self.anchor=p
        elif self.state=='MOVING':
            self.points.append((t,p))
            duration=t-self.points[0][0]
            if duration>MAX_EVENT:
                self.reset(); return None
            if stable:
                start,a=self.points[0]; end,b=self.points[-1]
                dx,dy=b[0]-a[0],b[1]-a[1]
                net=distance(a,b)
                length=sum(distance(x[1],y[1]) for x,y in zip(self.points,self.points[1:]))
                straight=net/max(length,1e-9)
                self.state='ARMED'; self.anchor=p; self.points=[]
                direction=None
                if net>=MIN_EVENT and straight>=.70:
                    if abs(dx)>=1.35*abs(dy): direction='RIGHT' if dx>0 else 'LEFT'
                    elif abs(dy)>=1.35*abs(dx): direction='DOWN' if dy>0 else 'UP'
                if direction:
                    return (start,end,direction,net,straight)
        return None

class Fusion:
    def __init__(self):
        self.pending=[]
        self.last_added=None
        self.last_result=-1e9

    def add(self,name,event,t):
        self.pending.append((name,event)); self.last_added=t

    def poll(self,t,moving=False):
        if not self.pending or t-self.last_added<.50: return None
        # Never decide while a related source is still segmenting, unless it times out.
        if moving and t-self.last_added<MAX_EVENT: return None
        group=self.pending; self.pending=[]
        if moving or t-self.last_result<.8:
            return ('REJECTED','Busy/cooldown','-')
        # Keep only one latest candidate per source; overlapping sources are a single event.
        by_name={name:event for name,event in group}
        # Finger is wrist-relative and may move opposite to gross arm motion.
        # It is secondary only when same-side gross movement has completed.
        for side in ('L','R'):
            if any(f'{side} {part}' in by_name for part in ('Palm','Wrist','Elbow')):
                by_name.pop(f'{side} Finger',None)
        directions={e[2] for e in by_name.values()}
        if len(directions)!=1:
            return ('REJECTED','Conflicting directions','-')
        direction=next(iter(directions))
        # Source label is a heuristic, not a validated inference of intent.
        if 'Object' in by_name: source='OBJECT (candidate)'
        elif any(n.endswith(('Wrist','Elbow')) for n in by_name): source='ARM (candidate)'
        else: source='HAND (candidate)'
        self.last_result=t
        return (DIRECTIONS[direction],source, direction)


def event_self_test():
    for direction,delta in [('RIGHT',(80,0)),('LEFT',(-80,0)),('UP',(0,-80)),('DOWN',(0,80))]:
        s=Segment(); results=[]
        for i in range(55):
            f=max(0,min(1,(i-12)/16))
            ev=s.update(i*.05,(100+delta[0]*f,100+delta[1]*f))
            if ev: results.append(ev)
        assert len(results)==1 and results[0][2]==direction, results
    s=Segment(); assert not any(s.update(i*.05,(100+(-1)**i*3,100)) for i in range(60))
    s=Segment()
    for i in range(10): s.update(i*.05,(100,100))
    s.update(.5,(130,100)); s.update(1.5,(250,100))
    assert s.state=='WAIT_REST'
    f=Fusion(); ev=(0,1,'RIGHT',80,.9)
    for name in ('L Palm','L Wrist','L Elbow','Object'): f.add(name,ev,1)
    assert f.poll(1.6)==('NEXT','OBJECT (candidate)','RIGHT')
    assert f.poll(2) is None
    f.add('L Palm',ev,3); f.add('R Wrist',(2,3,'LEFT',80,.9),3)
    assert f.poll(3.6)[0]=='REJECTED'
    print('[PASS] Segmentation: four directions, stillness/jitter, tracking gap, fusion and conflict rejection')


def self_test():
    for label, step in [('RIGHT',(5,0)),('LEFT',(-5,0)),('UP',(0,-5)),('DOWN',(0,5)),('STILL/SMALL',(0,0)),('DIAGONAL',(5,5))]:
        m = Motion()
        for i in range(20):
            m.add(i*0.05, (100+i*step[0],100+i*step[1]))
        assert m.metrics(0.95)[0] == label, (label,m.metrics(0.95))
        assert m.metrics(1.5)[0] == 'LOST'
        m.add(2.0,(500,400))
        assert m.metrics(2.0)[0] == 'WAIT'
    m=Motion()
    for i in range(20):
        m.add(i*0.05,(100+5*i,120),(50+5*i,70))
    assert m.metrics(.95)[0]=='STILL/SMALL'
    m=Motion()
    for i in range(20):
        m.add(i*.05,(100+(-1)**i*4,120))
    assert m.metrics(.95)[0]=='STILL/SMALL'
    print('[PASS] Directions, stillness, jitter, relative coordinates and tracking loss')


def main():
    import cv2
    import numpy as np
    import mediapipe as mp
    from ultralytics import YOLO
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)
    model = YOLO(str(MODEL))
    api = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Camera unavailable. Close other camera apps.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    tracks = {f'{side} {part}':Motion() for side in ('L','R') for part in ('Palm','Finger','Wrist','Elbow')}
    tracks['Object'] = Motion(gap=.65)
    fusion=Fusion()
    result_text=('WAITING','Move then pause','-')
    count=0
    target=None
    fps=0.
    last_log=0.
    print('[READY] Motion fusion test | bottle only | Q: exit | R: reset | no commands')
    try:
        with api.Holistic(model_complexity=0,min_detection_confidence=.5,min_tracking_confidence=.5) as holistic:
            while True:
                start=time.perf_counter()
                ok, frame=cap.read()
                if not ok:
                    print('[ERROR] Camera read failed'); break
                t=time.perf_counter()
                frame=cv2.resize(cv2.flip(frame,1),(640,480))
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                rgb.flags.writeable=False
                result=holistic.process(rgb)
                def xy(p): return (p.x*640,p.y*480)
                def visible(p): return p.visibility>=.5 and 0<=p.x<=1 and 0<=p.y<=1
                def pixel(p): return tuple(map(int,p))
                for side, hand, indices in [('L',result.left_hand_landmarks,(11,13,15)),('R',result.right_hand_landmarks,(12,14,16))]:
                    if hand:
                        lm=hand.landmark
                        palm=tuple(sum(xy(lm[i])[k] for i in (0,5,9,13,17))/5 for k in (0,1))
                        if all(0<=p<=limit for p,limit in zip(palm,(640,480))):
                            tracks[f'{side} Palm'].add(t,palm)
                        tip, wrist=xy(lm[8]),xy(lm[0])
                        if all(0<=p<=limit for point in (tip,wrist) for p,limit in zip(point,(640,480))):
                            tracks[f'{side} Finger'].add(t,tip,wrist)
                        drawing.draw_landmarks(frame,hand,api.HAND_CONNECTIONS)
                    if result.pose_landmarks:
                        s,e,w=[result.pose_landmarks.landmark[i] for i in indices]
                        if visible(s):
                            for p,part in [(e,'Elbow'),(w,'Wrist')]:
                                if visible(p): tracks[f'{side} {part}'].add(t,xy(p),xy(s))
                        for a,b in [(s,e),(e,w)]:
                            if visible(a) and visible(b): cv2.line(frame,pixel(xy(a)),pixel(xy(b)),(255,180,0),3)
                        for p,name in [(s,'S'),(e,'E'),(w,'W')]:
                            if visible(p):
                                pos=pixel(xy(p)); cv2.circle(frame,pos,5,(255,180,0),-1)
                                cv2.putText(frame,name,pos,cv2.FONT_HERSHEY_SIMPLEX,.5,(255,180,0),2)
                if count%4==0:
                    pred=model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),imgsz=416,conf=.4,device='cpu',verbose=False)[0]
                    detections=[]
                    for b in pred.boxes:
                        name=pred.names[int(b.cls[0].item())]
                        if name != 'bottle': continue  # controlled object for first fusion test
                        rect=tuple(map(int,b.xyxy[0].tolist()))
                        p=((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
                        detections.append((name,float(b.conf[0].item()),rect,p))
                    # Diagnostic only: follow one object, never jump to a new one mid-track.
                    if target and t-target[0] <= .65:
                        old=target[1]
                        candidates=[d for d in detections if d[0]==old[0] and distance(d[3],old[3])<150]
                        if candidates:
                            d=min(candidates,key=lambda d:distance(d[3],old[3])); target=(t,d)
                            tracks['Object'].add(t,d[3])
                    elif detections:
                        d=max(detections,key=lambda d:d[1]); target=(t,d)
                        tracks['Object']=Motion(gap=.65); tracks['Object'].add(t,d[3])
                    else: target=None
                count+=1
                if target and t-target[0]<=.65:
                    name,conf,(x1,y1,x2,y2),p=target[1]
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),2)
                    cv2.putText(frame,f'{name} {conf:.2f}',(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,165,255),2)
                for name,m in tracks.items():
                    if m.last is None or t-m.last>m.gap: continue
                    color=(0,165,255) if name=='Object' else (255,180,0) if name.endswith(('Wrist','Elbow')) else (100,240,100)
                    pts=[pixel(p) for _,p in m.draw_points]
                    for a,b in zip(pts,pts[1:]): cv2.line(frame,a,b,color,2)
                    if pts: cv2.circle(frame,pts[-1],4,color,-1)
                for name,m in tracks.items():
                    if m.last is not None and t-m.last>m.gap:
                        m.segment.reset(); m.events.clear()
                    for event in m.events: fusion.add(name,event,t)
                    m.events.clear()
                decision=fusion.poll(t,any(m.segment.state=='MOVING' for m in tracks.values()))
                if decision:
                    result_text=decision
                    print('[EVENT] '+' | '.join(decision)+' | LOCAL ONLY',flush=True)
                panel=np.full((480,460,3),24,dtype=np.uint8)
                def txt(text,x,y,color=(225,225,225),size=.48):
                    cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
                txt('LifeLink | Motion Fusion TEST',12,25,size=.65)
                txt('Move, stop, wait for event | Bottle only',12,49)
                txt('Source     Direction       px   px/s   sec',12,82)
                active=[]
                for i,(name,m) in enumerate(tracks.items()):
                    label,net,speed,duration,straight=m.metrics(t)
                    color=(100,240,100) if label in ('LEFT','RIGHT','UP','DOWN') else (165,165,165)
                    txt(f'{name:<9} {label:<12} {net:5.0f} {speed:5.0f} {duration:5.2f}',12,108+i*31,color,size=.46)
                    if label in ('LEFT','RIGHT','UP','DOWN','DIAGONAL','IRREGULAR'):
                        active.append(f'{name}:{label} {net:.0f}px {speed:.0f}px/s {duration:.2f}s straight={straight:.2f}')
                txt('LAST EVENT: '+result_text[0],12,398,(100,240,100) if result_text[0] in DIRECTIONS.values() else (0,190,255),.60)
                txt(result_text[1]+' | '+result_text[2],12,420,size=.46)
                txt(f'FPS {fps:.1f} | R: reset | Q: exit | NO COMMANDS',12,452)
                cv2.imshow('LifeLink Motion Fusion Test',np.hstack((frame,panel)))
                now=time.perf_counter(); current=1/max(now-start,1e-6)
                fps=current if fps==0 else .9*fps+.1*current
                if t-last_log>=.7:
                    last_log=t
                key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27): break
                if key==ord('r'):
                    tracks={name:Motion(gap=m.gap) for name,m in tracks.items()}; target=None; fusion=Fusion(); result_text=('WAITING','Move then pause','-')
                    print('[RESET] Motion history cleared')
    finally:
        cap.release(); cv2.destroyAllWindows()
    print('[STOPPED] Camera released')


if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv: self_test(); event_self_test()
    else: main()
