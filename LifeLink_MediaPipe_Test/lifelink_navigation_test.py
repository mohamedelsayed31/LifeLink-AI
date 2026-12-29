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
        self.radius=max(5.,min(16.,typical*.05))
        if name=='Object': self.radius=max(16.,self.radius)
        self.return_radius=max(12.,min(35.,typical*.10))
        self.onset=max(8.,min(22.,min_gate*.24)); self.min_gate=min_gate
        self.reset()
    def reset(self):
        self.last=None; self.anchor=None; self.smooth=None; self.history=deque(); self.recent=deque(maxlen=3); self.raw=[]; self.state='WAIT_REST'
        self.anchor_time=None; self.stable=False; self.peak=0.
    def update(self,t,p):
        if self.last is not None and t-self.last>self.gap:
            self.history.clear(); self.recent.clear(); self.smooth=None
        self.last=t
        self.recent.append(p)
        filtered=tuple(median(x[k] for x in self.recent) for k in (0,1)) if self.name=="Object" else p
        self.smooth=filtered if self.smooth is None else tuple(.55*a+.45*b for a,b in zip(filtered,self.smooth))
        self.history.append((t,self.smooth,p))
        while len(self.history)>1 and self.history[1][0]<=t-.55: self.history.popleft()
        errors=sorted(dist(x,self.smooth) for _,x,_ in self.history)
        self.stable=len(errors)>=3 and t-self.history[0][0]>=.45 and errors[int(.8*(len(errors)-1))]<=self.radius and dist(self.history[0][1],self.smooth)<=1.5*self.radius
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
        self.events=0; self.records=[]; self.auto_rearms=0; self.manual_resets=0; self.last_diagnostic={}; self.reset()
    def reset(self):
        for tr in self.tracks.values(): tr.reset()
        self.state='WAIT'; self.start=None; self.trigger=None; self.buffer=deque(); self.last_paths={}; self.lock_names=set(); self.quiet_since=None; self.start_anchors={}; self.return_groups={}; self.return_limits={}; self.return_endpoints={}; self.locked_at=None; self.last_wait_log=None; self.rearm_records=getattr(self,"rearm_records",[]); self.rejected_lock=False; self.recovery_since=None; self.recovery_positions={}; self.small_since=None
    def finish(self,t,decision):
        self.last_paths={n:list(tr.raw) for n,tr in self.tracks.items() if tr.raw}
        # Keep the original reference, never adopt the endpoint as neutral.
        # Prefer an actually matched channel. A lost secondary trigger is not
        # required for return when the matched channel is on the same arm.
        name=decision[1] if decision[0]!='REJECTED' else self.trigger
        if name not in self.start_anchors: name=self.trigger
        self.lock_names={name} if name in self.start_anchors else set()
        obj=self.tracks.get('Object')
        if obj and 'Object' in self.start_anchors and obj.peak>=obj.min_gate:
            self.lock_names.add('Object')
        self.last_diagnostic=dict(trigger=self.trigger,lock_names=sorted(self.lock_names),
            duration_s=round(t-self.started,3),channels={n:{'points':len(tr.raw),
            'peak_px':round(tr.peak,1),'fresh':tr.fresh(t),
            'max_gap_s':round(max((b[0]-a[0] for a,b in zip(tr.raw,tr.raw[1:])),default=0),3)}
            for n,tr in self.tracks.items() if n in self.start_anchors},
            paths=self.last_paths)
        for n,tr in self.tracks.items(): tr.state='LOCKED' if n in self.lock_names else 'WAIT_REST'
        self.state='LOCKED'; self.quiet_since=None; self.locked_at=t; self.last_wait_log=None
        self.configure_return()
        self.rejected_lock=decision[0]=='REJECTED'
        if decision[0]!='REJECTED': self.events+=1
        return decision

    def configure_return(self):
        # Original start anchors remain immutable. Alternative witnesses must
        # have actually moved in the same direction during this event.
        self.return_groups={}; self.return_limits={}; self.return_endpoints={}
        for n,tr in self.tracks.items():
            if n not in self.start_anchors or not tr.raw or tr.smooth is None: continue
            a=self.start_anchors[n]; end=tr.smooth; excursion=dist(end,a)
            if excursion<max(8.,tr.onset): continue
            self.return_endpoints[n]=end
            self.return_limits[n]=min(55.,max(tr.return_radius,.25*excursion),.40*excursion)
        for primary in self.lock_names:
            witnesses=[primary]
            if primary!='Object' and primary in self.return_endpoints:
                a=self.start_anchors[primary]; e=self.return_endpoints[primary]
                v=(e[0]-a[0],e[1]-a[1]); mag=dist(v,(0,0))
                for n in self.return_endpoints:
                    if n==primary or n=='Object' or n[0]!=primary[0] or not n.endswith(('Palm','Wrist','Elbow')): continue
                    tr=self.tracks[n]; b=self.start_anchors[n]; q=self.return_endpoints[n]
                    w=(q[0]-b[0],q[1]-b[1]); m=dist(w,(0,0))
                    if m<max(tr.onset,.65*tr.min_gate) or len(tr.raw)<5: continue
                    if mag*m and sum(x*y for x,y in zip(v,w))/(mag*m)>=.75: witnesses.append(n)
            self.return_groups[primary]=witnesses

    def return_status(self,t):
        report={}
        for primary,names in self.return_groups.items():
            states={}
            for n in names:
                tr=self.tracks[n]; a=self.start_anchors[n]
                delta=dist(tr.smooth,a) if tr.smooth is not None else None
                limit=self.return_limits.get(n,tr.return_radius)
                endpoint=self.return_endpoints.get(n)
                # Endpoint cannot be declared a new neutral, even after a gap.
                reversed_enough=endpoint is None or (tr.smooth is not None and dist(tr.smooth,endpoint)>=.60*dist(endpoint,a))
                ok=tr.fresh(t) and tr.stable and delta is not None and delta<=limit and reversed_enough
                states[n]={'delta_px':round(delta,1) if delta is not None else None,'limit_px':round(limit,1),'fresh':tr.fresh(t),'stable':tr.stable,'returned':bool(ok)}
            good=[n for n,v in states.items() if v['returned']]
            # A live primary still near its endpoint vetoes alternative return.
            primary_tr=self.tracks[primary]; primary_delta=states[primary]['delta_px']
            endpoint=self.return_endpoints.get(primary)
            if primary not in good and primary_tr.fresh(t) and endpoint is not None and primary_delta is not None and primary_delta>.55*dist(endpoint,self.start_anchors[primary]): good=[]
            report[primary]={'witnesses':states,'returned_by':good[0] if good else None}
        return report

    def recover_rejected(self,t):
        # Only a rejected event may acquire a new neutral. A successful
        # command must still return to its pre-event reference as in V4.
        # No command can be produced during the recovery hold.
        fresh={n:tr for n,tr in self.tracks.items() if tr.fresh(t)}
        if not fresh or not all(tr.stable for tr in fresh.values()):
            self.recovery_since=None; self.recovery_positions={}; return False
        if set(fresh)!=set(self.recovery_positions) or any(
            dist(tr.smooth,self.recovery_positions[n])>tr.radius for n,tr in fresh.items()):
            self.recovery_since=t; self.recovery_positions={n:tr.smooth for n,tr in fresh.items()}; return False
        return self.recovery_since is not None and t-self.recovery_since>=3.0

    def priority(self,n):
        tr=self.tracks[n]
        weight=1.0 if n=='Object' or n.endswith(('Palm','Wrist')) else .60
        return weight*tr.displacement()/max(tr.min_gate,1.)

    def replacement(self,t):
        # Handover only within the same arm, with continuous independent
        # measurements from the original baseline and compatible direction.
        old=self.tracks[self.trigger]
        if self.trigger=='Object' or old.anchor is None or old.smooth is None: return None
        a=tuple(x-y for x,y in zip(old.smooth,old.anchor)); la=dist(a,(0,0))
        if la<old.onset: return None
        out=[]
        for n in self.start_anchors:
            tr=self.tracks[n]
            if n==self.trigger or n=='Object' or n[0]!=self.trigger[0] or not tr.fresh(t): continue
            if tr.displacement()<max(tr.onset,.60*tr.min_gate): continue
            pts=tr.raw
            if len(pts)<5 or pts[0][0]>.65 or any(b[0]-a[0]>tr.gap for a,b in zip(pts,pts[1:])): continue
            v=tuple(x-y for x,y in zip(tr.smooth,tr.anchor)); lv=dist(v,(0,0))
            if lv and sum(x*y for x,y in zip(a,v))/(la*lv)>=.80: out.append(n)
        return max(out,key=self.priority) if out else None

    def update(self,t,observations):
        for n,p in observations.items():
            if n in self.tracks: self.tracks[n].update(t,p)
        if self.state=='LOCKED':
            # No reacquisition at an endpoint after a tracking loss; return or reset explicitly.
            report=self.return_status(t)
            returned=bool(report) and all(v['returned_by'] is not None for v in report.values())
            if returned:
                if self.quiet_since is None: self.quiet_since=t
                elif t-self.quiet_since>=.25:
                    self.rearm_records.append({'type':'automatic','wait_s':round(t-self.locked_at,3),'return':report})
                    self.auto_rearms+=1; self.reset()
            else:
                self.quiet_since=None
                if self.rejected_lock and self.recover_rejected(t):
                    self.rearm_records.append({'type':'automatic_recovery','wait_s':round(t-self.locked_at,3),'new_neutral_channels':sorted(self.recovery_positions),'return':report})
                    self.auto_rearms+=1; self.reset()
            return None
        self.buffer.append((t,dict(observations)))
        while self.buffer and self.buffer[0][0]<t-1.2: self.buffer.popleft()
        if self.state=='WAIT':
            for tr in self.tracks.values():
                if not tr.fresh(t): tr.anchor=None; tr.state='WAIT_REST'
                else: tr.arm(t)
            candidates=[n for n,tr in self.tracks.items() if tr.fresh(t) and tr.anchor is not None and tr.displacement()>=tr.onset]
            if not candidates: return None
            self.trigger=max(candidates,key=self.priority)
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
        if not primary.fresh(t):
            alternate=self.replacement(t)
            if alternate is None: return self.finish(t,('REJECTED','-',None,'trigger tracking lost'))
            self.trigger=alternate; primary=self.tracks[alternate]; self.quiet_since=None
        if 'Object' in self.start_anchors:
            obj=self.tracks['Object']
            if obj.peak>=obj.min_gate and not obj.fresh(t): return self.finish(t,('REJECTED','-',None,'moving object tracking lost'))
        age=t-self.started
        significant=[tr for n,tr in self.tracks.items() if n in self.start_anchors and tr.fresh(t) and tr.displacement()>=.8*tr.min_gate]
        # Prefer a fully observed gross-motion channel for end detection;
        # jitter in secondary finger/elbow tracks should not delay the event.
        leaders=[tr for tr in significant if tr.name=='Object' or tr.name.endswith(('Palm','Wrist'))]
        leader=max(leaders or significant,key=lambda tr:self.priority(tr.name),default=None)
        independent=[tr for tr in significant if leader and tr is not leader and
            (tr.name=='Object' or leader.name=='Object' or tr.name[0]!=leader.name[0])]
        settled=leader is not None and leader.stable and all(tr.stable for tr in independent)
        if age>=1.1 and settled:
            if self.quiet_since is None: self.quiet_since=t
        else: self.quiet_since=None
        # Cancel sub-threshold captures only after an observed quiet period.
        # Never lower the personalized amplitude or DTW acceptance gates.
        small=all(self.tracks[n].peak<.8*self.tracks[n].min_gate for n in self.start_anchors)
        if small and primary.stable:
            if self.small_since is None: self.small_since=t
            elif age>=2.0 and t-self.small_since>=.8:
                return self.finish(t,('REJECTED','-',None,'small motion settled'))
        else: self.small_since=None
        if age>=10:
            return self.finish(t,('REJECTED','-',None,'movement timeout'))
        if self.quiet_since is None or t-self.quiet_since<.30: return None
        query=query_features({n:tr.raw for n,tr in self.tracks.items() if n in self.start_anchors and tr.fresh(t)},t-self.start)
        decision=predict(query,self.bank)
        return self.finish(t,decision)
    @property
    def status(self):
        if self.state=='LOCKED': return 'RECOVERY: HOLD STILL' if self.rejected_lock else 'RETURN TO NEUTRAL'
        if self.state=='CAPTURING': return 'CAPTURING'
        if any(tr.anchor is not None for tr in self.tracks.values()): return 'READY'
        return 'HOLD STILL TO ARM'

def neutral_bottle_candidate(detections,engine):
    # Only reacquire a single strong bottle near the original neutral point.
    # This is rearming, not recovery of an interrupted command or identity proof.
    if engine.state!='LOCKED' or 'Object' not in engine.lock_names: return None
    anchor=engine.start_anchors['Object']
    limit=engine.return_limits.get('Object',engine.tracks['Object'].return_radius)
    strong=[d for d in detections if d[0]>=.4]
    return strong[0] if len(strong)==1 and dist(strong[0][2],anchor)<=limit else None


def live(data,camera,sink=None):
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
    idx=0; target=None; last_rearms=0; last=('WAITING','-',None,''); fps=0
    session_start=time.perf_counter()
    transport = "NAVIGATION TEST" if sink else "LOCAL ONLY"
    print(f'[READY] {data["profile"]} | automatic continuous | {transport}',flush=True)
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
                    active=engine.state=='CAPTURING' or (engine.state=='LOCKED' and not engine.rejected_lock)
                    d=choose_bottle(ds,target,t,active)
                    if engine.state=='LOCKED' and not engine.rejected_lock and (target is None or t-target[0]>.65):
                        d=neutral_bottle_candidate(ds,engine)
                    if d is not None:
                        target=(t,d); add('Object',d[2])
                    elif target is not None and t-target[0]>.65 and not active: target=None
                idx+=1
                if target and t-target[0]<=.65:
                    _,(x1,y1,x2,y2),_=target[1]; cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),2)
                event=engine.update(t,obs)
                if engine.auto_rearms!=last_rearms:
                    last_rearms=engine.auto_rearms; target=None
                    message='New neutral after rejection' if engine.rearm_records[-1]['type']=='automatic_recovery' else 'Returned to neutral'
                    print(f'[AUTO_READY] {message} | count={last_rearms}',flush=True)
                if engine.state=='LOCKED' and (engine.last_wait_log is None or t-engine.last_wait_log>=2):
                    engine.last_wait_log=t
                    info=engine.return_status(t)
                    detail='; '.join(n+': '+', '.join(k+' '+('LOST' if not v['fresh'] else f"{v['delta_px']}/{v['limit_px']}px "+('stable' if v['stable'] else 'moving')) for k,v in g['witnesses'].items()) for n,g in info.items())
                    print('[RETURN_WAIT] '+detail,flush=True)
                if event:
                    last=event
                    engine.records.append(dict(time_s=t-session_start,command=event[0],source=event[1],distance=event[2],reason=event[3],diagnostic=engine.last_diagnostic))
                    print(f'[EVENT] {event[0]} | {event[1]} | distance={event[2]} | {event[3]} | {transport}',flush=True)
                    if sink is not None:
                        sink(event)
                panel=np.full((480,430,3),24,dtype=np.uint8)
                def text(s,y,color=(225,225,225),scale=.48): cv2.putText(panel,s,(12,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                text('LifeLink | Navigation Test',26,scale=.68); text(data['profile'],50)
                text(engine.status,82,(100,240,100),.62)
                if engine.state=='LOCKED' and engine.rejected_lock:
                    text('Return or hold new neutral for 3s',102,(0,200,255),.43)
                for i,(name,tr) in enumerate(engine.tracks.items()):
                    text(f'{name:10} {tr.state}',120+i*25)
                # Draw real trajectories of absolute-coordinate channels on camera.
                for name,tr in engine.tracks.items():
                    if name!='Object' and not name.endswith('Palm'): continue
                    path=tr.raw if tr.state=='MOVING' else engine.last_paths.get(name,[])
                    color=(0,165,255) if name=='Object' else (70,230,100)
                    for a,b in zip(path,path[1:]):
                        cv2.line(frame,(int(a[1]),int(a[2])),(int(b[1]),int(b[2])),color,2)
                if engine.state=='LOCKED':
                    info=engine.return_status(t)
                    for i,(n,g) in enumerate(info.items()):
                        v=g['witnesses'][n]
                        msg=f"{n}: {v['delta_px']}/{v['limit_px']} px" if v['fresh'] else n+': tracking lost'
                        text(msg,270+i*22,(0,200,255),.50)
                    for n in {k for g in engine.return_groups.values() for k in g}:
                        if n=='Object' or n.endswith('Palm'):
                            p=tuple(map(int,engine.start_anchors[n])); r=int(engine.return_limits.get(n,engine.tracks[n].return_radius))
                            cv2.circle(frame,p,max(5,r),(0,255,255),2); cv2.putText(frame,'NEUTRAL '+n,p,cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1)
                text('LAST: '+last[0],335,(100,240,100) if last[0]!='REJECTED' else (0,180,255),.7)
                text('Matched channel: '+last[1],363); text('DTW distance: '+(f'{last[2]:.3f}' if last[2] is not None else '-'),389)
                text(f'Accepted: {engine.events} | Auto ready: {engine.auto_rearms}',418); text('Q exit | R reset | '+transport,454)
                cv2.imshow('LifeLink Continuous Recognition',np.hstack((frame,panel)))
                elapsed=time.perf_counter()-t; fps=.9*fps+.1/max(elapsed,1e-6)
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==ord('r'):
                    engine.rearm_records.append({'type':'manual','state':engine.state,'return':engine.return_status(t) if engine.state=='LOCKED' else {}})
                    engine.manual_resets+=1; engine.reset(); target=None; last=('RESET','-',None,''); print('[RESET] Neutral reacquisition',flush=True)
    finally:
        cap.release(); cv2.destroyAllWindows(); print(f'[STOPPED] accepted events={engine.events}; auto_rearms={engine.auto_rearms}; manual_resets={engine.manual_resets}; camera released',flush=True)
        path=ROOT/f'navigation_session_{time.time_ns()}.json'
        path.write_text(json.dumps(dict(profile=data['profile'],events=engine.records,accepted=engine.events,auto_rearms=engine.auto_rearms,manual_resets=engine.manual_resets,rearm_records=engine.rearm_records,session_seconds=time.perf_counter()-session_start),indent=2),encoding='utf-8')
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
    # Three consecutive commands with no manual reset.
    engine=Continuous(bank); events=[]
    for i in range(450):
        j=i%150; f=max(0,min(1,(j-20)/20))-max(0,min(1,(j-80)/20))
        dx,dy=[(100,0),(-100,0),(0,-100)][i//150]
        ev=engine.update(i*.05,{'L Palm':(dx*f,dy*f)})
        if ev: events.append(ev[0])
    assert events==['NEXT','PREVIOUS','CONFIRM'] and engine.auto_rearms==3,(events,engine.auto_rearms)
    # Same-side tracking handover uses a complete, direction-compatible path.
    engine=Continuous(multi); events=[]
    for i in range(150):
        f=max(0,min(1,(i-20)/20))-max(0,min(1,(i-80)/20))
        obs={'L Wrist':(90*f,0)}
        if i<32 or i>=100: obs['L Palm']=(100*f,0)
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
    assert events==['NEXT'] and engine.auto_rearms==1,(events,engine.auto_rearms)
    # Losing the moving bottle must not be silently replaced by hand motion.
    engine=Continuous(multi); events=[]
    for i in range(75):
        f=max(0,min(1,(i-20)/20)); obs={'L Palm':(65*f,0)}
        if i<34: obs['Object']=(130*f,0)
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
    assert events==['REJECTED'],events
    print('[PASS] Consecutive commands, automatic neutral rearm, same-arm handover, moving-object loss rejection')

    # Return at a comfortable offset rather than exactly the initial pixel.
    engine=Continuous(bank); events=[]
    for i in range(180):
        f=max(0,min(1,(i-20)/20)); r=max(0,min(1,(i-95)/20))
        ev=engine.update(i*.05,{'L Palm':(100*f-80*r,0)})
        if ev: events.append(ev[0])
        if i==90: assert engine.auto_rearms==0, 'endpoint must not rearm'
    assert events==['NEXT'] and engine.auto_rearms==1,(events,engine.auto_rearms)
    # One returned same-arm witness can unlock after the matched channel
    # disappears, but only if its own pre-event baseline is reached.
    engine=Continuous(multi); events=[]
    for i in range(180):
        f=max(0,min(1,(i-20)/20))-max(0,min(1,(i-95)/20))
        obs={'L Palm':(100*f,0),'L Wrist':(100*f,0)}
        if engine.state=='LOCKED' and engine.lock_names:
            n=next(iter(engine.lock_names)); obs.pop(n,None)
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
        if i==90: assert engine.auto_rearms==0
    assert events==['NEXT'] and engine.auto_rearms==1,(events,engine.auto_rearms)
    # Object return must never be replaced with an unrelated palm return.
    engine=Continuous(multi); events=[]
    for i in range(180):
        f=max(0,min(1,(i-20)/20)); r=max(0,min(1,(i-95)/20))
        obs={'L Palm':(100*(f-r),0),'L Wrist':(100*(f-r),0)}
        if i%4==0: obs['Object']=(100*f,0)
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
    assert events==['NEXT'] and engine.auto_rearms==0,(events,engine.auto_rearms)
    assert neutral_bottle_candidate([(.9,(0,0,10,10),(100,0))],engine) is None
    candidate=(.9,(0,0,10,10),(0,0))
    assert neutral_bottle_candidate([candidate],engine)==candidate
    assert neutral_bottle_candidate([candidate,(.8,(0,0,10,10),(100,0))],engine) is None
    print('[PASS] Offset neutral return, same-arm return witness, endpoint lock, mandatory object return, guarded neutral bottle reacquisition')

    # Rejected movement, loss and no observations must not arm a command.
    engine=Continuous(bank); events=[]
    for i in range(120):
        obs={'L Palm':(max(0,i-20)*5,0)} if i<28 else {}
        ev=engine.update(i*.05,obs)
        if ev: events.append(ev[0])
    assert events==['REJECTED'] and engine.auto_rearms==0,(events,engine.auto_rearms)
    # A deliberate stable new rest position after rejection can recover.
    for i in range(120,220):
        ev=engine.update(i*.05,{'L Palm':(150,0)})
        if ev: events.append(ev[0])
        if i==155: assert engine.auto_rearms==0
    assert events==['REJECTED'] and engine.auto_rearms==1,(events,engine.auto_rearms)
    assert engine.rearm_records[-1]['type']=='automatic_recovery'
    for i in range(220,380):
        j=i-220; f=max(0,min(1,(j-20)/20))-max(0,min(1,(j-95)/20))
        ev=engine.update(i*.05,{'L Palm':(150+100*f,0)})
        if ev: events.append(ev[0])
    assert events==['REJECTED','NEXT'] and engine.auto_rearms==2,(events,engine.auto_rearms)
    # Small displacement that triggers capture but cannot meet the gate.
    engine=Continuous(bank); events=[]; reason=[]
    for i in range(150):
        f=max(0,min(1,(i-20)/10))
        ev=engine.update(i*.05,{'L Palm':(20*f,0)})
        if ev: events.append(ev[0]); reason.append(ev[3])
    assert events==['REJECTED'] and reason==['small motion settled'],(events,reason)
    assert engine.auto_rearms==1
    print('[PASS] Rejected-only recovery, no recovery without tracking, next command after recovery, small-motion cancellation')



class NavigationLink:
    """Local demo transport. Only NEXT and PREVIOUS, never replay or retry."""
    def __init__(self, room, key, port=5050):
        import socket
        self.room=str(room)
        self.sock=socket.create_connection(('127.0.0.1',port),timeout=2)
        self.reader=self.sock.makefile('r',encoding='utf-8')
        self.closed=False
        try:
            self.write(dict(type='hello',role='vision',room=self.room,key=key,user_id='',lang='en'))
            reply=self.read()
            if reply.get('type')!='welcome' or reply.get('role')!='vision' or str(reply.get('room'))!=self.room:
                raise RuntimeError('Vision handshake rejected')
            print('[TCP_CONNECTED] patient navigation demo | room='+self.room,flush=True)
        except BaseException:
            self.close(); raise
    def write(self,msg):
        self.sock.sendall((json.dumps(msg)+'\n').encode('utf-8'))
    def read(self):
        line=self.reader.readline()
        if not line: raise RuntimeError('TCP disconnected')
        return json.loads(line)
    def close(self):
        if not self.closed:
            self.closed=True
            try: self.reader.close()
            finally: self.sock.close()
    def __call__(self,event):
        command,channel,distance,reason=event
        if command not in ('NEXT','PREVIOUS') or reason!='match':
            print('[NOT_SENT] '+command,flush=True); return False
        if self.closed:
            print('[NOT_SENT] transport closed',flush=True); return False
        try:
            # Legacy hand-mode routing only; keep actual channel in local logs.
            # DTW distance is not a calibrated confidence probability.
            self.write(dict(type='input_event',room=self.room,command=command,source='hand',score=None))
            reply=self.read()
            if reply.get('type')!='input_event_accepted' or reply.get('command')!=command or str(reply.get('room'))!=self.room:
                raise RuntimeError('Unexpected acknowledgement')
            print(f'[TCP_ACK] {command} | channel={channel} | legacy route=hand',flush=True)
            return True
        except Exception as exc:
            self.close()
            print(f'[TCP_DISABLED] {type(exc).__name__}: acknowledgement uncertain; no retry. Restart explicitly.',flush=True)
            return False

if __name__=='__main__':
    import os,getpass
    parser=argparse.ArgumentParser(description='LifeLink local navigation integration test; CONFIRM/BACK never transmitted')
    parser.add_argument('--profile',default=str(ROOT/'gesture_profiles'/'patient_A_multimodal.json'))
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--room',default='204')
    parser.add_argument('--connect',action='store_true',help='Explicitly enable localhost patient navigation')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test: self_test()
    elif not args.connect: live(load_profile(args.profile),args.camera)
    else:
        if not args.room.isdigit() or len(args.room)>8: parser.error('room must be numeric (max 8 digits)')
        data=load_profile(args.profile)
        key=os.environ.get('LIFELINK_VISION_KEY') or getpass.getpass('Existing local demo vision key: ')
        link=NavigationLink(args.room,key)
        try: live(data,args.camera,link)
        finally: link.close()
