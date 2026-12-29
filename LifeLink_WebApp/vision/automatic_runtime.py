"""LifeLink continuous personalized recognition, integrated single-station demo.
Requires multimodal_recognition_v3.py and a schema-1 or personalized schema-2 profile. Uses the local authenticated TCP bridge.
Hold briefly, move, pause, then automatic cooldown and fresh arming anywhere.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import base64
import json
import os
from collections import deque, defaultdict
from pathlib import Path
from statistics import median
import time
from multimodal_recognition_v3 import build, load_profile, predict, query_features, dist
from complex_gesture import ComplexGesture, pose_features
from dollar1 import predict_hybrid
from face_analysis import FaceAnalyzer, mesh_points

ROOT = Path(__file__).resolve().parent
TRACKER_CFG = ROOT / 'lifelink_bytetrack.yaml'
HANDHELD = frozenset(('bottle','cup','cell phone','remote','book','mouse','scissors','toothbrush','spoon','fork','apple','orange','banana','sports ball','teddy bear','bowl'))
WINDOW = 'LifeLink | Smart Camera'
COOLDOWN = 1.3
EMERGENCY_HOLD = 3.0  # one finger up, held still: long, so it is never sent by mistake
RETURN_LIMIT = 3.0  # longest wait for the hand/object to come back to its start point
DIRECTION_POLICY = "calibrated-directions-v2"



def motion_axis(dx,dy,minimum=18.):
    """Reject diagonals rather than turn a lateral gesture into confirmation."""
    if max(abs(dx),abs(dy))<minimum: return None
    if abs(dx)>=1.35*abs(dy): return 'NEXT' if dx>0 else 'PREVIOUS'
    if abs(dy)>=1.35*abs(dx): return 'BACK' if dy>0 else 'CONFIRM'
    return 'AMBIGUOUS'


def observed_axes(tracks,anchors,t,window):
    axes={}
    for n,tr in tracks.items():
        if n not in anchors or not tr.fresh(t) or n.endswith('Finger'): continue
        pts=tr.raw
        if len(pts)<5 or pts[0][0]>.65 or pts[-1][0]<window-.65: continue
        if any(not 0<b[0]-a[0]<=tr.gap for a,b in zip(pts,pts[1:])): continue
        first=[p for p in pts if p[0]<=pts[0][0]+.25]
        last=[p for p in pts if p[0]>=pts[-1][0]-.25]
        a=tuple(median(p[k] for p in first) for k in (1,2))
        b=tuple(median(p[k] for p in last) for k in (1,2))
        axis=motion_axis(b[0]-a[0],b[1]-a[1],max(18.,.8*tr.min_gate))
        if axis: axes[n]=axis
    return axes


def arm_direction(side,query,axes):
    """Pose wrist defines gross arm motion, independently of hand landmarks.
    Elbow rotation is supporting evidence, not a competing command.
    """
    wrist=side+' Wrist'; palm=side+' Palm'; elbow=side+' Elbow'
    w,p,e=(axes.get(n) for n in (wrist,palm,elbow))
    lateral=('NEXT','PREVIOUS'); vertical=('CONFIRM','BACK')
    if w=='AMBIGUOUS': return None, 'ambiguous wrist path'
    if w in lateral+vertical:
        if e in lateral and w in lateral and e!=w:
            return None, 'opposed arm motion'
        if p in lateral and w in vertical:
            return None, 'lateral hand / vertical wrist conflict'
        if p in lateral and w in lateral and p!=w:
            return None, 'opposed hand motion'
        return w, 'wrist'
    if p in lateral:
        return p, 'palm'
    if e in lateral+vertical and elbow in query:
        return e, 'elbow fallback'
    if p=='AMBIGUOUS' or e=='AMBIGUOUS': return None, 'ambiguous path'
    return None, 'no gross direction' if p not in vertical else 'vertical palm alone'


def personalized_predict(query,bank,algorithm="dollar1"):
    """Use only the channels/directions present in the activated calibration.

    Every candidate needs a compatible net direction AND a $1/DTW match.
    Independently matched but conflicting commands are rejected, even on the
    same side. This allows small isolated finger/palm motions without making
    a legacy palm movement count as an uncalibrated confirmation.
    """
    eligible=[]
    for cmd,name,template in bank:
        q=query.get(name)
        if q is None: continue
        dx,dy=(v*q['amplitude'] for v in q['direction'])
        if motion_axis(dx,dy,minimum=8.)==cmd:
            eligible.append((cmd,name,template))
    decide=lambda q,b: predict_hybrid(q,b,predict) if algorithm=="dollar1" else predict(q,b)
    accepted=[]
    for name in sorted({n for _,n,_ in eligible}):
        local=decide({name:query[name]},[e for e in eligible if e[1]==name])
        if local[0]!='REJECTED': accepted.append(local)
    if len({d[0] for d in accepted})>1:
        return ('REJECTED','-',None,'conflicting calibrated channels')
    if not accepted:
        # Do not combine a $1 match from one channel with a DTW match
        # from another when neither passed both independently.
        result=decide(query,eligible)
        return result if result[0]=='REJECTED' else ('REJECTED','-',None,'no independently accepted calibrated channel')
    if len({n for _,n,_ in eligible})>1:
        # Keep the original cross-source ambiguity/DTW veto as well.
        joint=decide(query,eligible)
        if joint[0]=='REJECTED': return joint
        if joint[0]!=accepted[0][0]:
            return ('REJECTED','-',None,'joint and independent channels disagree')
    # Agreement across simultaneous channels represents one movement,
    # not multiple dispatches. Continuous.finish applies one cooldown.
    return min(accepted,key=lambda d:float('inf') if d[2] is None else d[2])


def guarded_predict(query,bank,axes,algorithm="dollar1",personalized=False):
    if personalized:
        return personalized_predict(query,bank,algorithm)
    # Select a direction for each arm first, rather than letting each joint
    # independently vote for a different command. DTW is still required.
    directions={s:arm_direction(s,query,axes) for s in ('L','R')}
    eligible=[]
    for cmd,n,f in bank:
        if n=='Object':
            if n not in axes or axes[n]==cmd: eligible.append((cmd,n,f))
            continue
        direction,mode=directions.get(n[0],(None,'unknown'))
        if n.endswith('Finger'):
            # Preserve calibrated finger gestures if no gross arm motion.
            if mode=='no gross direction' and cmd in ('NEXT','PREVIOUS'):
                eligible.append((cmd,n,f))
            continue
        if direction!=cmd or axes.get(n)!=cmd: continue
        if cmd in ('CONFIRM','BACK') and n.endswith('Palm'): continue
        if mode=='elbow fallback' and not n.endswith('Elbow'): continue
        eligible.append((cmd,n,f))
    decision=predict_hybrid(query,eligible,predict) if algorithm=="dollar1" else predict(query,eligible)
    cmd,n,score,why=decision
    if cmd=='REJECTED':
        conflicts=[m for d,m in directions.values() if d is None and m not in ('no gross direction','vertical palm alone')]
        if conflicts: return ('REJECTED',n,score,'; '.join(conflicts))
    return decision


class Track:
    def __init__(self,name,typical,min_gate,personalized=False):
        self.name=name; self.gap=.32 if name.endswith('Finger') else .70  # a fast hand is blurred as easily as an object
        self.radius=max(5.,min(16.,typical*.05))
        if name=='Object': self.radius=max(16.,self.radius)
        elif not personalized and name.endswith(('Palm','Wrist')): self.radius=max(18.,self.radius)  # a held hand is never perfectly still
        self.return_radius=max(12.,min(35.,typical*.10))
        self.onset=max(8.,min(22.,min_gate*.24)); self.min_gate=min_gate
        if personalized and name.endswith(('Finger','Palm')):
            # Small calibrated movement must be able to START a capture.
            # Keep the actual direction, amplitude and template gates intact.
            self.radius=max(2.5 if name.endswith('Finger') else 3.5,min(16.,typical*.06))
            self.onset=max(3. if name.endswith('Finger') else 4.,min(22.,min_gate*.35))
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
    def __init__(self,bank,algorithm="dollar1",personalized=False):
        self.bank=bank; self.algorithm=algorithm; self.personalized=personalized
        sizes=defaultdict(list); groups=defaultdict(list)
        for cmd,name,p in bank:
            sizes[name].append(p['amplitude']); groups[name,cmd].append(p['amplitude'])
        self.tracks={n:Track(n,median(a),min(.45*median(v) for (name,_),v in groups.items() if name==n),personalized=personalized) for n,a in sizes.items()}
        self.events=0; self.records=[]; self.auto_rearms=0; self.manual_resets=0; self.last_diagnostic={}; self.reset()
    def reset(self):
        for tr in self.tracks.values(): tr.reset()
        self.state='WAIT'; self.start=None; self.trigger=None; self.buffer=deque(); self.last_paths={}; self.lock_names=set(); self.quiet_since=None; self.start_anchors={}; self.return_groups={}; self.return_limits={}; self.return_endpoints={}; self.locked_at=None; self.last_wait_log=None; self.rearm_records=getattr(self,"rearm_records",[]); self.rejected_lock=False; self.recovery_since=None; self.recovery_positions={}; self.small_since=None; self.home=None
    def finish(self,t,decision):
        home=self.home_point(t)
        self.last_paths={n:list(tr.raw) for n,tr in self.tracks.items() if tr.raw}
        # Preserve diagnostics for the completed event, not a return target.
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
        self.rejected_lock=decision[0]=='REJECTED'
        if decision[0]!='REJECTED': self.events+=1
        self.begin_cooldown(t,decision[0]=='REJECTED')
        self.home=home
        return decision

    def home_point(self,t):
        # Where the leading channel started, and how far it moved from there.
        seen=[n for n in self.start_anchors if self.tracks[n].fresh(t) and self.tracks[n].smooth is not None]
        if not seen: return None
        n=max(seen,key=lambda n:self.tracks[n].displacement()/max(self.tracks[n].min_gate,1.))
        tr=self.tracks[n]
        return dict(name=n,point=self.start_anchors[n],near=max(.35*tr.displacement(),.5*tr.min_gate),seen=t)

    def returning(self,t,observations):
        # The way back is not a command (UP then down must not become BACK).
        # Back at the start point: be ready at once instead of a blind wait.
        h=self.home
        if h is None: return False
        p=observations.get(h['name'])
        if p is None: return t-h['seen']<=.5
        h['seen']=t
        if dist(p,h['point'])<=h['near']:
            if t-self.locked_at<.25: return True
            self.locked_at=t-COOLDOWN; self.home=None; return False
        return t-self.locked_at<RETURN_LIMIT

    def begin_cooldown(self,t,rejected=False):
        # Same timed auto-reset as the original gesture and object clients.
        self.state='LOCKED'; self.locked_at=t; self.rejected_lock=rejected; self.home=None
        self.buffer.clear()
        for tr in self.tracks.values(): tr.reset()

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
        if self.state=='LOCKED':
            # Discard all frames during cooldown; no anchor or old trajectory
            # survives into the next capture, including when tracking is lost.
            if self.returning(t,observations): return None
            if t-self.locked_at>=COOLDOWN:
                self.rearm_records.append({'type':'automatic_recovery' if self.rejected_lock else 'automatic','wait_s':round(t-self.locked_at,3)})
                self.auto_rearms+=1; self.reset()
            return None
        for n,p in observations.items():
            if n in self.tracks: self.tracks[n].update(t,p)
        self.buffer.append((t,dict(observations)))
        while self.buffer and self.buffer[0][0]<t-1.2: self.buffer.popleft()
        if self.state=='WAIT':
            for tr in self.tracks.values():
                if not tr.fresh(t): tr.anchor=None; tr.state='WAIT_REST'
                else: tr.arm(t)
            candidates=[n for n,tr in self.tracks.items() if tr.fresh(t) and tr.anchor is not None and tr.displacement()>=tr.onset]
            if not candidates: return None
            preferred=[n for n in candidates if not (n.endswith(('Palm','Finger','Elbow')) and n[0]+' Wrist' in candidates)]
            self.trigger=max(preferred or candidates,key=self.priority)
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
            if alternate is None:
                if all(self.tracks[n].peak<.8*self.tracks[n].min_gate for n in self.start_anchors):
                    self.reset(); return None  # a still hand was lowered: not a failed move, no pause
                return self.finish(t,('REJECTED','-',None,'trigger tracking lost'))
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
        axes=observed_axes(self.tracks,self.start_anchors,t,t-self.start)
        decision=guarded_predict(query,self.bank,axes,self.algorithm,personalized=self.personalized)
        return self.finish(t,decision)
    @property
    def status(self):
        if self.state=='LOCKED': return 'RETURN TO START' if self.home else 'COOLDOWN'
        if self.state=='CAPTURING': return 'CAPTURING'
        if any(tr.anchor is not None for tr in self.tracks.values()): return 'READY'
        return 'HOLD STILL TO ARM'

def handheld_candidates(detections):
    # Same size and confidence criteria as the original YOLO object client.
    return [d for d in detections if d[3] in HANDHELD and d[0]>=.35
            and d[1][2]-d[1][0]>=25 and d[1][3]-d[1][1]>=25
            and (d[1][2]-d[1][0])*(d[1][3]-d[1][1])<=640*480*.25]


def hand_distance(d,hands):
    x1,y1,x2,y2=d[1]
    return min((dist((x,y),(max(x1,min(x,x2)),max(y1,min(y,y2)))) for x,y in hands),default=float('inf'))


def choose_object(detections,target,t,recording,hands=()):
    ds=handheld_candidates(detections)
    if target is not None:
        if t-target[0]>.65:
            if recording: return None
        else:
            cur=target[1]
            same=sorted((d for d in ds if d[3]==cur[3] and dist(d[2],cur[2])<150),key=lambda d:dist(d[2],cur[2]))
            if len(same)==1 or (len(same)>1 and dist(same[1][2],cur[2])-dist(same[0][2],cur[2])>35): return same[0]
            return None
    if recording: return None
    held=[d for d in ds if hand_distance(d,hands)<=55]
    if held:
        held.sort(key=lambda d:(hand_distance(d,hands),-d[0]))
        if len(held)==1 or hand_distance(held[1],hands)-hand_distance(held[0],hands)>25: return held[0]
        ds=held
    ds.sort(key=lambda d:d[0],reverse=True)
    if len(ds)==1 or (len(ds)>1 and ds[0][0]-ds[1][0]>=.12): return ds[0]
    return None


class ObjectTracker:
    """Original YOLO acquisition plus MIL tracking on short detection gaps.
    Never switch identity or resume a lost trajectory while capturing.
    Coordinates remain 640x480, matching the original calibration.
    """
    def __init__(self,cv2):
        self.cv2=cv2; self.clear()
    def clear(self):
        self.target=None; self.tracker=None; self.tracker_rect=None; self.verified=None; self.initial_area=None; self.pending=None; self.pending_since=None; self.acquired=False
    def init_tracker(self,frame,d):
        factory=getattr(self.cv2,'TrackerMIL_create',None) or getattr(getattr(self.cv2,'legacy',None),'TrackerMIL_create',None)
        self.tracker=None; self.tracker_rect=None
        if factory:
            x1,y1,x2,y2=d[1]
            try:
                self.tracker=factory(); ok=self.tracker.init(frame,(x1,y1,x2-x1,y2-y1)); self.tracker_rect=d[1]
                if ok is False: self.tracker=None
            except Exception: self.tracker=None
    def step(self,frame,t,detections,active,hands=()):
        self.acquired=False
        if self.target and self.verified is not None and t-self.verified>.65 and not active: self.clear()
        if detections is not None:
            d=choose_object(detections,self.target,t,active,hands)
            if d is not None:
                if self.target is None:
                    if self.pending is None or self.pending[3]!=d[3] or dist(self.pending[2],d[2])>45:
                        self.pending=d; self.pending_since=t; return None
                    if t-self.pending_since<.30: return None
                    self.initial_area=(d[1][2]-d[1][0])*(d[1][3]-d[1][1]); self.acquired=True
                # Refresh MIL on verified boxes; avoid repeatedly constructing
                # the tracker when it already agrees with YOLO.
                prev=self.tracker_rect
                if self.tracker is None or prev is None or dist(((prev[0]+prev[2])/2,(prev[1]+prev[3])/2),d[2])>22:
                    self.init_tracker(frame,d)
                self.target=(t,d); self.verified=t; self.pending=None; return d
            if self.target is None: self.pending=None; return None
        if self.target is None or self.tracker is None or self.verified is None or t-self.verified>.50: return None
        try: ok,box=self.tracker.update(frame)
        except Exception: return None
        if not ok: return None
        x,y,w,h=map(int,box); rect=(x,y,x+w,y+h); center=(x+w/2,y+h/2)
        if w<25 or h<25 or x<0 or y<0 or x+w>640 or y+h>480 or not .35*self.initial_area<=w*h<=3*self.initial_area or dist(center,self.target[1][2])>100: return None
        self.tracker_rect=rect
        d=(self.target[1][0],rect,center,self.target[1][3]); self.target=(t,d)
        return d


class TrackLabelVote:
    """Confidence-weighted class consensus for one selected ByteTrack ID.

    Geometry and identity come from ByteTrack; YOLO's per-frame class is
    only a display label. Keep it generic until enough confident frames
    agree, then lock the consensus until the selected track is released.
    Weak boxes still update position, but do not vote for a class.
    """
    UNKNOWN='handheld object'
    WINDOW=12
    MIN_VOTES=6
    MIN_COUNT_SHARE=.70
    MIN_WEIGHT_SHARE=.72

    def __init__(self):
        self.votes=deque(maxlen=self.WINDOW)
        self.locked=None
        self.raw_label=None

    @property
    def label(self):
        return self.locked or self.UNKNOWN

    def observe(self,confidence,label):
        self.raw_label=label
        if self.locked is not None: return self.label
        self.votes.append((confidence,label))
        qualified=[(conf,name) for conf,name in self.votes if conf>=.35 and name in HANDHELD]
        if len(qualified)<self.MIN_VOTES: return self.label
        weights=defaultdict(float); counts=defaultdict(int)
        for conf,name in qualified:
            weights[name]+=conf; counts[name]+=1
        winner=max(weights,key=weights.get)
        if (counts[winner]/len(qualified)>=self.MIN_COUNT_SHARE
                and weights[winner]/sum(weights.values())>=self.MIN_WEIGHT_SHARE):
            self.locked=winner
        return self.label

    def row(self,d):
        # Replace only the class label. Confidence, box, center and ID
        # must remain exactly as detected, for gesture/calibration paths.
        return (*d[:3],self.label,d[4])


class ByteTrackObjectTracker:
    """Saif's YOLO+ByteTrack design with LifeLink's capture identity gates.

    A definite ID is selected after a continuous 0.30-s acquisition. Weak
    detections can continue that ID, never acquire another during a motion.
    No invented positions are emitted during an occlusion. The same ID may
    resume over a short gap; a long gap or implausible jump invalidates the
    current object trajectory instead of splicing two objects. A separate
    temporal vote stabilizes the displayed label without changing motion.
    """
    MAX_GAP=.65

    def __init__(self):
        self.seen={}; self.moved=set(); self.used_at=0.
        self.clear()

    def _watch(self,t,ds):
        """Remember one second of every object, to know which ones really move."""
        for d in ds: self.seen.setdefault(d[4],deque()).append((t,d[1]))
        for i,h in list(self.seen.items()):
            while h and h[0][0]<t-1.: h.popleft()
            if not h: del self.seen[i]

    def used(self,d,hands):
        """In a hand or really moving. An object lying on the desk is not used."""
        a,b=self.seen[d[4]][0][1],d[1]
        # Both corners must move: a hand in front of the object changes only one side of the box.
        moving=min(dist(a[:2],b[:2]),dist(a[2:],b[2:]))>=15
        if moving: self.moved.add(d[4])
        return moving or hand_distance(d,hands)<=55

    def clear(self):
        self.target=None; self.track_id=None; self.verified=None
        self.initial_area=None; self.pending=None; self.pending_since=None
        self.pending_last=None; self.acquired=False; self.invalid_capture=False
        self.label_vote=TrackLabelVote()
        self.label_just_locked=False

    def _observe_label(self,d):
        before=self.label_vote.locked
        self.label_vote.observe(d[0],d[3])
        self.label_just_locked=before is None and self.label_vote.locked is not None

    @staticmethod
    def valid_detection(d):
        if len(d)!=5 or d[4] is None or d[3] not in HANDHELD or not .1<=d[0]<=1.0:
            return False
        x1,y1,x2,y2=d[1]; w=x2-x1; h=y2-y1
        return (0<=x1<x2<=640 and 0<=y1<y2<=480 and
                w>=25 and h>=25 and w*h<=640*480*.25)

    def step(self,frame,t,detections,active,hands=()):
        self.acquired=False
        self.label_just_locked=False
        if not active and self.invalid_capture:
            self.clear()
        if self.target is not None and self.verified is not None and t-self.verified>self.MAX_GAP:
            if active:
                self.invalid_capture=True
                return None
            self.clear()
        if active and self.invalid_capture:
            return None
        ds=[d for d in (detections or []) if self.valid_detection(d)]
        self._watch(t,ds); used={d[4] for d in ds if self.used(d,hands)}
        if self.track_id in used: self.used_at=t
        elif self.track_id is not None and not active:
            # Another object is in the hand now, or this one never moved: let it go.
            other=any(d[4] in used and d[0]>=.35 for d in ds)
            if t-self.used_at>.5 and other or t-self.used_at>3. and self.track_id not in self.moved: self.clear()
        if self.track_id is not None:
            matches=[d for d in ds if d[4]==self.track_id]
            if len(matches)!=1:
                return None
            d=matches[0]; x1,y1,x2,y2=d[1]; area=(x2-x1)*(y2-y1)
            # Guard against a recycled/mismatched ID or a jumping box.
            jump=max(100.,min(170.,420.*max(0.,t-self.verified)))
            if not .35*self.initial_area<=area<=3*self.initial_area or dist(d[2],self.target[1][2])>jump:
                if active: self.invalid_capture=True
                else: self.clear()
                return None
            self._observe_label(d)
            stable=self.label_vote.row(d)
            self.target=(t,stable); self.verified=t
            return stable
        if active:
            return None
        # Keep the existing near-palm selection and confidence/size filters.
        # The one in the hand first, then one that was carried before (now held very still).
        d=choose_object([d for d in ds if d[4] in (used or self.moved)],None,t,False,hands)
        if d is None:
            if self.pending is not None and t-self.pending_last<=.20: return None  # one missed picture does not restart the wait
            self.pending=None; self.pending_since=None; self.pending_last=None
            self.label_vote=TrackLabelVote()
            return None
        if (self.pending is None or self.pending[4]!=d[4] or
                self.pending_last is None or t-self.pending_last>.35 or
                dist(self.pending[2],d[2])>45):
            self.pending=d; self.pending_since=t; self.pending_last=t
            self.label_vote=TrackLabelVote()
            self._observe_label(d)
            return None
        self.pending=d; self.pending_last=t
        self._observe_label(d)
        if t-self.pending_since<.30:
            return None
        x1,y1,x2,y2=d[1]
        stable=self.label_vote.row(d)
        self.track_id=d[4]; self.target=(t,stable); self.verified=self.used_at=t
        self.initial_area=(x2-x1)*(y2-y1); self.pending=None; self.acquired=True
        return stable


def object_tracker_config():
    """Select a tracking backend once, before any trajectory is collected.

    MIL is retained as an explicit fallback for older/lower-powered setups.
    Never switch algorithms during a captured gesture.
    """
    requested=os.environ.get('LIFELINK_OBJECT_TRACKER','bytetrack').strip().lower()
    if requested=='mil':
        return 'mil','cpu',416,'Legacy MIL requested'
    if requested!='bytetrack':
        raise ValueError('LIFELINK_OBJECT_TRACKER must be bytetrack or mil')
    if not TRACKER_CFG.is_file():
        return 'mil','cpu',416,'ByteTrack config missing: '+str(TRACKER_CFG)
    try:
        import lap
        import torch
    except (ImportError,OSError) as exc:
        return 'mil','cpu',416,'ByteTrack dependency unavailable: '+str(exc)
    device=0 if torch.cuda.is_available() else 'cpu'
    return 'bytetrack',device,640 if device==0 else 416,'YOLO + Saif ByteTrack'


def detection_rows(result,with_ids):
    """Normalize tracked boxes to the same mirrored 640x480 coordinates."""
    boxes=result.boxes
    if boxes is None: return []
    if with_ids:
        if boxes.id is None: return []
        ids=boxes.id.int().tolist()
    else:
        ids=[None]*len(boxes)
    ds=[]
    for b,tid in zip(boxes,ids):
        rect=tuple(map(int,b.xyxy[0].tolist()))
        label=result.names[int(b.cls[0].item())]
        if label not in HANDHELD: continue
        center=((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
        row=(float(b.conf[0].item()),rect,center,label)
        ds.append((*row,int(tid)) if with_ids else row)
    return ds


def thumb_above(p):
    """How much higher the thumb tip is than all the other fingers (part of the hand size).
    Thumbs up: the thumb tip is the highest point of the hand. Fist: it is not."""
    return (min(q[1] for q in p[5:]) - p[4][1]) / max(dist(p[0], p[9]), dist(p[5], p[17]), 1.)


def is_thumbs_up(hand):
    """The thumb tip is the highest point of the hand and at least three fingers are folded."""
    p = [(a.x*640, a.y*480) for a in hand.landmark]
    if max(dist(p[0], p[9]), dist(p[5], p[17])) < 22 or thumb_above(p) < .10:
        return False
    def folded(mcp, pip, tip):
        # Bent at the middle joint (same angle as the fist), and the tip is back near the palm.
        a, b = (p[mcp][0]-p[pip][0], p[mcp][1]-p[pip][1]), (p[tip][0]-p[pip][0], p[tip][1]-p[pip][1])
        size = dist(p[mcp], p[pip]) * dist(p[tip], p[pip])
        return size > 0 and (a[0]*b[0]+a[1]*b[1])/size > -.52 and dist(p[tip], p[0]) < dist(p[pip], p[0])
    return sum(folded(*f) for f in ((5,6,8), (9,10,12), (13,14,16), (17,18,20))) >= 3


# ==========================================
# CLOSED FIST - STATIC HAND POSE (MEDIAPIPE)
# ==========================================

def is_closed_fist(hand, require_index_curled=False):
    """Folded fingers plus tucked thumb; pose must stay held to send BACK.

    Finger flexion is measured at the PIP joint, so left/right hands and
    camera mirroring do not change the classification. This is a demo
    heuristic and must be checked on the actual user's camera.
    """
    lm = hand.landmark

    def distance(a, b):
        dx = lm[a].x - lm[b].x
        dy = lm[a].y - lm[b].y
        return (dx * dx + dy * dy) ** 0.5

    palm_width = distance(5, 17)
    if palm_width < 0.045:
        return False

    def finger_curled(mcp, pip, tip):
        ax, ay = lm[mcp].x - lm[pip].x, lm[mcp].y - lm[pip].y
        bx, by = lm[tip].x - lm[pip].x, lm[tip].y - lm[pip].y
        mag = ((ax * ax + ay * ay) * (bx * bx + by * by)) ** 0.5
        if mag < 1e-6:
            return False
        cosine = max(-1.0, min(1.0, (ax * bx + ay * by) / mag))
        # Open fingers are near 180 degrees (cosine close to -1).
        # Curled fingers make a substantially smaller PIP angle.
        return cosine > -0.52  # about 121 degrees

    curled = sum(finger_curled(*finger) for finger in (
        (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)
    ))
    thumb_tucked = min(distance(4, index) for index in (5, 9, 13)) < 0.95 * palm_width
    # A thumb on top is never a fist, so Confirm cannot turn into Back.
    p = [(a.x*640, a.y*480) for a in lm]
    return (curled >= 3 and (not require_index_curled or finger_curled(5,6,8)) and thumb_tucked
            and thumb_above(p) < 0)

def index_pose(hand):
    """Only the index finger is open: 'UP', 'RIGHT', 'LEFT' on the mirrored screen,
    'UNCLEAR' for a diagonal finger, or None for another hand shape."""
    import math
    if hand is None: return None
    lm=hand.landmark
    p=[(a.x*640,a.y*480) for a in lm]
    if not all(math.isfinite(v) for q in p for v in q): return None
    if not all(0<=x<=640 and 0<=y<=480 for x,y in p): return None
    width=dist(p[5],p[17]); length=dist(p[0],p[9])
    if width<22 or length<22: return None
    def cosine(a,b,c):
        u=(p[a][0]-p[b][0],p[a][1]-p[b][1]); v=(p[c][0]-p[b][0],p[c][1]-p[b][1])
        m=math.hypot(*u)*math.hypot(*v)
        return sum(x*y for x,y in zip(u,v))/m if m>1e-6 else 1.
    def curled(mcp,pip,tip):
        return cosine(mcp,pip,tip)>-.50 and dist(p[tip],p[mcp])<.95*length
    index_extended=cosine(5,6,8)<-.88 and cosine(6,7,8)<-.80 and dist(p[5],p[8])>.70*length
    if not index_extended or not all(curled(*f) for f in ((9,10,12),(13,14,16),(17,18,20))): return None
    dx,up=p[8][0]-p[5][0],p[5][1]-p[8][1]
    if up>=1.2*abs(dx):
        thumb_tucked=min(dist(p[4],p[i]) for i in (5,9,13))<.85*width and p[4][1]>p[8][1]+.35*length
        return 'UP' if up>.40*length and thumb_tucked else 'UNCLEAR'
    if abs(dx)>=1.7*abs(up): return 'RIGHT' if dx>0 else 'LEFT'
    return 'UNCLEAR'


def open_hand_side(hand):
    """Open hand with the fingers pointing sideways: 'RIGHT', 'LEFT' or None."""
    p=[(a.x*640,a.y*480) for a in hand.landmark]
    length=dist(p[0],p[9])
    if length<22: return None
    straight=sum(dist(p[m],p[tip])>.88*(dist(p[m],p[a])+dist(p[a],p[b])+dist(p[b],p[tip])) and dist(p[0],p[tip])>1.35*length
                 for m,a,b,tip in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)))
    if straight<3: return None
    sides=set()
    for a,b in ((0,9),(9,12)):  # the palm and the fingers must agree
        dx,dy=p[b][0]-p[a][0],p[b][1]-p[a][1]
        sides.add(('RIGHT' if dx>0 else 'LEFT') if abs(dx)>=1.5*abs(dy) else None)
    return sides.pop() if len(sides)==1 else None


def detect_static_hand_sign(hand,patient_shortcuts=False,pointing=False):
    if hand is None: return None
    pose=index_pose(hand)
    if pose=='UP': return 'EMERGENCY_SHORTCUT' if patient_shortcuts else None
    if pose: return {'RIGHT':'NEXT','LEFT':'PREVIOUS'}.get(pose) if pointing else None
    side=open_hand_side(hand) if pointing else None
    if side: return {'RIGHT':'NEXT','LEFT':'PREVIOUS'}[side]
    if is_thumbs_up(hand): return 'CONFIRM'
    if is_closed_fist(hand, require_index_curled=patient_shortcuts): return 'BACK'
    return None


class HandStillness:
    def __init__(self): self.history={}
    def update(self,t,palms):
        for side in list(self.history):
            if side not in palms: self.history.pop(side)
        for side,p in palms.items():
            h=self.history.setdefault(side,deque())
            if h and t-h[-1][0]>.20: h.clear()
            h.append((t,p))
            while len(h)>1 and h[1][0]<=t-.45: h.popleft()
    def stable(self,side,t):
        h=self.history.get(side,())
        return bool(len(h)>=4 and t-h[0][0]>=.35 and t-h[-1][0]<=.20 and max(dist(p,h[-1][1]) for _,p in h)<=26.)

class StaticSignLatch:
    """One emission per held pose. Release never blocks other input channels."""
    def __init__(self):
        self.candidate=None; self.started=None; self.latched=False
        self.latched_sign=None; self.release_since=None; self.seen=None
    def clear_candidate(self):
        self.candidate=None; self.started=None
    def suppress(self,sign):
        self.latched=True; self.latched_sign=sign; self.release_since=None
        self.clear_candidate()
    def update(self,t,sign,visible=True,allow=True,hold=.85,steady=True,gone=False):
        if self.latched:
            # A visibly different pose also releases the previous pose, as
            # in the original separate thumbs-up and fist latches.
            # A lowered hand (hand and arm not seen) also ends the pose.
            released=gone or visible and (sign is None or (self.latched_sign is not None and sign!=self.latched_sign))
            if released:
                if self.release_since is None: self.release_since=t
                elif t-self.release_since>=.60: self.release()
            else: self.release_since=None
            if self.latched: return None
        if not steady: sign=None
        if allow and self.candidate is not None and sign!=self.candidate and t-self.seen<=.30:
            return None  # a few unclear frames do not restart the hold
        if not visible or sign is None or not allow:
            self.clear_candidate(); return None
        self.seen=t
        if sign!=self.candidate:
            self.candidate=sign; self.started=t; return None
        if t-self.started>=(EMERGENCY_HOLD if sign=='EMERGENCY_SHORTCUT' else hold):
            self.suppress(sign); return sign
        return None
    def release(self):
        self.clear_candidate(); self.latched=False; self.latched_sign=None; self.release_since=None


class InputArbiter:
    """Independent hand poses, with priority for substantial dynamic motion.
    Never require an open hand before the first pose. No release gate for
    arm/object. A small finger-only capture may yield to a held static sign.
    """
    def __init__(self):
        self.latches={side:StaticSignLatch() for side in ('L','R')}; self.start_signs={}; self.sign_side=None; self.sign_at=0.
    def reset(self): self.__init__()

    @staticmethod
    def gross_motion(engine):
        # Use capture-wide excursions, not just the final stationary frame.
        # Palm/finger shape changes alone are not a whole-arm gesture.
        for n,tr in engine.tracks.items():
            if engine.personalized and n.endswith(('Finger','Palm')):
                threshold=max(tr.onset,.75*tr.min_gate)
            elif n.endswith('Finger'): continue
            elif n.endswith('Palm'):
                threshold=max(32.,.75*tr.min_gate)
            else:
                threshold=max(18.,.65*tr.min_gate)
            if max(tr.peak,tr.displacement())>=threshold: return True
        return False

    def update(self,t,engine,obs,eligible,stable_sides):
        signs=dict(eligible)
        dynamic_obs=dict(obs)
        if engine.state=='WAIT':
            # Curling fingers changes the tip location relative to the wrist.
            # Do not start a new finger trajectory from a recognized pose.
            for side,sign in signs.items():
                if sign is not None:
                    n=side+' Finger'
                    dynamic_obs.pop(n,None)
                    if n in engine.tracks: engine.tracks[n].reset()
                    for _,sample in engine.buffer: sample.pop(n,None)
        if self.sign_side:
            # While the sign is still shown, and just after, lowering the hand is not a move.
            if engine.state=='LOCKED' and self.latches[self.sign_side].latched:
                if self.sign_side in signs: engine.locked_at=t
            else: self.sign_side=None
        waiting=engine.state=='WAIT'
        event=engine.update(t,dynamic_obs)
        if waiting: self.start_signs={side:signs.get(side) or latch.candidate for side,latch in self.latches.items()}  # the hand shape before the movement
        if event is not None and event[0]!='REJECTED' and event[1]!='Object':
            # The hand was moved in order to show a sign: the sign is the command,
            # not the way to it. A hand that was already closed before is a movement.
            side=event[1][0]; sign=self.latches[side].candidate
            shown=event[0]=='CONFIRM' or sign in ('NEXT','PREVIOUS','EMERGENCY_SHORTCUT')
            if sign is not None and shown and self.start_signs.get(side)!=sign:
                event=None; engine.begin_cooldown(t,rejected=True)
        if event is not None and event[0]!='REJECTED':
            # A pose already held during a completed arm/object command is
            # incidental until visibly released or changed.
            for side,sign in signs.items():
                if sign is not None: self.latches[side].suppress(sign)
        # Raising the hand to show a sign is also a movement. Decide the movement
        # first, but do not make the user wait for its cooldown after a rejection.
        rejected=event is not None and event[0]=='REJECTED'
        allow=((event is None or rejected) and
               (engine.state!='LOCKED' or engine.rejected_lock or t-(self.sign_at if self.sign_side else engine.locked_at)>=COOLDOWN))
        moving=engine.state=='CAPTURING' and self.gross_motion(engine)
        ready=[]
        for side,latch in self.latches.items():
            visible=side in signs; sign=signs.get(side)
            hold=.70 if sign in ('NEXT','PREVIOUS') else 1.2 if moving else .85
            command=latch.update(t,sign,visible,allow=allow,hold=hold,steady=side in stable_sides or not visible,
                                 gone=not visible and side+' Wrist' not in obs and side+' Palm' not in obs)
            if command: ready.append((side,command))
        if len(ready)!=1: return event
        side,command=ready[0]
        engine.last_diagnostic={'trigger':side+' Palm','type':'static sign'}
        engine.begin_cooldown(t); self.sign_side=side; self.sign_at=t
        return (command,side+' Palm',None,'index sign' if command=='EMERGENCY_SHORTCUT' else 'static sign')


def screen_work_area():
    """Usable primary-monitor bounds (excluding the Windows taskbar)."""
    try:
        import ctypes
        from ctypes import wintypes
        rect=wintypes.RECT()
        user32=ctypes.windll.user32
        if user32.SystemParametersInfoW(0x0030,0,ctypes.byref(rect),0):
            return rect.left,rect.top,rect.right,rect.bottom
    except (AttributeError,OSError,ImportError):
        pass
    return (0,0,1366,728)


def preview_geometry(expanded=False,corner=0,area=None):
    left,top,right,bottom=area or screen_work_area()
    # Fit even on a small display. Reserve room for the native title bar.
    margin=16; title_space=48
    width=min(880 if expanded else 560,right-left-2*margin,
              int((bottom-top-title_space-2*margin)*960/832))
    width=max(160,width); height=round(width*832/960)
    x=right-width-margin if corner in (0,1) else left+margin
    y=bottom-height-title_space-margin if corner in (0,3) else top+margin
    return width,height,x,y


class FloatingPreview:
    def __init__(self,cv2):
        self.cv2=cv2; self.expanded=False; self.topmost=True; self.corner=0
        cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)

    def layout(self):
        w,h,x,y=preview_geometry(self.expanded,self.corner)
        self.cv2.resizeWindow(WINDOW,w,h)
        self.cv2.moveWindow(WINDOW,x,y)

    def pin(self):
        cv2=self.cv2
        # The Win32 HighGUI backend supports TOPMOST. Native fallback avoids
        # taking keyboard focus from LifeLink when the preview is pinned.
        try:
            import ctypes
            from ctypes import wintypes
            u=ctypes.windll.user32
            u.FindWindowW.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR]
            u.FindWindowW.restype=wintypes.HWND
            u.SetWindowPos.argtypes=[wintypes.HWND,wintypes.HWND,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,wintypes.UINT]
            u.SetWindowPos.restype=wintypes.BOOL
            hwnd=u.FindWindowW(None,WINDOW)
            if hwnd and u.SetWindowPos(hwnd,-1 if self.topmost else -2,0,0,0,0,0x0013):
                return
        except (AttributeError,OSError,ImportError):
            pass
        try:
            cv2.setWindowProperty(WINDOW,cv2.WND_PROP_TOPMOST,1 if self.topmost else 0)
        except (AttributeError,cv2.error):
            print('[PREVIEW] Always-on-top not supported by this window backend',flush=True)

    def handle_key(self,key):
        if key in (ord('f'),ord('F')):
            self.expanded=not self.expanded; self.layout(); self.pin()
        elif key in (ord('m'),ord('M')):
            self.corner=(self.corner+1)%4; self.layout(); self.pin()
        elif key in (ord('p'),ord('P')):
            self.topmost=not self.topmost; self.pin()


def render_preview(cv2,np,frame,profile,state,last,object_label,accepted,rearms,fps,tracking):
    # Compact 16:9 preview, not a fullscreen canvas. Keep the camera's full
    # field of view and draw a small status header/footer rather than a panel.
    W,H=960,832; canvas=np.full((H,W,3),(30,24,20),dtype=np.uint8)
    h,w=frame.shape[:2]; image_top,image_bottom=54,774
    scale=min(W/w,(image_bottom-image_top)/h); dw,dh=round(w*scale),round(h*scale)
    x,y=(W-dw)//2,image_top+(image_bottom-image_top-dh)//2
    canvas[y:y+dh,x:x+dw]=cv2.resize(frame,(dw,dh),interpolation=cv2.INTER_LINEAR)
    def shade(y1,y2):
        r=canvas[y1:y2]; tint=np.full_like(r,(32,27,23)); cv2.addWeighted(tint,.86,r,.14,0,r)
    def txt(v,x,y,scale=.94,color=(245,248,250),th=2):
        cv2.putText(canvas,str(v),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,th,cv2.LINE_AA)
    shade(0,54); shade(774,H)
    cv2.circle(canvas,(24,28),7,(110,230,160),-1,cv2.LINE_AA)
    txt('LifeLink',43,39,1.02,th=3)
    # Short status labels stay readable at a 480px window width.
    label={'HOLD STILL TO CONTINUE':'PAUSE','HOLD STILL TO ARM':'GET READY','RETURN TO NEUTRAL':'PAUSE','RECOVERY: HOLD STILL':'PAUSE','HOLD HAND SIGN':'HOLD SIGN','RELEASE HAND':'READY'}.get(state,state)
    txt(label,260,39,1.02,(126,231,173) if state=='READY' else (117,209,255),3)
    txt(f'{fps:.0f} FPS',795,39,.86,(195,205,214))
    cmd=last[0]; txt({'EMERGENCY_SHORTCUT':'SOS SHORTCUT','CALL_NURSE_SHORTCUT':'CALL NURSE'}.get(cmd,cmd),18,810,1.06,(126,231,173) if cmd!='REJECTED' else (117,209,255),3)
    channel=last[1]
    source='Source: '+('Object' if channel=='Object' else 'Arm' if channel.endswith(('Wrist','Elbow')) else 'Hand' if channel.endswith('Palm') else 'Finger' if channel.endswith('Finger') else channel)
    txt(source[:27],300,808,.85)
    txt('F: resize | M: corner | P: pin',590,809,.58,(210,218,225))
    return canvas


def anatomical_sides(result):
    """Holistic receives the selfie-mirrored frame: swap its body-side labels.
    Keep pixel positions unchanged so screen directions and trajectories are
    identical to the earlier runtime. Hand and Pose labels must be paired.
    """
    return (('R', result.left_hand_landmarks, (11,13,15)),
            ('L', result.right_hand_landmarks, (12,14,16)))


class InUse:
    """Tells the page which guide to show: 'hand' or 'object'.

    An object counts when a hand holds it or when only the object is visible, so
    a bottle standing on the table does not hide the hand signs. A change must
    last half a second, so the guide does not flicker.
    """
    def __init__(self): self.value='hand'; self.other=None; self.since=0.
    def update(self,t,hands,box):
        def holds(hand):
            x,y=hand.landmark[9].x*640,hand.landmark[9].y*480
            return box[0]-40<=x<=box[2]+40 and box[1]-40<=y<=box[3]+40  # box = left, top, right, bottom
        seen='object' if box and (not hands or any(holds(h) for h in hands)) else 'hand' if hands else self.value
        if seen==self.value: self.other=None
        elif self.other is None: self.other=seen; self.since=t
        elif t-self.since>=.5: self.value=seen; self.other=None
        return self.value


class HandSides:
    """Hands from MediaPipe's own hand detector, which keeps a fast hand much
    better than Holistic. A hand keeps its side while it is tracked; a new hand
    takes the side of the nearest body wrist, or the detector's own label.
    """
    def __init__(self): self.last={}
    def update(self,t,result,found):
        sides=anatomical_sides(result); hands={}; new=[]
        self.last={s:v for s,v in self.last.items() if t-v[0]<=.60}
        places=[]
        for hand,label in zip(found.multi_hand_landmarks or [],found.multi_handedness or []):
            q=(hand.landmark[9].x*640,hand.landmark[9].y*480)
            if any(dist(q,o)<40 for o in places): continue  # the same hand found twice
            places.append(q)
            near=min(((dist(q,v[1]),s) for s,v in self.last.items() if s not in hands),default=(999.,None))
            if near[0]<=150: hands[near[1]]=hand
            else: new.append((hand,label))
        for hand,label in new:
            side=label.classification[0].label[0]
            if result.pose_landmarks:
                w=hand.landmark[0]; body=result.pose_landmarks.landmark
                near=sorted((dist((w.x*640,w.y*480),(body[ids[2]].x*640,body[ids[2]].y*480)),s) for s,_,ids in sides)
                if near[0][0]<.6*near[1][0]: side=near[0][1]
            if side in hands: side='L' if side=='R' else 'R'
            hands[side]=hand
        for side,hand in hands.items(): self.last[side]=(t,(hand.landmark[9].x*640,hand.landmark[9].y*480))
        return tuple((side,hands.get(side) or (hand if not hands and not self.last else None),ids) for side,hand,ids in sides)


def live_bank(data):
    """Translate pre-personalization mirrored-side templates to anatomical
    labels at runtime, without altering the saved legacy profile or its paths.
    New patient templates already use anatomical labels.
    """
    bank=build(data)
    if data.get('control'):
        return bank
    def anatomical_name(name):
        return {'L ':'R ', 'R ':'L '}.get(name[:2],name[:2])+name[2:]
    # The demo profile uses the whole hand and the object. Small shakes of an
    # elbow or a finger only disturbed it (calibrated patients keep them).
    bank=[(cmd,anatomical_name(name),feature) for cmd,name,feature in bank if not name.endswith(('Elbow','Finger'))]
    # The hand must work like the object: a half-size move is enough, and the
    # hand without its own recordings uses the recordings of the other hand.
    bank+=[(cmd,name,{**feature,'amplitude':.5*feature['amplitude']}) for cmd,name,feature in bank if name.endswith(('Palm','Wrist'))]
    names={name for _,name,_ in bank}
    for side,other in (('L ','R '),('R ','L ')):
        if not any(name.startswith(side) for name in names):
            bank+=[(cmd,side+name[2:],feature) for cmd,name,feature in bank if name.startswith(other)]
    return bank


class EntryEmergencyGate:
    """Do not turn a finger held across the welcome-to-patient handoff into SOS.
    This affects only the index shortcut, never ordinary mobility channels.
    """
    def __init__(self):
        self.ready=False
        self.since=None
        self.last=None

    def update(self,now,neutral):
        if self.ready: return True
        if self.last is None or not 0<=now-self.last<=.35: self.since=None
        self.last=now
        if not neutral: self.since=None
        elif self.since is None: self.since=now
        elif now-self.since>=.65: self.ready=True
        return self.ready


class WelcomeInputGate:
    """Exclusive dispatch using the existing air-cursor tracker on Holistic landmarks.

    Claim on the first plausible pointing/scroll pose, before the pointer
    becomes actionable. Clear legacy trajectories during ownership changes.
    A neutral interval after release prevents a pointing movement from
    becoming an arm gesture or a closed hand from accidentally confirming.
    """
    def __init__(self):
        from air_cursor import AirGestureTracker
        self.tracker=AirGestureTracker()
        self.owner='classic'
        self.last_claim=None
        self.classic_until=0.

    def classic_sent(self,now):
        # A completed legacy command gets a short exclusive transition.
        self.classic_until=now+.65

    def update(self,observations,now):
        claimed=any(o['pose'] in ('point','scroll') for o in observations)
        pointer=self.tracker.update(observations,now)
        held=claimed or self.tracker.mode is not None or self.tracker.pending in ('point','scroll')
        if held:
            self.last_claim=now
        recent=self.last_claim is not None and now-self.last_claim<.50
        desired='air' if held or recent else 'classic'
        if now<self.classic_until:
            # Do not authorize browser input immediately after a command.
            pointer.update(visible=False,gesture='lost',holding=False,scroll_ready=False)
        if desired=='classic':
            pointer.update(visible=False,holding=False,gesture='none',scroll_ready=False)
        changed=desired!=self.owner
        self.owner=desired
        return desired,pointer,changed


def live(data,camera,sink=None,weights=None,algorithm="dollar1",calibration=None,universal=False):
    import cv2
    import numpy as np
    import mediapipe as mp
    if universal and (calibration or sink is None or getattr(sink,'role',None)!='vision' or str(getattr(sink,'room',''))!='0'):
        raise ValueError('Universal input is only available at the welcome station')
    welcome_gate=WelcomeInputGate() if universal else None
    control=data.get('control')
    signs=set(control['signs']) if control else {'thumb','fist','index','cross'}
    patient_entry=(not calibration and sink is not None and getattr(sink,'role',None)=='vision' and str(getattr(sink,'room','0'))!='0')
    entry_gate=EntryEmergencyGate() if patient_entry and 'index' in signs else None
    # Emotion and gaze (Malak, Basant): only on the patient page, from the same camera picture.
    face=FaceAnalyzer() if patient_entry else None; last_face=0.0
    if universal or entry_gate is not None:
        from air_cursor import observe_hand
    mapping=control['mapping'] if control else {}
    personalized=bool(control and control.get('gesture_policy')==DIRECTION_POLICY)
    engine=Continuous(live_bank(data),algorithm,personalized=personalized); use_object=(calibration['channel']=='Object') if calibration else 'Object' in engine.tracks
    recorder=None
    # If only one hand is used, the one visible hand is that hand (sitting
    # sideways, the camera can confuse left and right).
    used={calibration['channel'][0]} if calibration else {c[0] for c in control['channels'] if c!='Object'} if control else set()
    one_side=next(iter(used)) if len(used)==1 and used<={'L','R'} else None
    if not engine.tracks: raise ValueError('No valid templates')
    model=None
    if use_object:
        from ultralytics import YOLO
        model=YOLO(str(weights or ROOT/'yolo26n.pt'))
    tracker_mode,device,yolo_size,tracker_note=object_tracker_config() if use_object else ('disabled','cpu',416,'No configured Object channel')
    yolo_classes=[int(i) for i,n in (model.names.items() if isinstance(model.names,dict) else enumerate(model.names)) if n in HANDHELD] if use_object else []
    if use_object and tracker_mode=='bytetrack' and not yolo_classes:
        raise ValueError('YOLO model has no configured handheld classes')
    if use_object:
        print(f'[OBJECT_TRACKER] {tracker_mode.upper()} | {tracker_note} | device={device} | imgsz={yolo_size}',flush=True)
    cap=cv2.VideoCapture(camera,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap.release(); cap=cv2.VideoCapture(camera)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera unavailable')
    # Connected to LifeLink: the web page shows the camera, so no extra window.
    in_page=sink is not None and not calibration; last_frame=0.0
    floating=None if universal or in_page else FloatingPreview(cv2); first_preview=True
    api=mp.solutions.holistic; draw=mp.solutions.drawing_utils
    object_tracker=ByteTrackObjectTracker() if tracker_mode=='bytetrack' else ObjectTracker(cv2); idx=0; target=None; target_label=''; last_rearms=0; last=('WAITING','-',None,''); fps=0; arbiter=InputArbiter(); hand_still=HandStillness(); sign_events=0; complex_events=0
    complex_recognizer=ComplexGesture() if not calibration and 'cross' in signs and (sink is None or (getattr(sink,'role',None)=='vision' and str(getattr(sink,'room','0'))!='0')) else None
    session_start=time.perf_counter()
    transport = "LIFELINK DEMO" if sink else "LOCAL ONLY"
    last_telemetry=0.0
    last_sos_label=None
    print(f'[READY] {data["profile"]} | automatic continuous | {transport}',flush=True)
    print('[RECOGNIZER] '+("$1 + DTW agreement" if algorithm=="dollar1" else "DTW baseline")+" | profile="+data["profile"],flush=True)
    print('[CHANNELS] '+', '.join(engine.tracks),flush=True)
    if universal: print('[WELCOME] Universal input | one camera | exclusive Air Cursor / classic gestures',flush=True)
    print('[SIDES] Anatomical L/R; mirrored preview',flush=True)
    if control: print('[PATIENT_CONTROL] '+json.dumps(control),flush=True)
    if personalized: print('[DIRECTION_POLICY] Four calibrated directions on every configured channel',flush=True)
    if 'index' in signs and (sink is None or (getattr(sink,'role',None)=='vision' and str(getattr(sink,'room','0'))!='0')) and not calibration: print('[SHORTCUT] Index only = direct emergency',flush=True)
    if complex_recognizer is not None: print('[SHORTCUT] Cross both arms = direct nurse request',flush=True)
    print('[INFO] Hold briefly, move, pause. Automatic reset after 1.3s. F resize; M corner; P pin; Q exit; R reset.',flush=True)
    try:
        with api.Holistic(model_complexity=0,refine_face_landmarks=face is not None,min_detection_confidence=.5,min_tracking_confidence=.5) as holistic, \
             mp.solutions.hands.Hands(max_num_hands=2,model_complexity=0,min_detection_confidence=.5,min_tracking_confidence=.5) as hand_detector, \
             ThreadPoolExecutor(1) as pool:
            hand_seen={}; side_memory=HandSides(); in_use=InUse()
            while True:
                ok,frame=cap.read(); t=time.perf_counter()
                if not ok: print('[ERROR] Camera read failed'); break
                preview=cv2.flip(frame,1); ph,pw=preview.shape[:2]
                frame=cv2.resize(preview,(640,480)); rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                def display_point(p): return (int(p[0]*pw/640),int(p[1]*ph/480))
                found=pool.submit(hand_detector.process,rgb)  # at the same time, so the picture stays smooth
                result=holistic.process(rgb); obs={}; sides=side_memory.update(t,result,found.result()); capture_marker=None
                if one_side:
                    visible_hands=[hand for _,hand,_ in sides if hand]
                    if len(visible_hands)==1: sides=tuple((side,visible_hands[0] if side==one_side else None,ids) for side,_,ids in sides)
                if face is not None and t-last_face>=.06:
                    last_face=t
                    print('[FACE] '+json.dumps(face.update(t,*mesh_points(result.face_landmarks))),flush=True)
                def xy(p): return p.x*640,p.y*480
                def valid(p): return 0<=p[0]<=640 and 0<=p[1]<=480
                def visible(p): return p.visibility>=.5 and valid(xy(p))
                def add(name,p,origin=(0,0)): obs[name]=(p[0]-origin[0],p[1]-origin[1])
                for side,hand,ids in sides:
                    if hand:
                        hand_seen[side]=t
                        lm=hand.landmark; palm=tuple(sum(xy(lm[i])[k] for i in (0,5,9,13,17))/5 for k in (0,1))
                        if valid(palm):
                            add(f'{side} Palm',palm)
                            if calibration and calibration['channel']==f'{side} Palm': capture_marker=palm
                        tip,w=xy(lm[8]),xy(lm[0])
                        if valid(tip) and valid(w):
                            add(f'{side} Finger',tip,w)
                            if calibration and calibration['channel']==f'{side} Finger': capture_marker=tip
                        draw.draw_landmarks(preview,hand,api.HAND_CONNECTIONS)
                    if result.pose_landmarks:
                        s,e,w=[result.pose_landmarks.landmark[i] for i in ids]
                        # Demo profile: an arm without a visible hand is resting, not commanding.
                        if visible(s) and (control or calibration or t-hand_seen.get(side,-9.)<=.70):
                            for p,part in [(e,'Elbow'),(w,'Wrist')]:
                                if hand and part=='Wrist' and not control and not calibration:
                                    p=hand.landmark[0]  # the hand detector is steadier than the body estimate
                                    if valid(xy(p)): add(f'{side} {part}',xy(p),xy(s))
                                elif visible(p):
                                    add(f'{side} {part}',xy(p),xy(s))
                                    if calibration and calibration['channel']==f'{side} {part}': capture_marker=xy(p)
                        for a,b in [(s,e),(e,w)]:
                            if visible(a) and visible(b): cv2.line(preview,display_point(xy(a)),display_point(xy(b)),(255,180,0),max(2,pw//400))
                if use_object:
                    ds=None
                    if tracker_mode=='bytetrack':
                        # Saif's tracked detections, every frame, persistent ID.
                        # Weak detections continue an existing track only.
                        pred=model.track(frame,persist=True,tracker=str(TRACKER_CFG),classes=yolo_classes,
                                         imgsz=yolo_size,conf=.1,device=device,verbose=False)[0]
                        ds=detection_rows(pred,True)
                    elif idx%2==0:
                        pred=model.predict(frame,imgsz=416,conf=.35,device='cpu',verbose=False)[0]
                        ds=detection_rows(pred,False)
                    # During a calibration recording the normal Continuous engine
                    # is not advanced. Lock object identity once the first actual
                    # sample point has been recorded as well as in live gestures.
                    active=engine.state=='CAPTURING' or bool(calibration and calibration['channel']=='Object' and recorder and recorder.state=='MOVE')
                    palms=[p for n,p in obs.items() if n.endswith('Palm')]
                    if result.pose_landmarks:  # the body model still sees a hand that is hidden behind the object
                        palms+=[xy(p) for p in (result.pose_landmarks.landmark[i] for i in (19,20)) if visible(p)]
                    d=object_tracker.step(frame,t,ds,active,palms)
                    target=object_tracker.target
                    if getattr(object_tracker,'invalid_capture',False):
                        # Immediately invalidate the motion channel, rather than
                        # let its last box count as fresh until the gap expires.
                        target=None
                        if 'Object' in engine.tracks:
                            engine.tracks['Object'].last=None
                    if object_tracker.acquired and engine.state=='WAIT' and 'Object' in engine.tracks:
                        # Do not mix trajectories belonging to different objects.
                        engine.tracks['Object'].reset()
                        for _,o in engine.buffer: o.pop('Object',None)
                        print('[OBJECT_ACQUIRED] '+target[1][3]+(f' | track_id={target[1][4]}' if len(target[1])==5 else ''),flush=True)
                    if d is not None:
                        if (tracker_mode=='bytetrack' and object_tracker.label_vote.locked is not None
                                and (object_tracker.label_just_locked or object_tracker.acquired)):
                            print(f'[OBJECT_LABEL_LOCKED] {d[3]} | track_id={d[4]}',flush=True)
                        add('Object',d[2]); target_label=d[3]+(f' #{d[4]}' if len(d)==5 else '')
                        if calibration and calibration['channel']=='Object': capture_marker=d[2]
                idx+=1
                if target and t-target[0]<=.65:
                    _,(x1,y1,x2,y2),_,label=target[1][:4]
                    cv2.rectangle(preview,display_point((x1,y1)),display_point((x2,y2)),(0,165,255),max(2,pw//400))
                    if len(target[1])==5:
                        px,py=display_point((x1,y1))
                        cv2.putText(preview,f'{label} | ID {target[1][4]}',(px,max(22,py-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,165,255),2)
                else: target_label=''
                if calibration:
                    from calibration_tools import SampleRecorder
                    channel=calibration['channel']
                    if recorder is None:
                        recorder=SampleRecorder(calibration['direction'],channel,calibration['draft']); last_good=t
                    before=recorder.count
                    if channel=='Object' and getattr(object_tracker,'invalid_capture',False) and recorder.state=='MOVE':
                        recorder.restart('Object lost. Hold it still')
                    recorder.update(t,obs.get(channel))
                    if recorder.count!=before:
                        last_good=t
                        print('[CALIBRATION] '+json.dumps({'recorded':recorder.count}),flush=True)
                    # Large, simple instructions on the picture.
                    color=(80,255,120) if recorder.good or recorder.state=='MOVE' else (80,170,255) if recorder.good is None else (80,110,255)
                    cv2.rectangle(preview,(0,0),(pw,84),(20,25,30),-1)
                    size=.8
                    while size>.4 and cv2.getTextSize(recorder.message,cv2.FONT_HERSHEY_SIMPLEX,size,2)[0][0]>pw-24: size-=.05
                    cv2.putText(preview,recorder.message,(12,36),cv2.FONT_HERSHEY_SIMPLEX,size,color,2,cv2.LINE_AA)
                    cv2.putText(preview,f'{recorder.count} of {recorder.target} saved',(12,70),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
                    if capture_marker is not None:
                        center=display_point(capture_marker)
                        cv2.circle(preview,center,max(8,pw//80),color,3)
                        if recorder.state=='MOVE':
                            dx,dy={'NEXT':(1,0),'PREVIOUS':(-1,0),'CONFIRM':(0,-1),'BACK':(0,1)}[calibration['direction']]
                            cv2.arrowedLine(preview,center,(center[0]+dx*pw//6,center[1]+dy*pw//6),color,5,cv2.LINE_AA,tipLength=.3)
                    cv2.imshow(WINDOW,preview)
                    if first_preview: floating.layout(); floating.pin(); first_preview=False
                    key=cv2.waitKey(1)&255
                    if recorder.done or t-last_good>60 or key in (ord('q'),27):
                        if recorder.done: cv2.waitKey(700)
                        # Moves that were already saved are never lost.
                        outcome={'state':'COMPLETE','samples':recorder.samples} if recorder.samples else {'state':'REJECTED','error':'No clear move was seen. Sit so that your hand has free space on both sides, then try again.'}
                        print('[CALIBRATION] '+json.dumps(outcome),flush=True)
                        break
                    continue
                hands=[(side,hand) for side,hand,_ in sides if hand is not None]
                using=in_use.update(t,[hand for _,hand in hands],target[1][1] if target and t-target[0]<=.65 else None)
                if entry_gate is not None and not entry_gate.ready:
                    seen=[observe_hand(hand,label=side) for side,hand in hands]
                    neutral=not hands or all(o is not None and o['pose']=='neutral' for o in seen)
                    if entry_gate.update(t,neutral):
                        print('[PATIENT_ENTRY] Emergency shortcut armed after neutral',flush=True)
                # Do not treat a hand gripping the tracked object as a fist command.
                eligible=[]; gripping=False; grip_sides=set()
                for side,hand in hands:
                    palm=obs.get(side+' Palm')
                    if target and t-target[0]<=.65 and palm is not None:
                        _,rect,_,_=target[1][:4]
                        near=lambda p: rect[0]-20<=p[0]<=rect[2]+20 and rect[1]-20<=p[1]<=rect[3]+20
                        if near(palm) and sum(near(xy(hand.landmark[i])) for i in (4,8,12,16,20))>=2:
                            gripping=True; grip_sides.add(side)
                            if engine.state!='CAPTURING' and len(target[1])==5 and target[1][4] in object_tracker.moved:
                                # The object gives the move, not the hand that holds it.
                                for part in ('Palm','Finger','Wrist','Elbow'): obs.pop(f'{side} {part}',None)
                            continue
                    sign=detect_static_hand_sign(hand,patient_shortcuts=(not calibration and 'index' in signs and (sink is None or (getattr(sink,'role',None)=='vision' and str(getattr(sink,'room','0'))!='0'))),
                                                pointing='index' in signs and not universal)
                    if sign=='CONFIRM' and 'thumb' not in signs or sign=='BACK' and 'fist' not in signs: sign=None
                    if sign=='EMERGENCY_SHORTCUT' and entry_gate is not None and not entry_gate.ready:
                        sign=None
                    if personalized and sign in ('EMERGENCY_SHORTCUT','NEXT','PREVIOUS') and side+' Finger' in control['channels']:
                        # The calibrated finger must not send an emergency
                        # command just because it is extended during movement.
                        sign=None
                    if control and not any(c.startswith(side+' ') and c.endswith(('Palm','Finger','Wrist','Elbow')) for c in control['channels']): sign=None
                    eligible.append((side,sign))
                pointer=None; owner='classic'
                if welcome_gate is not None:
                    observations=[]
                    for side,hand in hands:
                        if side in grip_sides: continue
                        o=observe_hand(hand,label=side)
                        if o is not None: observations.append(o)
                    owner,pointer,changed=welcome_gate.update(observations,t)
                    if changed:
                        # Never reuse a partial hand/arm/object trajectory
                        # collected while another input method owned dispatch.
                        engine.reset(); arbiter.reset(); hand_still=HandStillness()
                        print('[WELCOME_INPUT] '+owner.upper(),flush=True)
                hand_still.update(t,{side:obs[side+' Palm'] for side,_ in eligible if side+' Palm' in obs} if owner=='classic' else {})
                stable_sides={side for side,_ in eligible if hand_still.stable(side,t)}
                blocked, shortcut = complex_recognizer.update(t,pose_features(result.pose_landmarks,result.left_hand_landmarks,result.right_hand_landmarks),allow_start=True) if complex_recognizer is not None else (False,False)
                if owner=='air':
                    event=None
                elif blocked:
                    engine.begin_cooldown(t)
                    for side,sign in eligible:
                        if sign is not None: arbiter.latches[side].suppress(sign)
                        else: arbiter.latches[side].clear_candidate()
                    event=None
                    if shortcut:
                        complex_events+=1
                        engine.last_diagnostic={'type':'complex sequence','phases':['uncrossed arms','bilateral inward motion','crossed wrists and changed forearm configuration']}
                        event=('CALL_NURSE_SHORTCUT','Upper Body',None,'complex gesture')
                else:
                    event=arbiter.update(t,engine,obs,eligible,stable_sides)
                if complex_recognizer is not None and complex_recognizer.label!=last_sos_label:
                    last_sos_label=complex_recognizer.label
                    if last_sos_label: print('[CROSS] '+last_sos_label+' | '+complex_recognizer.detail,flush=True)
                if event and event[3] in ('static sign','index sign'): sign_events+=1
                if engine.auto_rearms!=last_rearms:
                    last_rearms=engine.auto_rearms
                    message='Cooldown finished after rejection' if engine.rearm_records[-1]['type']=='automatic_recovery' else 'Ready for next command'
                    print(f'[AUTO_READY] {message} | count={last_rearms}',flush=True)
                if event:
                    if control and event[3]=='match' and event[0] in mapping:
                        event=(mapping[event[0]],*event[1:])
                    last=event
                    engine.records.append(dict(time_s=t-session_start,command=event[0],source=event[1],distance=event[2],reason=event[3],diagnostic=engine.last_diagnostic))
                    print(f'[EVENT] {event[0]} | {event[1]} | distance={event[2]} | {event[3]} | {transport}',flush=True)
                    if event[0]=='REJECTED':
                        diagnostic=engine.last_diagnostic
                        print('[REJECT_DIAGNOSTIC] '+json.dumps(dict(
                            reason=event[3],trigger=diagnostic.get('trigger'),
                            channels=diagnostic.get('channels',{}),
                            object_id=(target[1][4] if target and len(target[1])==5 and t-target[0]<=.65 else None),
                            object_label=(target[1][3] if target and t-target[0]<=.65 else None))),flush=True)
                    if sink is not None:
                        sent=sink(event)
                        if welcome_gate is not None and sent:
                            welcome_gate.classic_sent(t)
                if t-last_telemetry>=(.05 if universal else .25):
                    last_telemetry=t
                    if complex_recognizer is not None and complex_recognizer.state=='CROSSING':
                        print('[X_DEBUG] '+complex_recognizer.detail,flush=True)
                    holding=next((l.candidate for l in arbiter.latches.values() if l.candidate),None)
                    print('[STATUS] '+json.dumps(dict(engine_state=("AIR CURSOR" if owner=="air" else "HOLD "+holding if holding else engine.status), input_owner=owner, pointer=pointer, using=using, hands_seen=len(hands), tracking=[n for n,tr in engine.tracks.items() if tr.last is not None and t-tr.last<=tr.gap], command=last[0], channel=last[1], distance=last[2], reason=last[3], accepted=engine.events+sign_events+complex_events, auto_rearms=engine.auto_rearms, manual_resets=engine.manual_resets, fps=round(fps,1),object_tracker=tracker_mode,object_track_id=(target[1][4] if target and len(target[1])==5 and t-target[0]<=.65 else None),object_label=(target[1][3] if target and t-target[0]<=.65 else None),object_raw_label=(object_tracker.label_vote.raw_label if tracker_mode=='bytetrack' and target and t-target[0]<=.65 else None),object_label_locked=(bool(object_tracker.label_vote.locked) if tracker_mode=='bytetrack' and target and t-target[0]<=.65 else None))),flush=True)
                elapsed=time.perf_counter()-t; fps=.9*fps+.1/max(elapsed,1e-6)
                if universal:
                    # Keep the web page focused. Holistic and ByteTrack
                    # already use this same frame; no extra camera or window.
                    continue
                if in_page:
                    # Send a small picture to the backend about 10 times a second. It is never saved.
                    if t-last_frame>=.1:
                        last_frame=t; small=cv2.resize(preview,(320,round(320*ph/pw)))
                        done,jpeg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,70])
                        if done: print('[FRAME] '+base64.b64encode(jpeg).decode('ascii'),flush=True)
                    continue
                display_state=(complex_recognizer.label if complex_recognizer is not None and (complex_recognizer.state=="CROSSING" or (complex_recognizer.state=="HELD" and t-complex_recognizer.done<1.3)) else "") or engine.status
                view=render_preview(cv2,np,preview,data['profile'],display_state,last,target_label,engine.events+sign_events+complex_events,engine.auto_rearms,fps,obs)
                cv2.imshow(WINDOW,view)
                if first_preview:
                    floating.layout(); floating.pin(); first_preview=False
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                floating.handle_key(key)
                if key==ord('r'):
                    engine.rearm_records.append({'type':'manual','state':engine.state})
                    engine.manual_resets+=1; engine.reset(); arbiter.reset();
                    if complex_recognizer is not None: complex_recognizer=ComplexGesture()
                    object_tracker.clear(); target=None; target_label=''; last=('RESET','-',None,''); print('[RESET] Neutral reacquisition',flush=True)
    finally:
        cap.release(); cv2.destroyAllWindows(); print(f'[STOPPED] accepted events={engine.events+sign_events+complex_events}; auto_rearms={engine.auto_rearms}; manual_resets={engine.manual_resets}; camera released',flush=True)
        # Live integration does not persist raw gesture trajectories.


def self_test():
    from multimodal_recognition_v3 import prepare
    bank=[]
    for cmd,(dx,dy) in {'NEXT':(100,0),'PREVIOUS':(-100,0),'CONFIRM':(0,-100),'BACK':(0,100)}.items():
        points=[(i*.05,dx*max(0,min(1,(i-12)/20)),dy*max(0,min(1,(i-12)/20))) for i in range(50)]
        f=prepare(points,points[-1][0],'L Palm'); assert f
        bank.append((cmd,'L Palm',f))
    arm_bank=bank+[(cmd,'L Wrist',f) for cmd,_,f in bank]
    engine=Continuous(arm_bank)
    # Basic smoke coverage for the relaxed automatic workflow.
    events=[]
    for i in range(450):
        j=i%150; f=max(0,min(1,(j-20)/20))-max(0,min(1,(j-80)/20))
        dx,dy=[(100,0),(-100,0),(0,-100)][i//150]
        ev=engine.update(i*.05,{'L Palm':(dx*f,dy*f),'L Wrist':(dx*f,dy*f)})
        if ev: events.append(ev[0])
    assert events==['NEXT','PREVIOUS','CONFIRM'], events
    assert engine.auto_rearms>=2, engine.auto_rearms
    print('[PASS] dynamic commands')
    # Holding at endpoint indefinitely produces no duplicate, but it can
    # become the new resting origin after the old-style cooldown.
    engine=Continuous(bank); events=[]
    for i in range(230):
        f=max(0,min(1,(i-20)/20))
        ev=engine.update(i*.05,{'L Palm':(100*f,0)})
        if ev: events.append(ev[0])
    assert events==['NEXT'] and engine.auto_rearms==1 and engine.status=='READY',(events,engine.auto_rearms,engine.status)
    # From the new position a deliberate reverse movement is now allowed.
    for i in range(230,350):
        f=max(0,min(1,(i-250)/20))
        ev=engine.update(i*.05,{'L Palm':(100-100*f,0)})
        if ev: events.append(ev[0])
    assert events==['NEXT','PREVIOUS'],events
    # Rejected or accepted cooldown always ends even if tracking disappears.
    for rejected in (False,True):
        engine=Continuous(bank); engine.begin_cooldown(0,rejected)
        for i in range(26): assert engine.update(i*.05,{}) is None
        assert engine.state=='LOCKED'
        assert engine.update(1.31,{}) is None and engine.state=='WAIT'
        assert engine.auto_rearms==1 and engine.status=='HOLD STILL TO ARM'
    # Returning during cooldown cannot generate a reverse event.
    engine=Continuous(bank); engine.begin_cooldown(0)
    for i in range(50):
        ev=engine.update(i*.05,{'L Palm':(max(0,100-i*10),0)})
        assert ev is None
    assert engine.auto_rearms==1 and engine.status=='READY'
    bottle=(.9,(100,100,135,160),(117.5,130),'bottle'); cup=(.9,(200,200,240,240),(220,220),'cup'); person=(.99,(0,0,300,300),(150,150),'person')
    assert choose_object([person,cup],None,0,False)==cup
    assert choose_object([person],None,0,False) is None
    assert choose_object([cup],(0,bottle),.1,True) is None
    assert choose_object([cup,bottle],None,0,False) is None
    assert choose_object([cup,bottle],None,0,False,[(220,220)])==cup
    assert choose_object([cup],None,0,True) is None
    latch=StaticSignLatch(); events=[]
    for i in range(100):
        e=latch.update(i*.05,'CONFIRM',True)
        if e: events.append(e)
    assert events==['CONFIRM']
    for i in range(100,120): assert latch.update(i*.05,None,False) is None
    assert latch.latched
    for i in range(120,140): latch.update(i*.05,None,True)
    assert not latch.latched
    print('[PASS] timed recovery, new origin, missing tracking, cooldown suppression, handheld filter, class continuity, static latch')
    from multimodal_recognition_v3 import prepare
    b=bank+[(c,n,f) for c,_,f in bank for n in ('L Wrist','L Elbow','Object')]
    q={c:f for c,_,f in bank}
    assert guarded_predict({'L Palm':q['CONFIRM']},b,{'L Palm':'CONFIRM'})[0]=='REJECTED'
    assert guarded_predict({'L Palm':q['NEXT'],'L Wrist':q['NEXT']},b,{'L Palm':'NEXT','L Wrist':'NEXT'})[0]=='NEXT'
    assert guarded_predict({'L Wrist':q['CONFIRM']},b,{'L Wrist':'CONFIRM','L Elbow':'NEXT'})[0]=='CONFIRM'
    assert guarded_predict({'L Palm':q['NEXT'],'L Wrist':q['NEXT']},b,{'L Palm':'NEXT','L Wrist':'NEXT','L Elbow':'CONFIRM'})[0]=='NEXT'
    assert guarded_predict({'L Palm':q['CONFIRM'],'L Wrist':q['CONFIRM']},b,{'L Palm':'CONFIRM','L Wrist':'CONFIRM'})[0]=='CONFIRM'
    assert guarded_predict({'Object':q['BACK']},b,{'Object':'BACK'})[0]=='BACK'
    assert guarded_predict({'L Wrist':q['NEXT'],'L Elbow':q['CONFIRM']},b,{'L Wrist':'NEXT','L Elbow':'CONFIRM'})[0]=='NEXT'
    assert guarded_predict({'L Elbow':q['CONFIRM']},b,{'L Elbow':'CONFIRM'})[0]=='CONFIRM'
    assert guarded_predict({'L Wrist':q['NEXT'],'L Elbow':q['PREVIOUS']},b,{'L Wrist':'NEXT','L Elbow':'PREVIOUS'})[0]=='REJECTED'
    assert guarded_predict({'L Wrist':q['CONFIRM'],'L Palm':q['NEXT']},b,{'L Wrist':'CONFIRM','L Palm':'NEXT'})[0]=='REJECTED'
    assert guarded_predict({'L Wrist':q['BACK']},b,{'L Wrist':'BACK'})[0]=='BACK'
    assert motion_axis(100,-25)=='NEXT' and motion_axis(100,-90)=='AMBIGUOUS'
    still=HandStillness()
    for i in range(25): still.update(i*.05,{'L':(i*4.,0.)})
    assert not still.stable('L',1.2)
    for i in range(25,45): still.update(i*.05,{'L':(96.,0.)})
    assert still.stable('L',2.2)
    print('[PASS] lateral/vertical conflict, palm-only vertical rejection, arm confirmation, object back, stationary hand sign gate')




    # Full live arbitration path: no hand landmarks required at any point.
    for held in (False,True):
        e=Continuous(b); arb=InputArbiter(); out=[]
        if held:
            arb.latches['L'].latched=True
        for i in range(480):
            j=i%120; f=max(0,min(1,(j-20)/20))
            offsets=[(0,0),(100,0),(0,0),(0,-100)]
            moves=[(100,0),(-100,0),(0,-100),(0,100)]
            x,y=offsets[i//120]; dx,dy=moves[i//120]
            ev=arb.update(i*.05,e,{'L Wrist':(x+dx*f,y+dy*f)}, [('L','BACK')] if held else [],set())
            if ev: out.append(ev[0])
        assert out==['NEXT','PREVIOUS','CONFIRM','BACK'],(held,out)
    e=Continuous(b); arb=InputArbiter(); out=[]
    for i in range(140):
        sign=None if i<12 else 'CONFIRM'
        ev=arb.update(i*.05,e,{'L Palm':(0,0)},[('L',sign)],{'L'})
        if ev: out.append(ev[0])
    assert out==['CONFIRM'],out
    print('[PASS] live arbitration: wrist-only, latched hand + arm, static sign one-shot')

    # Realistic startup with the sign already visible, no neutral precondition.
    for sign in ('CONFIRM','BACK'):
        e=Continuous(b); arb=InputArbiter(); out=[]
        for i in range(120):
            ev=arb.update(i*.05,e,{'L Palm':(0,0),'L Wrist':(0,0)},[('L',sign)],{'L'})
            if ev: out.append(ev[0])
        assert out==[sign],(sign,out)
    # Direct change from thumbs-up to fist, then open and repeat.
    e=Continuous(b); arb=InputArbiter(); out=[]
    for i in range(240):
        sign='CONFIRM' if i<80 or i>=180 else 'BACK' if i<150 else None
        ev=arb.update(i*.05,e,{'L Palm':(0,0),'L Wrist':(0,0)},[('L',sign)],{'L'})
        if ev: out.append(ev[0])
    assert out==['CONFIRM','BACK','CONFIRM'],out
    # A finger movement during pose formation cannot consume the sign.
    finger_bank=b+[(c,'L Finger',f) for c,_,f in bank]
    e=Continuous(finger_bank); arb=InputArbiter(); out=[]
    for i in range(150):
        sign='BACK' if i>=26 else None
        obs={'L Palm':(0,0),'L Wrist':(0,0),'L Finger':(min(60,max(0,(i-20)*10)),0)}
        ev=arb.update(i*.05,e,obs,[('L',sign)],{'L'})
        if ev and ev[0]!='REJECTED': out.append(ev[0])
    assert out==['BACK'],out
    # A held fist during arm travel must not add a second command.
    e=Continuous(b); arb=InputArbiter(); out=[]
    for i in range(150):
        f=max(0,min(1,(i-20)/20)); obs={'L Wrist':(100*f,0),'L Palm':(100*f,0)}
        ev=arb.update(i*.05,e,obs,[('L','BACK' if i>=24 else None)],{'L'} if i>=50 else set())
        if ev: out.append(ev[0])
    assert out==['NEXT'],out
    # A sign held through missing hand landmarks cannot repeat.
    e=Continuous(b); arb=InputArbiter(); out=[]
    for i in range(140):
        visible=not 40<=i<80
        ev=arb.update(i*.05,e,{'L Wrist':(0,0)},[('L','CONFIRM')] if visible else [],{'L'} if visible else set())
        if ev: out.append(ev[0])
    assert out==['CONFIRM'],out
    print('[PASS] direct hand poses, repeated pose latch, shape transition, arm priority, missing hand')
    object_label_self_test()


def object_label_self_test():
    def box(label,tid=3,conf=.85,x=100):
        return (conf,(x,120,x+70,240),(x+35,180),label,tid)
    tracker=ByteTrackObjectTracker()
    # Alternating classes on the exact same ID must never flicker or
    # prevent motion. An unresolved vote is honestly labeled generic.
    for i in range(16):
        raw=box('cell phone' if i%2==0 else 'remote',x=100+i)
        result=tracker.step(None,i*.08,[raw],False,[(135+i,180)])
        if result is not None:
            assert result[3]==TrackLabelVote.UNKNOWN and result[:3]==raw[:3] and result[4]==3
    assert tracker.track_id==3 and tracker.label_vote.locked is None
    # Once dominant repeated evidence exists, lock the label to this ID.
    for i in range(16,32):
        raw=box('cell phone',x=100+i)
        result=tracker.step(None,i*.08,[raw],True,[(135+i,180)])
        assert result is not None and result[:3]==raw[:3] and result[4]==3
    assert result[3]=='cell phone' and tracker.label_vote.locked=='cell phone'
    for i in range(32,42):
        raw=box('remote',x=100+i)
        result=tracker.step(None,i*.08,[raw],True)
        assert result[3]=='cell phone' and result[:3]==raw[:3] and result[4]==raw[4]
    assert tracker.label_vote.raw_label=='remote'
    # Weak frames keep the identity and trajectory but cannot vote.
    result=tracker.step(None,3.36,[box('remote',conf=.14,x=142)],True)
    assert result is not None and result[3]=='cell phone'
    # A different ID cannot be spliced into a gesture.
    assert tracker.step(None,3.44,[box('bottle',tid=9)],True) is None
    assert tracker.track_id==3
    assert tracker.step(None,4.10,[box('bottle',tid=9)],True) is None
    assert tracker.invalid_capture
    for i in range(16):
        result=tracker.step(None,4.2+i*.08,[box('bottle',tid=9)],False,[(135,180)])
    assert result is not None and result[3]=='bottle' and result[4]==9
    # A new track cannot inherit the previous track's votes.
    tracker.clear()
    for i in range(16):
        result=tracker.step(None,i*.08,[box('book',tid=11)],False,[(135,180)])
    assert result is not None and result[3]=='book'
    vote=TrackLabelVote()
    for i in range(20):
        vote.observe(.12,'remote')
    assert vote.locked is None
    print('[PASS] stable label consensus, ambiguous classes, original centers/IDs, weak detections, capture identity, new object reset')


class CommandLink:
    """Authenticated local demo transport; never retry an uncertain command."""
    def __init__(self, role, room, key, port=5050):
        import socket
        self.room=str(room); self.role=role
        for attempt in range(8):  # this PC sometimes blocks a local connection (WinError 10013)
            try: self.sock=socket.create_connection(('127.0.0.1',port),timeout=2); break
            except PermissionError:
                if attempt==7: raise
                time.sleep(.5)
        self.reader=self.sock.makefile('r',encoding='utf-8'); self.closed=False
        try:
            self.write(dict(type='hello',role=role,room=self.room,key=key,user_id='',lang='en'))
            reply=self.read()
            if reply.get('type')!='welcome' or reply.get('role')!=role or str(reply.get('room'))!=self.room:
                raise RuntimeError('Vision handshake rejected')
            print(f'[TCP_CONNECTED] {role} | room={self.room}',flush=True)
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
        special=(self.role=='vision' and self.room!='0' and distance is None and ((command=='EMERGENCY_SHORTCUT' and channel in ('L Palm','R Palm') and reason=='index sign') or (command=='CALL_NURSE_SHORTCUT' and channel=='Upper Body' and reason=='complex gesture')))
        if not special and (command not in ('NEXT','PREVIOUS','CONFIRM','BACK') or reason not in ('match','static sign')):
            print('[NOT_SENT] '+command,flush=True); return False
        if self.closed: raise RuntimeError('Transport closed')
        try:
            self.write(dict(type='input_event',room=self.room,command=command,source='auto',channel=channel,distance=0.0 if reason=='static sign' else distance,score=None))
            reply=self.read()
            if reply.get('type')!='input_event_accepted' or reply.get('command')!=command or str(reply.get('room'))!=self.room:
                raise RuntimeError('Unexpected acknowledgement')
            print(f'[TCP_ACK] {command} | channel={channel}',flush=True); return True
        except Exception as exc:
            self.close(); raise RuntimeError('TCP delivery uncertain; stopped without retry') from exc

if __name__=='__main__':
    import os
    parser=argparse.ArgumentParser(description='LifeLink automatic gesture demo')
    parser.add_argument('--profile',default=str(ROOT/'profiles'/'demo_multimodal.json'))
    parser.add_argument('--weights')
    parser.add_argument('--algorithm', choices=['dollar1','dtw'], default='dollar1')
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--room',default='204')
    parser.add_argument('--role',choices=['vision','nurse_vision'],default='vision')
    parser.add_argument('--connect',action='store_true')
    parser.add_argument('--universal',action='store_true',help='Welcome station: air cursor and classic gestures')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--calibration-direction',choices=['NEXT','PREVIOUS','CONFIRM','BACK'])
    parser.add_argument('--calibration-channel')
    parser.add_argument('--calibration-draft-stdin',action='store_true')
    args=parser.parse_args()
    if args.universal and (not args.connect or args.role!='vision' or str(args.room)!='0' or args.calibration_direction):
        parser.error('Universal input requires a connected welcome station (room 0)')
    if args.self_test: self_test()
    else:
        draft=None
        if args.calibration_direction:
            if not args.calibration_draft_stdin:
                parser.error('Calibration requires the saved sample bank from the patient manager')
            import sys
            draft=json.load(sys.stdin)
        raw=json.loads(Path(args.profile).read_text(encoding='utf-8'))
        if raw.get('control'):
            from calibration_tools import load_personalized
            data=load_personalized(args.profile)
        else: data=load_profile(args.profile)
        if args.calibration_direction:
            live(data,args.camera,weights=args.weights,algorithm=args.algorithm,calibration={'direction':args.calibration_direction,'channel':args.calibration_channel,'draft':draft})
        elif not args.connect: live(data,args.camera,weights=args.weights,algorithm=args.algorithm)
        else:
            env='LIFELINK_NURSE_VISION_KEY' if args.role=='nurse_vision' else 'LIFELINK_VISION_KEY'
            default='nurse-vision-demo' if args.role=='nurse_vision' else 'vision-demo'
            room='station' if args.role=='nurse_vision' else args.room
            link=CommandLink(args.role,room,os.environ.get(env,default),int(os.environ.get('LIFELINK_TCP_PORT','5050')))
            try: live(data,args.camera,link,weights=args.weights,algorithm=args.algorithm,universal=args.universal)
            finally: link.close()
