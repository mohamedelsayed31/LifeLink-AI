"""Bilateral dynamic cross-arms gesture for the optional nurse shortcut.
No command from a static X, a single arm, or missing tracking. Coordinates
are normalized by shoulder span and independent of camera mirroring.
"""
import math
from collections import deque
from statistics import median


def pose_features(pose, left_hand=None, right_hand=None):
    if pose is None: return None
    lm=pose.landmark
    def point(i,confidence):
        p=lm[i]
        if not all(math.isfinite(v) for v in (p.x,p.y,p.visibility)) or p.visibility<confidence or not (0<=p.x<=1 and 0<=p.y<=1): return None
        return p.x*640,p.y*480
    pts=[point(i,c) for i,c in zip((11,12,13,14,15,16),(.35,.35,.20,.20,.25,.25))]
    # Hand landmarks offer a second wrist observation during brief pose occlusion.
    for j, hand in ((4,left_hand),(5,right_hand)):
        if pts[j] is None and hand is not None:
            w=hand.landmark[0]
            if math.isfinite(w.x) and math.isfinite(w.y) and 0<=w.x<=1 and 0<=w.y<=1:
                pts[j]=(w.x*640,w.y*480)
    if any(p is None for p in pts): return None
    ls,rs,le,re,lw,rw=pts
    width=math.dist(ls,rs)
    if width<30 or abs(rs[0]-ls[0])<.65*width: return None
    cx=(ls[0]+rs[0])/2; cy=(ls[1]+rs[1])/2
    orientation=1 if rs[0]>ls[0] else -1
    def norm(p): return ((p[0]-cx)*orientation/width,(p[1]-cy)/width)
    return (*norm(lw),*norm(rw),*norm(le),*norm(re))


class ComplexGesture:
    MAX_GAP=.85
    MAX_TIME=6.0
    def __init__(self):
        self.state='REST'; self.history=deque(); self.base=None; self.last=None
        self.started=None; self.hold=None; self.done=None; self.label=''
        self.release_since=None; self.base_time=None; self.hold_frames=0; self.hits=deque(); self.detail=''
    @staticmethod
    def uncrossed(p):
        return p[2]-p[0]>=.45 and p[0]<.08 and p[2]>-.08
    @staticmethod
    def crossed(p):
        # The wrists can overlap near the midline when one arm obscures the other.
        # Require reversal of left/right wrist order or an almost touching pair
        # with both forearms pointing inward. Do not require equal wrist heights.
        return (p[0]>=-.06 and p[2]<=.06 and p[0]-p[2]>=.015
                and -.85<=p[1]<=1.65 and -.85<=p[3]<=1.65
                and abs(p[1]-p[3])<=1.25)
    @staticmethod
    def arm_changed(p,b,w,e):
        # A bent elbow can act as a pivot without moving its position.
        # Compare the forearm vector, not just elbow translation.
        a=(p[w]-p[e],p[w+1]-p[e+1]); old=(b[w]-b[e],b[w+1]-b[e+1])
        return math.dist(a,old)>=.12 or math.dist(p[e:e+2],b[e:e+2])>=.06
    def reset(self): self.__init__()
    def update(self,t,p,allow_start=True):
        """Return (reserve ordinary command routing, emit nurse shortcut)."""
        gap=self.last is not None and t-self.last>self.MAX_GAP
        if p is not None: self.last=t
        if self.state=='HELD':
            if p is not None and self.uncrossed(p):
                if self.release_since is None: self.release_since=t
                if t-self.release_since>=.25: self.reset()
                return True,False
            self.release_since=None
            return t-self.done<1.3,False
        if self.state=='CROSSING':
            if gap or not allow_start or t-self.started>self.MAX_TIME:
                self.reset(); return True,False
            if p is None:
                self.label='X: SHOW BOTH ARMS'; self.detail='pose landmarks missing'; return True,False
            b=self.base
            left_move=p[0]-b[0]; right_move=b[2]-p[2]
            inward=left_move>=.15 and right_move>=.15
            # Bilateral wrist travel relative to shoulders, plus forearm change,
            # provides temporal evidence even if elbows act as fixed pivots.
            arms=self.arm_changed(p,b,0,4) and self.arm_changed(p,b,2,6)
            shape=self.crossed(p)
            self.detail=f'inward L={left_move:.2f} R={right_move:.2f}; shape={shape}; forearms={arms}; wrists=({p[0]:.2f},{p[1]:.2f}) ({p[2]:.2f},{p[3]:.2f})'
            while self.hits and t-self.hits[0]>.65: self.hits.popleft()
            if shape and inward and arms:
                self.hits.append(t); self.label='X: HOLD'
                # Three observed crossed frames, spanning >=120ms. A missing
                # frame does not erase evidence, but can never trigger a command.
                if len(self.hits)>=3 and t-self.hits[0]>=.12:
                    self.state='HELD'; self.done=t; self.label='X: CALL NURSE'; return True,True
            else:
                self.label='X: CROSS BOTH'
                # Clear old evidence on an actually observed open pose.
                if self.uncrossed(p): self.hits.clear()
                if self.uncrossed(p) and t-self.started>.5 and left_move<.035 and right_move<.035:
                    self.reset()
            return True,False
        if not allow_start or p is None or gap:
            if gap or not allow_start: self.history.clear(); self.base=None; self.base_time=None
            if p is None: self.history.clear()
            self.label=''; return False,False
        b=self.base
        if b is not None and self.base_time is not None and t-self.base_time<=2.0:
            if p[0]-b[0]>=.09 and b[2]-p[2]>=.09 and p[1]<=1.65 and p[3]<=1.65:
                self.state='CROSSING'; self.started=t; self.label='X: CROSS BOTH'; return True,False
        if self.uncrossed(p):
            self.history.append((t,p))
            while self.history and t-self.history[0][0]>.55: self.history.popleft()
            if len(self.history)>=3 and t-self.history[0][0]>=.18 and all(max(v[k] for _,v in self.history)-min(v[k] for _,v in self.history)<=.16 for k in range(8)):
                self.base=tuple(median(v[k] for _,v in self.history) for k in range(8)); self.base_time=t
            self.label='X READY' if self.base_time is not None and t-self.base_time<=2.0 else ''
        else:
            self.history.clear(); self.label=''
            if self.base_time is not None and t-self.base_time>2.0: self.base=None; self.base_time=None
        return False,False
