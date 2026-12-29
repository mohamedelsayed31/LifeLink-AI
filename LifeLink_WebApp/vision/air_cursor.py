"""LifeLink nurse-only, camera-to-browser air cursor. No OS mouse injection."""
import argparse
import json
import math
import time

# A comfortable central camera area maps to the whole browser viewport.
X_MARGIN = .18
Y_MARGIN = .16
POINT_GRACE = .75


def clamp(value, low=0., high=1.):
    return min(high, max(low, value))


def observe_hand(hand, world=None, label=None):
    """Track hand identity/position independently of gesture classification."""
    if hand is None or len(hand.landmark)!=21:
        return None
    lm=hand.landmark
    image=[(a.x*640,a.y*480,a.z*640) for a in lm]
    if not all(math.isfinite(v) for q in image for v in q):
        return None
    palm_ids=(0,5,9,13,17)
    center=tuple(sum(getattr(lm[i],axis) for i in palm_ids)/5 for axis in ('x','y'))
    if not all(-.10<=v<=1.10 for v in center):
        return None
    scale=max(math.dist(image[0],image[9]),math.dist(image[5],image[17]))/640
    if scale<.019:
        return None
    def tip(i):
        return (clamp(lm[i].x),clamp(lm[i].y)) if -.025<=lm[i].x<=1.025 and -.025<=lm[i].y<=1.025 else None
    points=image
    if world is not None and len(world.landmark)==21:
        candidate=[(a.x,a.y,a.z) for a in world.landmark]
        if all(math.isfinite(v) for q in candidate for v in q) and math.dist(candidate[0],candidate[9])>1e-6:
            points=candidate
    def finger(base):
        length=sum(math.dist(points[i],points[i+1]) for i in range(base,base+3))
        if length<1e-6:
            return 0.,0.
        extension=math.dist(points[base],points[base+3])/length
        outward=(math.dist(points[0],points[base+3])-math.dist(points[0],points[base]))/length
        return extension,outward
    index,middle,ring,pinky=(finger(i) for i in (5,9,13,17))
    def raised(f,threshold=.73):
        return f[0]>=threshold and f[1]>=.14
    def tucked(f,threshold=.71):
        return f[0]<=threshold or (f[1]<.08 and f[0]<.84)
    i_tip,m_tip=tip(8),tip(12)
    ring_pinky_tucked=all(tucked(f,.77) for f in (ring,pinky))
    scroll_candidate=raised(index,.67) and raised(middle,.72) and ring_pinky_tucked
    extra_fingers=any(raised(f,.78) for f in (ring,pinky))
    point_candidate=raised(index,.73) and tucked(middle,.70) and ring_pinky_tucked
    # A locked pointing hand may bend naturally. Do not require every joint
    # to stay straight or the other fingers to be perfectly curled.
    hold_point=(index[0]>=.57 and index[1]>=.04 and not raised(middle,.72)
                and not extra_fingers and tucked(middle,.77))
    # Only a clear closed hand or open hand releases the mode. A bent or
    # briefly foreshortened index alone is not treated as a release.
    closed=(index[0]<.55 and index[1]<.04 and
            all(tucked(f,.70) for f in (middle,ring,pinky)))
    opened=(raised(middle,.76) and raised(ring,.78) and raised(pinky,.78))
    neutral=closed or opened
    pose=('scroll' if scroll_candidate else 'point' if point_candidate
          else 'neutral' if neutral else 'uncertain')
    return dict(center=center,scale=scale,label=label,tip=i_tip,middle=m_tip,
                pose=pose,hold_point=hold_point)

def hand_gesture(hand,relaxed=False,world=None):
    # Compatibility helper for standalone diagnostics.
    o=observe_hand(hand,world=world)
    if not o or not o['tip']:
        return None
    if o['pose']=='scroll' and o['middle']:
        return ('scroll',*(sum(q)/2 for q in zip(o['tip'],o['middle'])))
    if o['pose']=='point' or (relaxed and o['hold_point'] and o['pose']=='uncertain'):
        return ('point',*o['tip'])
    return None

def pointing_tip(hand):
    g=hand_gesture(hand)
    return g[1:] if g and g[0]=='point' else None


def screen_position(x,y):
    return (clamp((x-X_MARGIN)/(1-2*X_MARGIN)),
            clamp((y-Y_MARGIN)/(1-2*Y_MARGIN)))


class PointerFilter:
    """Adaptive smoothing with a short, non-interactive recovery indicator.
    A lost frame never produces an actionable pointer.
    """
    def __init__(self):
        self.seq=0
        self.reset()

    def reset(self):
        self.smooth=None
        self.since=None
        self.frames=0
        self.last_time=None
        self.last_raw=None
        self.acquired=False
        self.last_confirmed=None

    def update(self,points,now,actionable=True):
        self.seq+=1
        raw=screen_position(*points[0]) if len(points)==1 else None
        if raw is None:
            if (self.smooth is not None and self.last_time is not None
                    and 0 <= now-self.last_time <= POINT_GRACE):
                self.acquired=False
                self.frames=0
                self.since=None
                return dict(visible=False,holding=True,seq=self.seq,recovery='missing',
                            x=round(self.smooth[0],5),y=round(self.smooth[1],5))
            self.reset()
            return dict(visible=False,seq=self.seq)
        if (self.last_time is None or not 0 <= now-self.last_time <= POINT_GRACE
                or self.last_raw is None or math.dist(raw,self.last_raw)>.36):
            self.reset()
        resume=(self.last_confirmed is not None and 0<=now-self.last_confirmed<=.30
                and self.last_raw is not None and math.dist(raw,self.last_raw)<=.10)
        self.last_time=now
        self.last_raw=raw
        if self.smooth is None:
            self.smooth=raw
        else:
            delta=math.dist(raw,self.smooth)
            alpha=.82 if delta>.075 else .43 if delta>.018 else .19
            self.smooth=tuple(a+alpha*(b-a) for a,b in zip(self.smooth,raw))
        if actionable:
            if self.since is None:
                self.since=now
            self.frames+=1
            # Recover an already established pointer near its previous position.
            # A new hand/large jump still requires two confident observations.
            self.acquired=resume or (self.frames>=2 and now-self.since>=.055)
            if self.acquired:
                self.last_confirmed=now
        else:
            self.acquired=False
            self.frames=0
            self.since=None
        return dict(visible=self.acquired,holding=not self.acquired,
                    recovery=None if self.acquired else 'pose',seq=self.seq,
                    x=round(self.smooth[0],5),y=round(self.smooth[1],5))



class ScrollFilter:
    """Velocity scrolling: held displacement from a fixed neutral point
    means continuous movement. Only fresh, valid two-finger observations
    earn scroll distance, never elapsed time while tracking is missing.
    """
    START_ZONE=.035
    STOP_ZONE=.023
    MAX_OFFSET=.16
    MAX_RATE=.52        # normalized scroll units per second
    RECOVER_GAP=.60

    def __init__(self):
        self.session=0
        self.reset()

    def reset(self):
        self.anchor=None
        self.smooth=None
        self.started=None
        self.last_time=None
        self.last_raw=None
        self.frames=0
        self.total=0.
        self.ready=False
        self.paused=False
        self.rate=0.
        self.direction=0
        self.initial=[]

    def suspend(self,now):
        # A transient pose/hand loss stops scrolling immediately. Retain the
        # neutral position briefly to avoid forcing another lifting gesture.
        if self.last_time is None:
            return
        if now-self.last_time>self.RECOVER_GAP:
            self.reset()
            return
        self.paused=True
        self.ready=False
        self.rate=0.
        self.direction=0

    def _restart(self,now,preserve=False):
        anchor=self.anchor if preserve else None
        self.reset()
        self.anchor=anchor
        self.session+=1
        self.started=now

    def update(self,raw,now):
        x,y=raw
        gap=now-self.last_time if self.last_time is not None else float('inf')
        jump=self.last_raw is not None and math.dist(raw,self.last_raw)>.32
        if self.paused or self.last_time is None or not 0<=gap<=.35 or jump:
            preserve=(self.anchor is not None and 0<=gap<=self.RECOVER_GAP and not jump)
            self._restart(now,preserve=preserve)
            gap=0.
        dt=min(.20,max(0.,gap))
        self.last_time=now
        self.last_raw=raw
        self.frames+=1
        self.smooth=y if self.smooth is None else self.smooth+.65*(y-self.smooth)
        if not self.ready:
            # Normal arming samples establish a neutral position. If recovering
            # the same locked hand, retain its previous neutral position.
            if self.anchor is None:
                self.initial.append(y)
                if self.frames>=3 and now-self.started>=.10:
                    values=sorted(self.initial)
                    self.anchor=values[len(values)//2]
                    self.ready=True
            elif self.frames>=2 and now-self.started>=.06:
                self.ready=True
            self.rate=0.
            self.direction=0
        else:
            raw_delta=y-self.anchor
            smooth_delta=self.smooth-self.anchor
            magnitude=abs(raw_delta)
            sign=1 if raw_delta>0 else -1
            # Raw observation immediately stops/reverses a rate; smoothed
            # amplitude controls speed. Neutral is a hysteretic dead zone.
            if magnitude<=self.STOP_ZONE or (self.direction!=sign and magnitude<self.START_ZONE):
                self.direction=0
                self.rate=0.
            else:
                self.direction=sign
                strength=clamp((max(0.,sign*smooth_delta)-self.STOP_ZONE)/(self.MAX_OFFSET-self.STOP_ZONE))
                self.rate=sign*(.065+(self.MAX_RATE-.065)*strength)
            self.total+=self.rate*dt
        sx,sy=screen_position(x,y)
        return dict(visible=False,gesture='scroll',scroll_ready=self.ready,
                    scroll_session=self.session,scroll_total=round(self.total,5),
                    scroll_direction='up' if self.direction<0 else 'down' if self.direction>0 else 'stop',
                    scroll_rate=round(abs(self.rate),4),
                    x=round(sx,5),y=round(sy,5))


class AirGestureTracker:
    """Lock the selected palm, then use a debounced mode state machine.
    Fresh palm tracking continues even when finger pose is ambiguous.
    A lost/ambiguous pose never authorizes a new click or scroll.
    """
    def __init__(self):
        self.pointer=PointerFilter()
        self.scroll=ScrollFilter()
        self.seq=0
        self.mode=None
        self.hand=None
        self.last_seen=None
        self.pending=None
        self.pending_since=None
        self.pending_frames=0
        self.epoch=0
        self.was_safe=False

    def _cancel_pending(self):
        self.pending=None
        self.pending_since=None
        self.pending_frames=0

    def _reset_hand(self):
        self.hand=None
        self.last_seen=None
        self.mode=None
        self._cancel_pending()
        self.pointer.reset()
        self.scroll.reset()

    def _match(self,observations,now):
        if self.hand and (self.last_seen is None or now-self.last_seen>POINT_GRACE):
            self._reset_hand()
        if self.hand:
            # Palm-center distance (not fingertip) survives bending/rotation.
            limit=min(.48,max(.23,2.8*self.hand['scale']))
            def plausible(o):
                d=math.dist(o['center'],self.hand['center'])
                different=(o['label'] and self.hand['label'] and o['label']!=self.hand['label'])
                return d<=limit and not (different and d>.12)
            valid=[o for o in observations if plausible(o)]
            if not valid:
                return None
            def cost(o):
                penalty=.09 if o['label'] and self.hand['label'] and o['label']!=self.hand['label'] else 0.
                scale_penalty=.04*abs(math.log(max(.001,o['scale'])/max(.001,self.hand['scale'])))
                return math.dist(o['center'],self.hand['center'])+penalty+scale_penalty
            ranked=sorted(valid,key=cost)
            if len(ranked)>1 and cost(ranked[1])-cost(ranked[0])<.045:
                return None # Don't jump between two crossing hands.
            return ranked[0]
        # Unambiguous initial acquisition: either hand may operate the system.
        candidates=[o for o in observations if o['tip'] and o['pose'] in ('point','scroll')]
        return candidates[0] if len(candidates)==1 else None

    def _commit(self,desired,now):
        if desired==self.mode:
            self._cancel_pending()
            return True
        if desired is None:
            self._cancel_pending()
            return False
        if self.pending!=desired:
            self.pending=desired
            self.pending_since=now
            self.pending_frames=1
            return False
        self.pending_frames+=1
        delay=.32 if desired=='neutral' else .08
        if self.pending_frames<2 or now-self.pending_since<delay:
            return False
        old=self.mode
        self.mode=None if desired=='neutral' else desired
        self._cancel_pending()
        # Keep smoothed position during transition, but never replay scroll.
        self.scroll.reset()
        if self.mode is None:
            self.pointer.reset()
        if old!=self.mode:
            self.epoch+=1
        return True

    def _finish(self,state,tracked,safe=False):
        if self.was_safe and not safe:
            self.epoch+=1
        self.was_safe=safe
        state.update(seq=self.seq,action_epoch=self.epoch,
                     hand_tracked=tracked,control_mode=self.mode or 'idle')
        return state

    def update(self,observations,now):
        self.seq+=1
        o=self._match(observations,now)
        if o is None:
            self._cancel_pending()
            if self.mode=='scroll': self.scroll.suspend(now)
            else: self.scroll.reset()
            if self.hand:
                state=self.pointer.update([],now)
                state['gesture']='lost'
                return self._finish(state,False)
            # No hand, or two possible hands: ambiguous detections don't
            # count as a deliberate release.
            neutral=not observations or (len(observations)==1 and observations[0]['pose']=='neutral')
            return self._finish(dict(visible=False,gesture='none' if neutral else 'lost'),False)

        recovered=self.last_seen is not None and now-self.last_seen>.35
        self.hand=o
        self.last_seen=now
        pose=o['pose']
        if pose=='scroll' and (not o['tip'] or not o['middle']):
            pose='uncertain'
        if pose=='point' and not o['tip']:
            pose='uncertain'
        # A slight bend keeps POINT mode, instead of reclassifying each frame.
        desired=('point' if self.mode=='point' and pose=='uncertain' and o['hold_point'] and o['tip']
                 else pose if pose in ('point','scroll','neutral') else None)
        committed=self._commit(desired,now)
        if desired=='neutral' and committed and self.mode is None:
            self._reset_hand()
            return self._finish(dict(visible=False,gesture='none'),True)

        if self.mode=='scroll' and desired=='scroll' and committed and not recovered:
            raw=tuple(sum(q)/2 for q in zip(o['tip'],o['middle']))
            state=self.scroll.update(raw,now)
            return self._finish(state,True,safe=state['scroll_ready'])

        if self.mode=='scroll': self.scroll.suspend(now)
        else: self.scroll.reset()
        if o['tip'] and (self.mode=='point' or desired in ('point','scroll') or self.mode=='scroll'):
            actionable=(self.mode=='point' and desired=='point' and committed and not recovered)
            # Follow actual observed fingertip through bends, uncertain poses
            # and mode transitions, even if temporarily not safe to click.
            state=self.pointer.update([o['tip']],now,actionable=actionable)
            state['gesture']='point' if state['visible'] else 'lost'
            return self._finish(state,True,safe=state['visible'])

        state=self.pointer.update([],now)
        state['gesture']='lost'
        return self._finish(state,True)


def run(camera=0):
    import cv2
    import mediapipe as mp
    cap=cv2.VideoCapture(camera,cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap=cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Camera unavailable')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_FPS,30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1) # Best effort; some Windows drivers ignore this.
    filt=AirGestureTracker()
    previous=None; fps=0.
    print('[READY] Nurse air cursor (browser only; classic gestures paused)',flush=True)
    try:
        # No native topmost camera window: the real dashboard remains visible.
        with mp.solutions.hands.Hands(max_num_hands=2,model_complexity=0,
                                      min_detection_confidence=.45,
                                      min_tracking_confidence=.45) as hands:
            while True:
                ok,frame=cap.read()
                if not ok:
                    raise RuntimeError('Camera read failed')
                frame=cv2.resize(cv2.flip(frame,1),(640,480))
                result=hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                now=time.perf_counter()
                observations=[]
                hand_landmarks=result.multi_hand_landmarks or []
                world_landmarks=getattr(result,"multi_hand_world_landmarks",None) or []
                for i,h in enumerate(hand_landmarks):
                    world=world_landmarks[i] if i<len(world_landmarks) else None
                    handedness=getattr(result,"multi_handedness",None) or []
                    label=handedness[i].classification[0].label if i<len(handedness) and handedness[i].classification else None
                    observation=observe_hand(h,world=world,label=label)
                    if observation is not None:
                        observations.append(observation)
                pointer=filt.update(observations,now)
                if previous is not None:
                    fps=.85*fps+.15/max(now-previous,.001)
                previous=now
                scrolling=pointer['gesture']=='scroll'
                state=('TWO-FINGER SCROLL' if scrolling else 'POINTING' if pointer['visible']
                       else 'HAND LOCKED / CHECKING POSE' if pointer.get('hand_tracked')
                       else 'REACQUIRING FINGERTIP' if pointer.get('holding')
                       else 'SHOW ONE OR TWO FINGERS' if hand_landmarks else 'NO HAND DETECTED')
                tracking=['Index + middle'] if scrolling else ['Index fingertip'] if pointer['visible'] else []
                print('[STATUS] '+json.dumps(dict(engine_state=state,
                      tracking=tracking,pointer=pointer,hands_seen=len(hand_landmarks),fps=round(fps,1))),flush=True)
    finally:
        cap.release()
        print('[STOPPED] Nurse air cursor released camera',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='LifeLink nurse air cursor')
    parser.add_argument('--camera',type=int,default=0)
    run(parser.parse_args().camera)
