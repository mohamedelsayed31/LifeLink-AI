"""Independent channel + direction calibration for LifeLink's $1/DTW engine.

Samples retain the original flat direction-indexed bank so the existing
recognition and team adapters can load it. Schema 2 declares the exact
channel/direction plan; schema 1 remains readable for activated patients.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from multimodal_recognition_v3 import prepare, build, dist, AXES

COORD = 'mirrored 640x480; palm/object absolute; finger wrist-relative; wrist/elbow shoulder-relative'
CHANNELS = {'L Palm','R Palm','L Finger','R Finger','L Wrist','R Wrist','L Elbow','R Elbow','Object'}


def sample_from_points(direction, channel, points, window):
    if direction not in AXES or channel not in CHANNELS:
        raise ValueError('Unknown channel or direction')
    f=prepare(points,window,channel)
    minimum=12 if channel.endswith('Finger') else 24
    if not f or f['amplitude']<minimum or sum(a*b for a,b in zip(f['direction'],AXES[direction]))<.85:
        raise ValueError('Movement too small, wrong direction, or tracking interrupted; retry')
    return dict(command=direction,window_s=window,candidate_channels=[channel],channels={channel:{'points':points}})


def verify(data, allow_incomplete=False, only_channel=None):
    """Leave one sample out, never borrow another channel's reference.
    Build once; compare only features of the channel being validated.
    """
    from automatic_runtime import guarded_predict, motion_axis
    by_channel=defaultdict(list)
    pair_sizes=defaultdict(int)
    failures=[]
    for direction,samples in data['samples'].items():
        for i,s in enumerate(samples):
            names=s.get('candidate_channels',[])
            if len(names)!=1:
                failures.append(f'{direction} sample {i+1}: invalid channel')
                continue
            name=names[0]
            if only_channel is not None and name!=only_channel:
                continue
            pair_sizes[name,direction]+=1
            f=prepare(s['channels'][name]['points'],s['window_s'],name)
            by_channel[name].append((direction,i,f))
    good=total=0
    per_channel={}
    for name,rows in by_channel.items():
        local_good=local_total=0
        for direction,i,f in rows:
            if allow_incomplete and pair_sizes[name,direction]<2:
                continue
            bank=[(cmd,name,feature) for cmd,j,feature in rows
                  if feature is not None and (cmd,j)!=(direction,i)]
            axis=motion_axis(*(v*f['amplitude'] for v in f['direction']),minimum=8.) if f else None
            decision=guarded_predict({name:f} if f else {},bank,{name:axis} if axis else {},'dollar1',personalized=True)
            total+=1; local_total+=1
            if decision[0]==direction:
                good+=1; local_good+=1
            else:
                failures.append(f'{name} / {direction} sample {i+1}: {decision[3]}')
        per_channel[name]={'correct':local_good,'total':local_total,'passed':local_good==local_total}
    return dict(passed=(allow_incomplete or total>0) and good==total and not failures,
                correct=good,total=total,by_channel=per_channel,
                message='; '.join(failures) or 'All held-out recordings matched')


def validate_candidate(draft, sample):
    """First reference passes quality/axis checks, not a fabricated LOO result.
    Starting with sample 2, the same channel's comparable recordings must
    remain consistent. Other channels can neither validate nor block it.
    """
    direction=sample['command']; channel=sample['candidate_channels'][0]
    sample_from_points(direction,channel,sample['channels'][channel]['points'],sample['window_s'])
    groups={d:list(group) for d,group in draft['samples'].items()}
    group=groups[direction]
    same_pair=[s for s in group if s.get('candidate_channels')==[channel]]
    if len(same_pair)>=5:
        raise ValueError('Five samples already recorded for this channel and direction')
    group.append(sample)
    report=verify({'samples':groups},allow_incomplete=True,only_channel=channel)
    if not report['passed']:
        raise ValueError('Inconsistent calibration: '+report['message'])
    return {'first_sample':not same_pair,**report}


class SampleRecorder:
    """Records the missing samples of one channel and direction in one go.

    It waits for the person instead of a timer: hold still, move, stop, go back.
    An unclear move is only repeated; it never ends the recording.
    """
    WORDS={'NEXT':'RIGHT','PREVIOUS':'LEFT','CONFIRM':'UP','BACK':'DOWN'}

    def __init__(self,direction,channel,draft,target=5):
        self.direction=direction; self.channel=channel; self.word=self.WORDS[direction]
        self.draft={'samples':{d:list(draft['samples'].get(d,())) for d in AXES}}
        self.before=sum(s.get('candidate_channels')==[channel] for s in self.draft['samples'][direction])
        self.target=target; self.samples=[]; self.failures=0
        small=channel.endswith('Finger')
        self.radius=6. if small else 16.            # how still "still" is
        self.clear=16. if small else 40.            # a clear move
        self.small=13. if small else 26.            # a small move, if it is held longer
        self.good=None; self.restart('Hold still')

    @property
    def count(self): return self.before+len(self.samples)
    @property
    def done(self): return self.count>=self.target

    def restart(self,message,good=None):
        self.state='HOLD'; self.points=[]; self.message=message; self.good=good; self.steady_since=None; self.start=None

    def steady(self,t):
        recent=[p for p in self.points if p[0]>=t-.5]
        if len(recent)<5 or recent[-1][0]-recent[0][0]<.35: return False
        middle=tuple(median(p[k] for p in recent) for k in (1,2))
        return max(dist(p[1:],middle) for p in recent)<=self.radius

    def update(self,t,point):
        if self.done: return
        if point is not None: self.points.append((t,*point))
        lost=not self.points or t-self.points[-1][0]>.5
        if self.state=='BACK':
            # Going back to the start is not a sample.
            if lost or dist(self.points[-1][1:],self.start)<=max(self.radius,.35*self.length) or t-self.back_at>4:
                self.restart('Hold still',self.good)
            return
        if self.state=='HOLD':
            self.points=[p for p in self.points if p[0]>=t-.7]
            if lost: self.message='Show your '+self.part()
            elif self.steady(t):
                self.start=tuple(median(p[k] for p in self.points) for k in (1,2))
                self.state='MOVE'; self.message=f'Move {self.word}, then stop'
            elif self.message.startswith('Show'): self.message='Hold still'
            return
        length=0. if lost else dist(self.points[-1][1:],self.start)
        if lost:
            if max((dist(p[1:],self.start) for p in self.points),default=0.)>=self.clear: self.finish()
            else: self.restart('Show your '+self.part())
        elif length<self.small:
            self.points=[p for p in self.points if p[0]>=t-.7]; self.steady_since=None  # still waiting for the move
        elif self.steady(t):
            if self.steady_since is None: self.steady_since=t
            if length>=self.clear or t-self.steady_since>=.8: self.finish()
        else: self.steady_since=None

    def finish(self):
        t0=self.points[0][0]; points=[(a-t0,x,y) for a,x,y in self.points]
        end=self.points[-1][1:]; self.length=dist(end,self.start); self.back_at=self.points[-1][0]; self.state='BACK'
        try:
            sample=sample_from_points(self.direction,self.channel,points,points[-1][0])
        except ValueError:
            if sum((e-b)*v for e,b,v in zip(end,self.start,AXES[self.direction]))<-.7*self.length:
                self.restart('Hold still',self.good); return  # the way back, not a wrong move: start from here
            self.good=False; self.message=f'Not clear. Go back and move {self.word}'; return
        try:
            validate_candidate(self.draft,sample)
        except ValueError:
            self.failures+=1; self.good=False; self.message='Go back and make the same move again'
            if self.failures>=3 and self.samples:
                # The first move was probably the unusual one: start this direction again.
                for s in self.samples: self.draft['samples'][self.direction].remove(s)
                self.samples=[]; self.failures=0; self.message='Go back. We start this direction again'
            return
        self.failures=0; self.samples.append(sample); self.draft['samples'][self.direction].append(sample)
        self.good=True; self.message='Good! Now go back to the start'

    def part(self):
        if self.channel=='Object': return 'object'
        return {'L':'LEFT ','R':'RIGHT '}[self.channel[0]]+{'Palm':'hand','Finger':'finger','Wrist':'arm','Elbow':'arm'}[self.channel[2:]]


def load_personalized(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    control=data.get('control')
    schema=data.get('schema')
    if schema not in (1,2) or data.get('coordinate_system')!=COORD or not control:
        raise ValueError('Invalid personalized profile schema')
    mapping=control['mapping']; samples=data['samples']; channels=control['channels']
    if not mapping or not set(mapping)<=set(AXES) or not set(mapping.values())<=set(AXES) or len(set(mapping.values()))!=len(mapping):
        raise ValueError('Invalid action mapping')
    if not channels or len(set(channels))!=len(channels) or not set(channels)<=CHANNELS:
        raise ValueError('Invalid movement channels')
    if set(samples)!=set(AXES):
        raise ValueError('Invalid direction set')
    if schema==2:
        plan=control.get('channel_directions')
        if not isinstance(plan,dict) or set(plan)!=set(channels) or any(
            not ds or len(ds)!=len(set(ds)) or not set(ds)<=set(mapping) for ds in plan.values()
        ) or set().union(*(set(ds) for ds in plan.values()))!=set(mapping):
            raise ValueError('Invalid multi-channel calibration plan')
        expected={(c,d):5 for c,ds in plan.items() for d in ds}
        actual=defaultdict(int)
    for direction,group in samples.items():
        if schema==1 and len(group)!=(5 if direction in mapping else 0):
            raise ValueError('Incomplete legacy calibration')
        for sample in group:
            if sample['command']!=direction or len(sample['candidate_channels'])!=1:
                raise ValueError('Invalid template')
            name=sample['candidate_channels'][0]
            if name not in channels:
                raise ValueError('Unconfigured movement channel')
            if schema==2:
                actual[name,direction]+=1
            sample_from_points(direction,name,sample['channels'][name]['points'],sample['window_s'])
    if schema==2 and dict(actual)!=expected:
        raise ValueError('Incomplete or unexpected multi-channel calibration pair')
    if not build(data):
        raise ValueError('No valid calibrated templates')
    return data


def classify_external_object(data, points, window):
    """Team adapter: complete mirrored 640x480 center trajectory, no TCP dispatch."""
    from automatic_runtime import guarded_predict, motion_axis
    f=prepare(points,window,'Object')
    if f is None:
        return ('REJECTED','Object',None,'incomplete or invalid path')
    axis=motion_axis(*(v*f['amplitude'] for v in f['direction']))
    result=guarded_predict({'Object':f},build(data),{'Object':axis} if axis else {},'dollar1',personalized=bool(data.get('control',{}).get('gesture_policy')=='calibrated-directions-v2'))
    if result[0]!='REJECTED' and data.get('control'):
        return (data['control']['mapping'][result[0]],*result[1:])
    return result


if __name__=='__main__':
    print(json.dumps(verify(json.load(sys.stdin))))
