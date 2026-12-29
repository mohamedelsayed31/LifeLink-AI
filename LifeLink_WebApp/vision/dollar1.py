"""Direction-sensitive $1 unistroke matcher for LifeLink.
Based on Wobbrock, Wilson & Li (UIST 2007),
https://depts.washington.edu/acelab/proj/dollar/ . Independent implementation.
Adaptation: uniform scaling handles line gestures; retain absolute direction
and amplitude gates, then use the existing DTW classifier as a safety veto.
No external dependencies. Coordinates are the existing calibrated 2-D paths.
"""
import math
from functools import lru_cache
from statistics import median

AXES = {'NEXT': (1,0), 'PREVIOUS': (-1,0), 'CONFIRM': (0,-1), 'BACK': (0,1)}
N = 64
PHI = (math.sqrt(5)-1)/2


def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])


def resample(points, n=N):
    if n < 2 or len(points)<2 or not all(len(p)==2 and all(math.isfinite(v) for v in p) for p in points):
        raise ValueError('Invalid stroke')
    lengths=[0.0]
    for a,b in zip(points,points[1:]): lengths.append(lengths[-1]+distance(a,b))
    if lengths[-1]<=1e-9: raise ValueError('Zero-length stroke')
    out=[]; j=0
    for i in range(n):
        target=lengths[-1]*i/(n-1)
        while j<len(points)-2 and lengths[j+1]<=target: j+=1
        width=lengths[j+1]-lengths[j]
        f=(target-lengths[j])/width if width>0 else 0.0
        a,b=points[j],points[j+1]
        out.append((a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1])))
    out[-1]=tuple(points[-1]); return tuple(out)


def centroid(points):
    return tuple(sum(p[k] for p in points)/len(points) for k in (0,1))


def rotate(points, angle):
    c,s=math.cos(angle),math.sin(angle)
    return tuple((x*c-y*s,x*s+y*c) for x,y in points)


@lru_cache(maxsize=4096)
def _normalize(points):
    p=resample(points); cx,cy=centroid(p)
    angle=math.atan2(cy-p[0][1],cx-p[0][0])
    p=rotate(tuple((x-cx,y-cy) for x,y in p),-angle)
    # Uniform scale rather than dividing by a near-zero height of a line.
    span=max(max(q[k] for q in p)-min(q[k] for q in p) for k in (0,1))
    if span<=1e-9: raise ValueError('Degenerate stroke')
    cx,cy=centroid(p)
    return tuple(((x-cx)/span,(y-cy)/span) for x,y in p)


def normalize(points):
    return _normalize(tuple(tuple(p) for p in points))


def best_angle_distance(a,b):
    """Golden-section search for minimum ordered point-to-point distance."""
    def score(angle):
        return sum(distance(x,y) for x,y in zip(rotate(a,angle),b))/len(a)
    lo,hi=math.radians(-15),math.radians(15)
    x1=PHI*lo+(1-PHI)*hi; x2=(1-PHI)*lo+PHI*hi
    f1,f2=score(x1),score(x2)
    while hi-lo>math.radians(2):
        if f1<f2:
            hi,x2,f2=x2,x1,f1; x1=PHI*lo+(1-PHI)*hi; f1=score(x1)
        else:
            lo,x1,f1=x1,x2,f2; x2=(1-PHI)*lo+PHI*hi; f2=score(x2)
    return min(f1,f2,score(0))


def predict_dollar1(query, bank):
    groups={}
    for cmd,name,p in bank: groups.setdefault((cmd,name),[]).append(p)
    scores={}; matched={}
    for (cmd,name),templates in groups.items():
        if name not in query or cmd not in AXES: continue
        q=query[name]; typical=median(p['amplitude'] for p in templates)
        if sum(a*b for a,b in zip(q['direction'],AXES[cmd]))<.78: continue
        if typical<=0 or not .45<=q['amplitude']/typical<=2.3: continue
        try: a=normalize(q['shape'])
        except ValueError: continue
        for p in templates:
            if sum(a*b for a,b in zip(q['direction'],p['direction']))<.75: continue
            if p['amplitude']<=0: continue
            try: b=normalize(p['shape'])
            except ValueError: continue
            score=best_angle_distance(a,b)+.15*abs(math.log(q['amplitude']/p['amplitude']))
            if score<scores.get(cmd,float('inf')): scores[cmd]=score; matched[cmd]=name
    if not scores: return ('REJECTED','-',None,'$1 no compatible template')
    rank=sorted(scores,key=scores.get); best=rank[0]; score=scores[best]; name=matched[best]
    if score>.25: return ('REJECTED',name,score,'$1 distance too high')
    if len(rank)>1 and scores[rank[1]]-score<.055: return ('REJECTED',name,score,'$1 ambiguous match')
    for other in rank[1:]:
        other_name=matched[other]
        if (name=='Object' or other_name=='Object' or name[0]!=other_name[0]) and scores[other]<.24:
            return ('REJECTED',name,score,'$1 conflicting sources')
    return (best,name,score,'match')


def predict_hybrid(query,bank,dtw_predict):
    """$1 must accept; DTW must independently agree. Never promote a rejection."""
    candidate=predict_dollar1(query,bank)
    baseline=dtw_predict(query,bank)
    if baseline[0]=='REJECTED': return baseline
    if candidate[0]=='REJECTED': return candidate
    if candidate[0]!=baseline[0]: return ('REJECTED',candidate[1],candidate[2],'$1 / DTW disagreement')
    # Keep baseline channel for existing recovery semantics; $1 distance is logged.
    return (candidate[0],baseline[1],candidate[2],'match')
