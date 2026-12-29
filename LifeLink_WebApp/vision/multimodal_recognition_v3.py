"""LifeLink: guarded multimodal DTW prototype, offline LOO and guided camera test.
No socket, backend, or patient commands. Uses schema-1 calibration JSON files.
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import median

COMMANDS = ('NEXT', 'PREVIOUS', 'CONFIRM', 'BACK')
AXES = {'NEXT': (1,0), 'PREVIOUS': (-1,0), 'CONFIRM': (0,-1), 'BACK': (0,1)}
N = 24
ROOT = Path(__file__).resolve().parent


def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def _prepare_raw(points, window, channel):
    """Preserve direction, separate amplitude from shape, reject missing data."""
    if len(points) < 5 or not all(len(p)==3 and all(math.isfinite(v) for v in p) for p in points):
        return None
    if points[0][0] > .65 or points[-1][0] < window-.65:
        return None
    gap = .32 if channel.endswith('Finger') else .70  # same as Track.gap
    if any(not 0 < b[0]-a[0] <= gap for a,b in zip(points, points[1:])):
        return None
    first = [p for p in points if p[0] <= points[0][0]+.25]
    last = [p for p in points if p[0] >= points[-1][0]-.25]
    start = tuple(median(p[k] for p in first) for k in (1,2))
    end = tuple(median(p[k] for p in last) for k in (1,2))
    dx,dy = end[0]-start[0],end[1]-start[1]
    amplitude = math.hypot(dx,dy)
    if amplitude < 8: return None
    smooth = []
    for _,x,y in points:
        if smooth:
            x=.4*x+.6*smooth[-1][0]; y=.4*y+.6*smooth[-1][1]
        smooth.append((x,y))
    travel = smooth
    if channel.endswith(('Palm','Wrist')):
        # A held hand shakes a little. Measure the travel only, not the waiting.
        along=[((x-start[0])*dx+(y-start[1])*dy)/(amplitude**2) for x,y in smooth]
        b=next((i for i,p in enumerate(along) if p>=.9),len(along)-1)
        a=max((i for i in range(b) if along[i]<=.1),default=0)
        if b-a>=3 and a>0:
            a=max(0,a-2); points=points[a:b+3]; smooth=smooth[a:b+3]; travel=smooth
    length=sum(dist(x,y) for x,y in zip(travel,travel[1:]))
    straight=min(1, amplitude/max(length,1e-9))
    if straight < .48: return None
    # Remove initial/final holds using progress along net motion, not a fixed speed.
    progress=[((x-start[0])*dx+(y-start[1])*dy)/(amplitude**2) for x,y in smooth]
    lo=next((i for i,p in enumerate(progress) if p>=.05),0)
    hi=next((i for i in range(lo+1,len(progress)) if progress[i]>=.95),len(progress)-1)
    lo=max(0,lo-1)
    if hi<=lo: return None
    ts=[p[0] for p in points[lo:hi+1]]
    seg=smooth[lo:hi+1]; duration=ts[-1]-ts[0]
    if duration<=0: return None
    shape=[]; j=0
    for k in range(N):
        t=ts[0]+duration*k/(N-1)
        while j+1<len(ts)-1 and ts[j+1]<t: j+=1
        f=max(0,min(1,(t-ts[j])/(ts[j+1]-ts[j])))
        x=seg[j][0]+f*(seg[j+1][0]-seg[j][0]); y=seg[j][1]+f*(seg[j+1][1]-seg[j][1])
        shape.append(((x-start[0])/amplitude,(y-start[1])/amplitude))
    return {'shape':shape,'amplitude':amplitude,'direction':(dx/amplitude,dy/amplitude),'duration':duration}


def prepare(points, window, channel):
    # Preserve successful baseline paths. Robust fallback only for noisy bottle paths.
    result = _prepare_raw(points, window, channel)
    if result is not None or channel != 'Object' or len(points) < 5:
        return result
    if not all(len(p)==3 and all(math.isfinite(v) for v in p) for p in points):
        return None
    if points[0][0] > .65 or points[-1][0] < window-.65:
        return None
    if any(not 0 < b[0]-a[0] <= .70 for a,b in zip(points,points[1:])):
        return None
    # Three-observation median removes isolated box-centre jumps without filling gaps.
    filtered=[(p[0], *(median(q[k] for q in points[max(0,i-1):i+2]) for k in (1,2))) for i,p in enumerate(points)]
    result=_prepare_raw(filtered,window,channel)
    if result is not None:
        result['median_recovery']=True
    return result


def dtw(a,b):
    """Dynamic time warping with a constrained alignment band."""
    m=len(b); prev=[float('inf')]*(m+1); prev[0]=0
    for i,p in enumerate(a,1):
        cur=[float('inf')]*(m+1)
        for j in range(max(1,i-6),min(m,i+6)+1):
            cur[j]=dist(p,b[j-1])+min(prev[j],cur[j-1],prev[j-1])
        prev=cur
    return prev[m]/max(len(a),m)


def load_profile(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema')!=1 or set(data.get('samples',{}))!=set(COMMANDS):
        raise ValueError('Incompatible profile schema')
    if data.get('coordinate_system')!='mirrored 640x480; palm/object absolute; finger wrist-relative; wrist/elbow shoulder-relative':
        raise ValueError('Incompatible coordinates')
    for cmd in COMMANDS:
        if len(data['samples'][cmd])<2: raise ValueError('Need at least two samples for '+cmd)
        if any(s['command']!=cmd for s in data['samples'][cmd]): raise ValueError('Invalid label')
    return data


def query_features(channels,window):
    result={}
    for name,pts in channels.items():
        f=prepare(pts,window,name)
        if f is not None: result[name]=f
    return result


def build(data, excluded=None):
    bank=[]
    for cmd,ss in data['samples'].items():
        for i,s in enumerate(ss):
            if excluded==(cmd,i): continue
            for name in s['candidate_channels']:
                p=prepare(s['channels'][name]['points'],s['window_s'],name)
                if p is not None: bank.append((cmd,name,p))
    return bank


def predict(query,bank):
    # Estimate per-command/channel range from training samples ONLY.
    grouped={}
    for cmd,name,p in bank: grouped.setdefault((cmd,name),[]).append(p)
    scores={}; matched={}
    for (cmd,name),templates in grouped.items():
        if name not in query: continue
        q=query[name]; typical=median(p['amplitude'] for p in templates)
        # Same direction criterion as calibration; independent of expected trial label.
        if sum(a*b for a,b in zip(q['direction'],AXES[cmd])) < .78: continue
        ratio=q['amplitude']/typical
        if not .45<=ratio<=2.3: continue
        for p in templates:
            cosine=sum(a*b for a,b in zip(q['direction'],p['direction']))
            if cosine<.75: continue
            score=dtw(q['shape'],p['shape'])+.15*abs(math.log(q['amplitude']/p['amplitude']))
            if score<scores.get(cmd,float('inf')): scores[cmd]=score; matched[cmd]=name
    if not scores: return ('REJECTED','-',None,'no compatible movement/template')
    rank=sorted(scores,key=scores.get); best=rank[0]; score=scores[best]
    if score>.32: return ('REJECTED',matched[best],score,'distance too high')
    if len(rank)>1 and scores[rank[1]]-score<.055: return ('REJECTED',matched[best],score,'ambiguous match')
    # Reject independent conflicting strong channels (different arm sides or object).
    # Same-side finger motion is often secondary to gross motion.
    name=matched[best]
    for other in rank[1:]:
        other_name=matched[other]
        independent=(name=='Object' or other_name=='Object' or name[0]!=other_name[0])
        if independent and scores[other]<.24:
            return ('REJECTED',name,score,'conflicting sources')
    return (best,name,score,'match')


def offline(data):
    matrix={c:Counter() for c in COMMANDS}; count=0; correct=0
    for cmd,ss in data['samples'].items():
        for i,s in enumerate(ss):
            # Held-out sample: all its channels excluded from the bank.
            bank=build(data,(cmd,i))
            q=query_features({n:c['points'] for n,c in s['channels'].items()},s['window_s'])
            result,name,score,why=predict(q,bank); matrix[cmd][result]+=1
            count+=1; correct+=result==cmd
            print(f'{cmd:8} {i+1} -> {result:8} {name:10} distance={score if score is not None else "-"} | {why}')
    print(f'[LOO] {data["profile"]}: {correct}/{count} correct; {100*correct/count:.1f}% (same-session only)')
    print('Expected  '+''.join(f'{c:>10}' for c in (*COMMANDS,'REJECTED')))
    for c in COMMANDS: print(f'{c:10}'+''.join(f'{matrix[c][p]:10}' for p in (*COMMANDS,'REJECTED')))
    print('[NOTE] Not independent live accuracy; no negative examples in calibration.')
    return correct,count


def object_diagnostics(points, window, bank):
    if len(points)<5: return f'points={len(points)} | insufficient detections'
    gap=max(b[0]-a[0] for a,b in zip(points,points[1:]))
    detail=f'points={len(points)} start={points[0][0]:.2f}s end={points[-1][0]:.2f}s max_gap={gap:.2f}s'
    if points[0][0]>.65 or points[-1][0]<window-.65: return detail+' | missing start/end'
    if gap>.70: return detail+' | tracking gap'
    q=prepare(points,window,'Object')
    if q is None: return detail+' | insufficient/irregular motion'
    result=predict({'Object':q},bank)
    return detail+f' | amplitude={q["amplitude"]:.1f}px | median_recovery={q.get("median_recovery",False)} | object_only={result[0]} | {result[3]}'


def choose_bottle(detections,target,t,recording):
    # No fabricated samples, and no target switch after a long loss during a trial.
    if target is not None:
        if t-target[0]>.65:
            if recording: return None
            target=None
        else:
            close=[d for d in detections if dist(d[2],target[1][2])<150]
            if close: return min(close,key=lambda d:dist(d[2],target[1][2]))
            return None
    strong=[d for d in detections if d[0]>=.4]
    return max(strong,key=lambda d:d[0]) if len(strong)==1 else None


def live(data,seconds,object_focus=False):
    import cv2
    import mediapipe as mp
    from ultralytics import YOLO
    import random
    bank=build(data); use_object=any(name=='Object' for _,name,_ in bank)
    model_path=ROOT/'yolo26n.pt'
    if use_object and not model_path.is_file(): raise FileNotFoundError(model_path)
    model=YOLO(str(model_path)) if use_object else None
    api=mp.solutions.holistic; draw=mp.solutions.drawing_utils
    cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap.release(); cap=cv2.VideoCapture(0)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera unavailable')
    trials=[(mode,cmd) for mode in ('HAND','ARM','OBJECT') for cmd in COMMANDS for _ in range(2)] if use_object else [('HAND',cmd) for cmd in COMMANDS for _ in range(3)]
    if object_focus:
        if not use_object: raise ValueError('Object templates required')
        trials=[('OBJECT',cmd) for cmd in COMMANDS for _ in range(3)]
    trials += [('ANY','STILL'),('ANY','NOISE')]*2
    random.Random(42).shuffle(trials); mode_results={}; wrong=0; false_activations=0
    idx=0; correct=0; state='READY'; raw={}; start=0; last=''; counter=0; target=None; records=[]; object_direct=0
    print('[READY] Guided fresh trials | SPACE start | Q exit | no backend commands',flush=True)
    print('[INFO] Use the same movement style and camera position as calibration; expected label is NOT given to predictor.',flush=True)
    if use_object:
        for cmd in COMMANDS:
            amplitudes=[p['amplitude'] for c,n,p in bank if c==cmd and n=='Object']
            if amplitudes:
                print(f'[OBJECT_RANGE] {cmd}: calibration median={median(amplitudes):.1f}px; min gate={.45*median(amplitudes):.1f}px',flush=True)
    try:
        with api.Holistic(model_complexity=0,min_detection_confidence=.5,min_tracking_confidence=.5) as holistic:
            while True:
                ok,frame=cap.read()
                if not ok: break
                t=time.perf_counter()
                if state=='COUNTDOWN' and t>=start: state='RECORD'
                if state=='RECORD' and t>=start+seconds:
                    q=query_features(raw,seconds); pred,source,score,why=predict(q,bank)
                    mode,expected=trials[idx]; passed=pred==expected if expected in COMMANDS else pred=='REJECTED'
                    mode_results.setdefault(mode,Counter())["pass" if passed else "fail"]+=1
                    wrong+=expected in COMMANDS and pred in COMMANDS and pred!=expected
                    false_activations+=expected not in COMMANDS and pred in COMMANDS
                    object_direct+=mode=='OBJECT' and passed and source=='Object'
                    diagnostic=object_diagnostics(raw.get('Object',[]),seconds,bank) if use_object else ''
                    records.append(dict(mode=mode,expected=expected,predicted=pred,source=source,score=score,reason=why,object_diagnostic=diagnostic,channels=raw))
                    correct+=passed; idx+=1; state='DONE' if idx==len(trials) else 'READY'
                    last=f'{mode} {expected} -> {pred} | {"PASS" if passed else "FAIL"}'
                    print(f'[TRIAL {idx}/{len(trials)}] {last} | {source} | distance={score} | {why}',flush=True)
                    if use_object: print('[OBJECT_DIAG] '+diagnostic,flush=True)
                    if state=='DONE':
                        print(f'[OBJECT_DIRECT] {object_direct}/{sum(r["mode"]=="OBJECT" for r in records)}',flush=True)
                        print(f'[SUMMARY] {correct}/{len(trials)} guided trials passed',flush=True)
                        for m,counts in mode_results.items(): print(f'[MODE] {m}: {counts["pass"]}/{sum(counts.values())}',flush=True)
                        print(f'[SAFETY] wrong commands={wrong} | negative-trial activations={false_activations}',flush=True)
                frame=cv2.resize(cv2.flip(frame,1),(640,480)); rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=holistic.process(rgb)
                def xy(p): return p.x*640,p.y*480
                def valid(p): return 0<=p[0]<=640 and 0<=p[1]<=480
                def visible(p): return p.visibility>=.5 and valid(xy(p))
                def add(name,p,origin=(0,0)):
                    if state=='RECORD' and start<=t<start+seconds:
                        raw.setdefault(name,[]).append((t-start,p[0]-origin[0],p[1]-origin[1]))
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
                # Higher observation rate, low-confidence detections only for an existing nearby target.
                if use_object and counter%2==0:
                    prediction=model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),imgsz=416,conf=.25,device='cpu',verbose=False)[0]; detections=[]
                    for b in prediction.boxes:
                        if prediction.names[int(b.cls[0].item())]!='bottle': continue
                        rect=tuple(map(int,b.xyxy[0].tolist())); p=((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
                        detections.append((float(b.conf[0].item()),rect,p))
                    d=choose_bottle(detections,target,t,state=='RECORD')
                    if d is not None:
                        target=(t,d); add('Object',d[2])
                    elif target is not None and t-target[0]>.65 and state!='RECORD': target=None
                counter+=1
                if target and t-target[0]<=.65:
                    _,(x1,y1,x2,y2),_=target[1]; cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),2)
                mode,prompt=trials[idx] if idx<len(trials) else ('','COMPLETE')
                directions={'NEXT':'RIGHT','PREVIOUS':'LEFT','CONFIRM':'UP','BACK':'DOWN','STILL':'hold still','NOISE':'small irregular movement'}
                cv2.rectangle(frame,(0,0),(640,110),(22,22,22),-1)
                lines=[f'{data["profile"]} | trial {min(idx+1,len(trials))}/{len(trials)} | {state}',f'{mode} | {prompt}: {directions.get(prompt,"")}',f'{max(0,start-t):.1f}s until GO' if state=='COUNTDOWN' else f'GO: move once then hold | {max(0,start+seconds-t):.1f}s' if state=='RECORD' else 'SPACE start | Q exit',last]
                for i,line in enumerate(lines): cv2.putText(frame,line,(8,23+i*25),cv2.FONT_HERSHEY_SIMPLEX,.51,(220,240,220),1,cv2.LINE_AA)
                cv2.imshow('LifeLink Personalized DTW - LOCAL ONLY',frame)
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==32 and state=='READY': raw={}; target=None; start=time.perf_counter()+2; state='COUNTDOWN'
    finally:
        cap.release(); cv2.destroyAllWindows(); print(f'[STOPPED] {correct}/{idx} completed trials passed',flush=True)
        if records:
            path=ROOT/f'object_retest_v3_{time.time_ns()}.json'
            path.write_text(json.dumps({'profile':data['profile'],'seconds':seconds,'trials':records},indent=2),encoding='utf-8')
            print('[SAVED] '+str(path),flush=True)


def self_test():
    def pts(dx,dy): return [(i*.05,100+dx*min(1,max(0,(i-12)/30)),100+dy*min(1,max(0,(i-12)/30))) for i in range(100)]
    paths={'NEXT':(40,0),'PREVIOUS':(-40,0),'CONFIRM':(0,-40),'BACK':(0,40)}
    bank=[(c,'L Palm',prepare(pts(*p),5,'L Palm')) for c,p in paths.items()]
    for c,p in paths.items(): assert predict(query_features({'L Palm':pts(*p)},5),bank)[0]==c
    assert predict(query_features({'L Palm':pts(0,0)},5),bank)[0]=='REJECTED'
    assert predict(query_features({'L Palm':pts(2,0)},5),bank)[0]=='REJECTED'
    assert predict(query_features({'L Palm':pts(40,0)[:25]+pts(40,0)[50:]},5),bank)[0]=='REJECTED'
    strong=(.8,(0,0,20,20),(10,10)); weak=(.3,(0,0,20,20),(12,10)); far=(.8,(300,300,320,320),(310,310))
    assert choose_bottle([weak],None,0,False) is None
    assert choose_bottle([strong],None,0,False)==strong
    assert choose_bottle([weak,far],(0,strong),.2,True)==weak
    assert choose_bottle([far],(0,strong),1,True) is None
    assert choose_bottle([strong,far],None,0,True) is None
    assert 'tracking gap' in object_diagnostics(pts(40,0)[:25]+pts(40,0)[50:],5,bank)
    print('[PASS] four directions, stillness, tiny drift, tracking gap, bottle association and diagnostics')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--profile',type=Path); parser.add_argument('--live',action='store_true'); parser.add_argument('--object-focus',action='store_true'); parser.add_argument('--seconds',type=float); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--replay',type=Path); args=parser.parse_args()
    if args.self_test: self_test()
    else:
        if args.profile is None: parser.error('--profile path required')
        data=load_profile(args.profile)
        if args.replay:
            record=json.loads(args.replay.read_text(encoding='utf-8')); bank=build(data)
            passed=direct=total=wrong=false=0
            for i,r in enumerate(record['trials'],1):
                pred,source,score,why=predict(query_features(r['channels'],record['seconds']),bank)
                expected=r['expected']; ok=pred==expected if expected in COMMANDS else pred=='REJECTED'
                passed+=ok; total+=1; direct+=r['mode']=='OBJECT' and ok and source=='Object'
                wrong+=expected in COMMANDS and pred in COMMANDS and pred!=expected
                false+=expected not in COMMANDS and pred in COMMANDS
                print(f'[REPLAY {i}] {expected} -> {pred} | {source} | {"PASS" if ok else "FAIL"}')
            print(f'[REPLAY] {passed}/{total} passed | object direct={direct} | wrong={wrong} | false activations={false}')
        elif args.live:
            seconds=args.seconds or median(s['window_s'] for ss in data['samples'].values() for s in ss)
            if not 3<=seconds<=12: parser.error('seconds must be 3 to 12')
            live(data,seconds,args.object_focus)
        else: offline(data)
