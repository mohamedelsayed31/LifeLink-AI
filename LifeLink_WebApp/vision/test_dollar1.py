"""Offline tests; never connects to LifeLink or opens a camera."""
import argparse
import json
from collections import Counter
from pathlib import Path
from dollar1 import normalize, resample, best_angle_distance, predict_dollar1, predict_hybrid
from multimodal_recognition_v3 import load_profile, build, query_features, predict


def test_geometry():
    assert len(resample([(0,0),(0,0),(1,0),(5,0)]))==64
    assert best_angle_distance(normalize([(0,0),(10,0)]),normalize([(5,10),(5,10),(25,10)]))<1e-8
    def f(dx,dy):
        return dict(shape=[(dx*i/23,dy*i/23) for i in range(24)],amplitude=100,direction=(dx,dy),duration=1)
    bank=[('NEXT','L Wrist',f(1,0)),('PREVIOUS','L Wrist',f(-1,0)),('CONFIRM','L Wrist',f(0,-1)),('BACK','L Wrist',f(0,1))]
    for c,n,q in bank:
        assert predict_dollar1({n:q},bank)[0]==c
        assert predict_hybrid({n:q},bank,predict)[0]==c
    assert predict_hybrid({'L Wrist':f(1,0)},bank,lambda q,b:('REJECTED','-',None,'guard'))[0]=='REJECTED'
    assert predict_hybrid({'L Wrist':f(1,0)},bank,lambda q,b:('BACK','L Wrist',.01,'match'))[0]=='REJECTED'
    print('[PASS] resampling, scale/translation, four directions, DTW veto, disagreement')


def report(title, trials):
    totals={key:Counter() for key in ('DTW','$1','Hybrid')}; modes={}
    for expected,query,bank,mode in trials:
        results=(predict(query,bank),predict_dollar1(query,bank),predict_hybrid(query,bank,predict))
        for (key,counts),r in zip(totals.items(),results):
            c=r[0]; counts['total']+=1; counts['correct']+=c==expected
            counts['wrong']+=c not in (expected,'REJECTED'); counts['rejected']+=expected!='REJECTED' and c=='REJECTED'
            modes.setdefault((mode,key),Counter()).update({'total':1,'correct':int(c==expected)})
    print(title)
    for k,c in totals.items(): print(k,dict(c))
    for (mode,key),c in sorted(modes.items()): print(mode,key,f'{c["correct"]}/{c["total"]}')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile',required=True); p.add_argument('--trials'); a=p.parse_args()
    test_geometry(); data=load_profile(a.profile)
    report('Leave-one-out (same participant/session)', ((cmd,query_features({n:c['points'] for n,c in s['channels'].items()},s['window_s']),build(data,(cmd,i)), 'calibration') for cmd,ss in data['samples'].items() for i,s in enumerate(ss)))
    if a.trials:
        d=json.loads(Path(a.trials).read_text(encoding='utf-8')); assert d['profile']==data['profile']; bank=build(data)
        report('Recorded guided replay',((s['expected'] if s['expected'] in ('NEXT','PREVIOUS','CONFIRM','BACK') else 'REJECTED',query_features(s['channels'],d['seconds']),bank,s['mode']) for s in d['trials']))

if __name__=='__main__': main()
