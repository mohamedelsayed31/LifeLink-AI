"""LifeLink offline DTW vs guarded DollarPy candidate + agreement veto.
No camera, network, profile modifications or backend commands.
DollarPy is evaluated in shadow mode only; DTW remains unchanged.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter, time_ns

from multimodal_recognition_v3 import COMMANDS, AXES, build, load_profile, predict, query_features


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def dollar_candidate(query, bank, api):
    Point, Template, Recognizer = api
    groups = defaultdict(list)
    for cmd, name, f in bank:
        groups[cmd, name].append(f)
    eligible = defaultdict(list)
    for (cmd, name), templates in groups.items():
        if name not in query:
            continue
        q = query[name]
        if dot(q['direction'], AXES[cmd]) < .78:
            continue
        if not .45 <= q['amplitude']/median(f['amplitude'] for f in templates) <= 2.3:
            continue
        for f in templates:
            if dot(q['direction'], f['direction']) >= .75:
                eligible[name].append((cmd,f))
    # DollarPy's own point-cloud score is not a calibrated confidence.
    # Keep original direction/size/tracking guards; no tuned DollarPy cutoff.
    best = ('REJECTED', '-', None)
    def points(shape):
        return [Point(float(x),float(y),1) for x,y in shape]
    for name, candidates in eligible.items():
        templates = [Template(cmd, points(f['shape'])) for cmd,f in candidates]
        result = Recognizer(templates).recognize(points(query[name]['shape']))
        if not result or len(result)<2 or result[0] not in COMMANDS:
            continue
        score = float(result[1])
        if math.isfinite(score) and (best[2] is None or score > best[2]):
            best = (result[0],name,score)
    return best


def evaluate(expected, mode, raw, window, bank, api):
    query = query_features(raw, window)
    start = perf_counter()
    dtw, src, distance, why = predict(query, bank)
    dtw_ms = (perf_counter()-start)*1000
    row = dict(expected=expected,mode=mode,dtw=dtw,dtw_source=src,dtw_distance=distance,dtw_reason=why,dtw_ms=dtw_ms)
    if api is not None:
        start = perf_counter()
        cand, src2, score = dollar_candidate(query,bank,api)
        row.update(dollar_candidate=cand,dollar_source=src2,dollar_score=score,dollar_ms=(perf_counter()-start)*1000,
                   agreement_veto=dtw if dtw in COMMANDS and dtw==cand else 'REJECTED')
    return row


def summarize(title, rows):
    print('\n['+title+'] trials='+str(len(rows)))
    output = {}
    for field in ('dtw','dollar_candidate','agreement_veto'):
        if not rows or field not in rows[0]: continue
        totals = Counter()
        for r in rows:
            exp = r['expected'] if r['expected'] in COMMANDS else 'REJECTED'
            pred = r[field]
            totals['correct'] += pred==exp
            totals['wrong_command'] += exp in COMMANDS and pred in COMMANDS and pred!=exp
            totals['missed_command'] += exp in COMMANDS and pred=='REJECTED'
            totals['false_activation'] += exp=='REJECTED' and pred in COMMANDS
        output[field] = dict(totals)
        print(f'{field:20} {totals["correct"]}/{len(rows)} correct | wrong={totals["wrong_command"]} | missed={totals["missed_command"]} | false={totals["false_activation"]}')
        for mode in sorted({r['mode'] for r in rows}):
            subset=[r for r in rows if r['mode']==mode]
            n=sum(r[field]==(r['expected'] if r['expected'] in COMMANDS else 'REJECTED') for r in subset)
            print(f'  {mode}: {n}/{len(subset)}')
    for key in ('dtw_ms','dollar_ms'):
        if rows and key in rows[0]: print(f'{key}: mean={sum(r[key] for r in rows)/len(rows):.2f} ms (offline classification only)')
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',required=True)
    p.add_argument('--trials',help='Optional labelled guided-test JSON from the same profile')
    p.add_argument('--dtw-only',action='store_true',help='Validate the unchanged baseline without DollarPy')
    a=p.parse_args()
    api=None
    if not a.dtw_only:
        try:
            from dollarpy import Point, Template, Recognizer
        except ImportError:
            p.error('DollarPy missing: run with the original .venv Python (not .venv_yolo).')
        api=(Point,Template,Recognizer)
    data=load_profile(a.profile)
    print('[READY] '+data['profile']+' | OFFLINE ONLY | no backend commands')
    loo=[]
    for cmd in COMMANDS:
        for i,s in enumerate(data['samples'][cmd]):
            mode=str(s.get('mode',s.get('calibration_mode','CALIBRATION')))
            row=evaluate(cmd,mode,{n:c['points'] for n,c in s['channels'].items()},s['window_s'],build(data,(cmd,i)),api)
            row['sample']=i+1; loo.append(row)
            print(f'[LOO] {cmd} {i+1} | DTW={row["dtw"]} | DollarPy={row.get("dollar_candidate","not run")} | veto={row.get("agreement_veto","not run")}',flush=True)
    report={'profile':data['profile'],'loo':loo,'loo_summary':summarize('LOO SAME SESSION',loo)}
    if a.trials:
        d=json.loads(Path(a.trials).read_text(encoding='utf-8'))
        if d.get('profile')!=data['profile']: p.error('Trial/profile name mismatch')
        bank=build(data); guided=[]
        for i,r in enumerate(d['trials']):
            row=evaluate(r['expected'],r['mode'],r['channels'],d['seconds'],bank,api)
            row['trial']=i+1; guided.append(row)
            print(f'[REPLAY] {i+1} {r["mode"]} {r["expected"]} | DTW={row["dtw"]} | DollarPy={row.get("dollar_candidate","not run")} | veto={row.get("agreement_veto","not run")}',flush=True)
        report.update(guided=guided,guided_summary=summarize('LABELLED GUIDED REPLAY',guided))
    print('[NOTE] DollarPy candidate has no calibrated score cutoff; agreement veto never overrides a DTW rejection.')
    print('[NOTE] Same-session LOO and replay are not clinical or continuous accuracy.')
    out=Path.cwd()/f'gesture_benchmark_{time_ns()}.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('[SAVED]',out)

if __name__=='__main__':
    main()
