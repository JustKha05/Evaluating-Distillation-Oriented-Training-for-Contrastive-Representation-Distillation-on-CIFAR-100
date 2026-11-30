"""Compare independent K16384/K4096 runs of the same seed and source."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.full_independent import read,summarize,verified_snapshot


def compare(a,b):
    roots=[Path(a),Path(b)];metas=[read(p/'run.json') for p in roots]
    recipes=[];hist=[];configs=[];results=[]
    for p,m in zip(roots,metas):
        spec=dict(m['spec']);v=spec.pop('variants')[0];recipes.append(dict(spec=spec,identity=m['identity'],environment=m['environment'],split=m['split_sha256']))
        _,_,c,h=verified_snapshot(p/v['name']);hist.append(h);configs.append(c);results.append(summarize(p))
    if recipes[0]!=recipes[1]:raise ValueError('Seed/GPU/software/source/split mismatch')
    if [r['variant']['K'] for r in results]!=[16384,4096]:raise ValueError('Expected baseline K16384 then K4096')
    if any(r['debug'] or r['status']!='complete' or not r['test_metrics'] for r in results):raise ValueError('Need real completed final240 test results')
    if configs[0]['initial_state_sha256']!=configs[1]['initial_state_sha256'] or [r['positive_order_sha256'] for r in hist[0]]!=[r['positive_order_sha256'] for r in hist[1]]:raise ValueError('Initialization/order mismatch')
    return dict(seed=results[0]['seed'],matched=True,runs=results,delta_top1_pp=results[1]['test_metrics']['top1']-results[0]['test_metrics']['top1'],allocated_reduction=1-results[1]['tail_allocated_bytes']/results[0]['tail_allocated_bytes'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);a=p.parse_args()
    print(json.dumps(compare(a.baseline,a.candidate),indent=2))
