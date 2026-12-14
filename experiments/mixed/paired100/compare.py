import os
os.environ.pop('W3_TIER_CLASSIFIER', None)
from pathlib import Path
import json,statistics as stats,sys,collections
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_pool.complexity import estimate
d=Path(__file__).resolve().parent
rows=list(map(json.loads,(d/'stream.jsonl').open()))
def load(stem):
    return json.loads((d/(stem+'.json')).read_text())
q,g=load('qwen'),load('granite')
pred=load('heldout_predictions')
def summarize(data):
    t=[v['latency_s'] for v in data if v['status']=='answered']
    return dict(correct=sum(v['correct'] for v in data),answered=len(t),mean_s=stats.mean(t),median_s=stats.median(t),p95_s=float(np.percentile(t,95)),mean_turns=stats.mean(v['turns'] for v in data))
table={}
for method in ['qwen','granite','keyword','classifier','oracle']:
    picks=[]
    costs=[]
    for row in rows:
        k=row['qid']
        tier={'keyword':estimate(row['question'])[2],'classifier':pred[k]['tier'],'oracle':'qwen' if q[k]['correct'] else 'granite'}.get(method,method)
        picks.append(tier)
        costs.append((q if tier=='qwen' else g)[k])
    table[method]=dict(qwen=picks.count('qwen'),**summarize(costs))
print(json.dumps(table,indent=2))
print(collections.Counter((q[k]['correct'],g[k]['correct'],pred[k]['tier']) for k in q))
(d/'comparison.json').write_text(json.dumps(table,indent=2))
