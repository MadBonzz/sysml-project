import sys,os,json,random,collections
from pathlib import Path
root=Path(os.environ['SCRATCH'])/'w3-router'
sys.path.insert(0,str(root/'dbkv/harness/w3'))
import build_w3 as w
shared=Path('/global/cfs/cdirs/m4999/team19')
templates={t['id']:t for t in w.load_pool(verbose=False)[0]}
def read(path):
    return [json.loads(x) for x in path.open()]
def key(s):
    return ' '.join(s.lower().split())
discard=set()
questions=set()
params=set()
def add(r):
    discard.add(key(r['gold_sql']))
    questions.add(key(r['question']))
    params.add((r['template_id'],json.dumps(r['params'],sort_keys=True)))
old=root/'repeat-20261202'
for path in [shared/'ap2568/dbkv-data/w3/streams/w3_mix_s0.jsonl',old/'teacher_private.jsonl',old/'w3_repeat2.jsonl',old/'w3_repeat8.jsonl',*sorted((shared/'shared/w3-router-pilot-1k/runs-20261206/workloads').glob('w3_repeat?.jsonl'))]:
    for record in read(path):
        add(record)
for previous in read(Path('/pscratch/sd/s/sj945/w3-router/paired100.44uQLs/stream.jsonl')): add(previous)
rng=random.Random(121227)
pool=collections.defaultdict(list)
for path in [shared/'ap2568/dbkv-data/w3/bank/bank.jsonl',*sorted(old.glob('bank-*.jsonl'))]:
    for r in read(path):
        if key(r['gold_sql']) not in discard and (r['template_id'],json.dumps(r['params'],sort_keys=True)) not in params:
            pool[r['tenant']].append(r)
print('unused', {k:len(v) for k,v in pool.items()},flush=True)
out=[]
for tenant,goal in [('tpcds_sf10',50),('tpch_sf10',25),('tpch_sf100',25)]:
    rows=pool[tenant]
    rng.shuffle(rows)
    counts=collections.Counter()
    while rows and sum(counts.values())<goal:
        idx=min(range(len(rows)),key=lambda i:counts[rows[i]['template_id']])
        r=rows.pop(idx)
        tid=r['template_id']
        if key(r['gold_sql']) in discard: continue
        t=templates[tid]
        ph=rng.randrange(len(t['phrasings']))
        question,sql=w.T.render(t,r['params'],ph)
        if sql!=r['gold_sql'] or key(question) in questions: continue
        a={k:r[k] for k in ['bench','tenant','template_id','gold_sql','params','gold_rows','instance','complexity']}
        a.update(question=question,db_path=w.TENANTS[tenant],evidence='',phrasing_id=ph,gold_runtime_s=r['runtime_s'],gold_ncols=r['ncols'])
        add(a)
        counts[tid]+=1
        out.append(a)
    print(tenant,sum(counts.values()),len(counts))
assert len(out)==100
rng.shuffle(out)
seen=set()
with open('stream.jsonl','w') as f:
    for i,r in enumerate(out):
        r.update(qid=f'paired200-{i:03d}',pos=i,is_repeat=r['template_id'] in seen,is_instance_repeat=False)
        seen.add(r['template_id'])
        print(json.dumps(r),file=f)
print('families',len(seen))
