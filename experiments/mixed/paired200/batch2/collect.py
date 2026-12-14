import json,collections,sys
from pathlib import Path
root=Path.cwd()
for arm, job in [('qwen','63096664'),('granite','63096663')]:
    d=next((root.parent/'traces').glob(job+'-paired*'),None)
    if not d: continue
    tasks={}
    results={}
    for file in d.glob('agents-*.jsonl'):
        for line in file.open('rb'):
            if not line.endswith(b'\n'):continue
            if b'"event":"arrival"' in line[:180]:
                e=json.loads(line)
                tasks[e['task_id']]=e['reference']['qid']
            if b'"event":"task_end"' in line[:180]:
                e=json.loads(line)
                result=e.get('outcome') or {}
                answered=e['status']=='answered'
                results[tasks[e['task_id']]]=dict(status=e['status'],correct=answered and bool(result.get('correct')),
                    latency_s=(e['last_reply_ns']-e['arrival_ns'])/1e9 if answered else None,
                    turns=len(e['turns']),error=result.get('pred_error'),sql=result.get('pred_sql'))
    print(arm,len(tasks),len(results),sum(x['correct'] for x in results.values()),collections.Counter(x['status'] for x in results.values()))
    if arm == "qwen" and len(results) == 100:
        Path("qwen-original.json").write_text(json.dumps(results,indent=2))
        retry = [json.loads(line) for line in next(Path("retry-one").glob("agents-*.jsonl")).open() if '"event":"task_end"' in line]
        assert len(retry)==1 and retry[0]["status"]=="answered"
        e=retry[0]
        outcome=e["outcome"]
        key=json.loads(Path("retry-one.jsonl").read_text())["qid"]
        assert results[key]["status"]=="exception"
        results[key]=dict(status="answered", correct=bool(outcome["correct"]), latency_s=(e["last_reply_ns"]-e["arrival_ns"])/1e9,
                          turns=len(e["turns"]),error=outcome.get("pred_error"),sql=outcome.get("pred_sql"),retry=True)
    if len(results)==100:
        Path(arm+'.json').write_text(json.dumps(results,indent=2))
    if arm=='qwen' and len(tasks)==100:
        vectors={}
        for file in d.glob('router-*.jsonl'):
            for line in file.open('rb'):
                if b'"event":"assignment"' in line[:180] and line.endswith(b'\n'):
                    e=json.loads(line)
                    if e['task_id'] not in tasks: continue
                    vectors[tasks[e['task_id']]]=e['embedding']
        print('vectors',len(vectors))
        if len(vectors)==100:Path('vectors.json').write_text(json.dumps(vectors))
