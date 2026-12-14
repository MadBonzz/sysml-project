"""Four independent synthetic requests must succeed before the measured stream."""
import json
import os
from pathlib import Path
import time
import urllib.request

root=Path(os.environ["W3_TRACE_DIR"])
def read(url,data=None):
    req=urllib.request.Request(url,data=json.dumps(data).encode() if data else None,
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=240) as response:
        return response.read()

for i in range(4):
    question=f"A small inventory has 19 items and receives 23 items. What is the total? Answer with the number. Test number {i}."
    body=dict(model="Qwen/Qwen3-8B",messages=[dict(role="user",content=question)],temperature=0,
              max_tokens=1024,chat_template_kwargs=dict(enable_thinking=True))
    result=json.loads(read(f"http://127.0.0.1:9110/{i}/v1/chat/completions",body))
    msg=result["choices"][0]["message"]
    assert "42" in (msg.get("content") or "") and (msg.get("reasoning") or msg.get("reasoning_content")),result
    if os.environ["W3_POOL"] == "mixed":
        from w3trace.admission import command
        state = command(i, op="status")
        marker = root / f"suffix-w{i}.ready"
        if not marker.is_file() or marker.read_text() != "24":
            raise RuntimeError(f"Worker {i} did not run the suffix proposer")
        if (state["worker"] != i or state["policy"] != "substitute" or state["gap"] != .02
                or state["budget"] < 1 or state["layouts"] < 1):
            raise RuntimeError(f"Worker {i} failed admission checks: {state}")
        print(f"Worker {i} verified 24-token suffix, frequency admission and substitution {state}",flush=True)
if os.environ["W3_POOL"]=="pd22":
    def transferred(i):
        metrics=read(f"http://127.0.0.1:{9120+i}/metrics").decode().splitlines()
        return sum(float(line.split()[-1]) for line in metrics if line.startswith("vllm:nixl_bytes_transferred_sum"))
    for _ in range(20):
        totals=[transferred(i) for i in (2,3)]
        if all(totals):
            break
        time.sleep(1)
    assert all(totals),f"Smoke requests returned but actual KV transfer unverified: {totals}"
    (root/"transfer-smoke.json").write_text(json.dumps(totals))
print("Four end-to-end reasoning checks passed",flush=True)

