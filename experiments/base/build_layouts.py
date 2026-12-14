"""Build prefix blocks using the actual running endpoint before opening the arrival stream."""
from array import array
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen, Request

code=Path(os.environ["W3_CODE"])
sys.path.insert(0,str(code))
from fewshot import FewShot
from w3trace.admission import command

from inputs import tasks
sys.path.insert(0, str(Path(os.environ["W3_TRACE_DIR"]) / "agent"))
import run_w as agent
from sql_context import CATALOG, HINT
prompt = agent.SYSTEM
if os.environ.get("W3_GRANITE_PROMPT") == "1":
    from granite_final_prompt import system_prompt
    prompt = system_prompt(prompt)
tools = [*agent.tools.TOOL_SPECS, CATALOG]
shots=FewShot(os.environ["W3_FEWSHOT_BANK"],os.environ["W3_FEWSHOT_PLAN"],"canonical",3)
combos=set()
samples={}
for row in tasks(os.environ["W3_STREAM"], int(os.environ["W3_N"])):
    samples.setdefault(row["bench"],dict(role="user",content=row["question"]))
    ids=shots.plan["questions"][row["question"]]["selected"][:3]
    combos.add((row["bench"],*sorted(ids)))
trie={}
layouts={}
for bench,*ids in sorted(combos):
    user = samples[bench]
    brief = (Path(os.environ["W3_DATA"]) / f"brief_{bench}_compact.txt").read_text().strip()
    text = (prompt + HINT + "\n\n" + shots.instructions).format(max_turns=15)
    system = dict(role="system", content=text + "\n\nDatabase schema:\n" + brief)
    msgs=[system]+[m for i in ids for m in shots.messages[i]]
    def tokens(last):
        data=dict(model=os.environ["W3_SERVED_MODEL"],messages=msgs+[last],tools=tools,
                  add_generation_prompt=True,chat_template_kwargs=dict(enable_thinking=os.environ["W3_THINKING"] == "1"))
        req=Request("http://127.0.0.1:9120/tokenize",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=90) as res:
            return json.load(res)["tokens"]
    live=tokens(user)
    probe=tokens(dict(role="user",content="~Prefix boundary probe"))
    common=next((i for i,(a,b) in enumerate(zip(live,probe)) if a!=b),min(len(live),len(probe)))
    assert common>16 and len(probe)-common<32
    n=common//16*16
    blocks=[]
    parent=0
    for i in range(0,n,16):
        parent=trie.setdefault((parent,tuple(live[i:i+16])),len(trie)+1)
        blocks.append(parent)
    key="|".join([bench,*ids])
    digest=hashlib.sha256(array("I",live[:n]).tobytes()).hexdigest()
    layouts[key]=dict(blocks=blocks,digest=digest)
target=Path(os.environ["W3_DEMO_LAYOUTS"])
tmp=target.with_suffix(".tmp")
tmp.write_text(json.dumps(dict(block_tokens=16,layouts=layouts)))
tmp.replace(target)
for i in range(4):
    assert command(i,op="initialize_layouts")=={"layouts":len(layouts)}
print(f"Installed {len(layouts)} layouts on four replicas.",flush=True)

