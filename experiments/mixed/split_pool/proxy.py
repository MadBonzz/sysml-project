"""Loopback gateway for split serving and the mixed-model comparison."""
import asyncio
import json
import os
from pathlib import Path
import time
import uuid
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

MODE = os.environ["W3_POOL"]
Q = "Qwen/Qwen3-8B"
G = "ibm-granite/granite-4.2-8b"
active = [0]*4
out = Path(os.environ["W3_TRACE_DIR"])
trace = (out/"pool.jsonl").open("a",buffering=1)

def log(**fields):
    trace.write(json.dumps(dict(ts_ns=time.time_ns(),**fields))+"\n")

async def forward(request):
    agent = int(request.match_info["agent"])
    if agent not in range(4):
        raise web.HTTPBadRequest()
    body = await request.json()
    rid = body.get("request_id") or uuid.uuid4().hex
    body["request_id"] = rid
    body["cache_salt"] = rid.split("-turn")[0]
    session = request.app["http"]
    async def post(worker,payload):
        async with session.post(f"http://127.0.0.1:{9120+worker}/v1/chat/completions",json=payload) as resp:
            reply = await resp.json()
            if resp.status != 200:
                raise RuntimeError(f"backend {worker} HTTP {resp.status}: {str(reply)[:350]}")
            return reply
    before = time.monotonic()
    try:
        if MODE=="mixed":
            body["model"] = G if agent>=2 else Q
            if agent>=2:
                from granite_final_prompt import system_prompt,LAST_TURN
                messages = body["messages"]
                if messages[0]["role"] == "system":
                    messages[0]["content"] = system_prompt(messages[0]["content"])
                if body.get("tool_choice")=="none" and messages[-1]["role"]=="user":
                    messages[-1]["content"] = LAST_TURN
            answer = await post(agent,body)
            log(event="turn",rid=rid,agent=agent,model=body["model"],elapsed_s=time.monotonic()-before)
        else:
            pre=agent%2
            active[pre]+=1
            try:
                first = await post(pre,dict(body,max_tokens=1,request_id=rid+"-prefill",
                    kv_transfer_params={"do_remote_decode":True,"do_remote_prefill":False}))
            finally:
                active[pre]-=1
            params=first.get("kv_transfer_params") or {}
            if not params.get("remote_block_ids") or not params.get("do_remote_prefill"):
                raise RuntimeError("prefill did not return a transferable KV lease")
            dec=min((2,3),key=lambda i:(active[i],i!=(2+agent%2)))
            pre_end=time.monotonic()
            log(event="handoff",rid=rid,agent=agent,prefill=pre,decode=dec,
                prefill_s=pre_end-before,tokens_offered=params.get("remote_num_tokens"),active=active.copy())
            active[dec]+=1
            try:
                answer=await post(dec,dict(body,kv_transfer_params=params))
            finally:
                active[dec]-=1
            log(event="decoded",rid=rid,decode=dec,decode_stage_s=time.monotonic()-pre_end,
                elapsed_s=time.monotonic()-before)
        return web.json_response(answer)
    except Exception as exc:
        log(event="failure",rid=rid,error=repr(exc))
        raise web.HTTPBadGateway(text=str(exc))

async def lifecycle(app):
    async with ClientSession(timeout=ClientTimeout(total=None,sock_read=1800),connector=TCPConnector(limit=0)) as http:
        app["http"]=http
        async def sample():
            with (out/"physical-metrics.jsonl").open("a",buffering=1) as f:
                while True:
                    for worker in range(4):
                        try:
                            async with http.get(f"http://127.0.0.1:{9120+worker}/metrics",timeout=4) as response:
                                lines=(await response.text()).splitlines()
                            selected=[line for line in lines if line.startswith("vllm:") and
                                      any(k in line for k in ("num_requests_running","num_requests_waiting",
                                          "kv_cache_usage","nixl_","prompt_tokens_total","generation_tokens_total",
                                          "request_queue_time_seconds_sum","request_prefill_time_seconds_sum",
                                          "request_decode_time_seconds_sum"))]
                            if selected:
                                f.write(json.dumps(dict(ts_ns=time.time_ns(),worker=worker,metrics=selected))+"\n")
                        except (OSError, asyncio.TimeoutError):
                            pass
                    await asyncio.sleep(5)
        sampler=asyncio.create_task(sample())
        try:
            yield
        finally:
            sampler.cancel()
            await asyncio.gather(sampler,return_exceptions=True)

app=web.Application(client_max_size=8*1024*1024)
app.cleanup_ctx.append(lifecycle)
app.router.add_post("/{agent}/v1/chat/completions",forward)
web.run_app(app,host="127.0.0.1",port=9110,access_log=None)

