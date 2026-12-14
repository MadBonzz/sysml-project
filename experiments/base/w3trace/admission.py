"""Per-worker demonstration admission for the W3 Qwen3-8B single KV group."""
from array import array
from collections import Counter
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import socketserver
import threading

FIRST_TURN = re.compile(r"([0-9a-f]{32}-\d{5})-turn1(?:-|$)")


def socket_path(worker):
    return str(Path(os.environ["W3_DEMO_IPC"]) / f"w{worker}.sock")


def command(worker, **message):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(8)
        sock.connect(socket_path(worker))
        sock.sendall(json.dumps(message).encode() + b"\n")
        with sock.makefile("rb") as f:
            reply = json.loads(f.readline(65536))
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


class Retention:
    def __init__(self, layouts, budget, mode):
        self.layouts = layouts
        self.budget = budget
        self.mode = mode
        self.counts = Counter()
        self.resident = {}  # key -> last access in this process
        self.pending = {}  # task ID -> choice, until first completion or cancellation
        self.leases = Counter()
        self.pinned = {}  # logical prefix-block ID -> actual vLLM block
        self.clock = 0

    def blocks_for(self, keys):
        return {b for k in keys for b in self.layouts[k]["blocks"]}

    def victims(self, key):
        remaining = set(self.resident)
        if len(self.blocks_for(remaining | {key})) <= self.budget:
            return []
        removed = []
        for old in sorted(remaining, key=lambda k: (self.counts[k], self.resident[k], k)):
            if self.counts[old] >= self.counts[key]:
                break
            if self.leases[old]:
                continue
            removed.append(old)
            remaining.remove(old)
            if len(self.blocks_for(remaining | {key})) <= self.budget:
                return removed
        return None

    def select(self, tid, bench, selected, ranked, scores):
        if tid in self.pending:
            return self.pending[tid]
        desired = "|".join([bench, *sorted(selected)])
        if desired not in self.layouts or len(selected) != 3 or ranked[:3] != selected:
            raise ValueError("Missing or inconsistent three-shot token layout")
        self.clock += 1
        self.counts[desired] += 1
        chosen, gap = desired, 0.0
        if (self.mode == "substitute" and desired not in self.resident
                and self.victims(desired) is None):
            values = dict(zip(ranked, scores, strict=True))
            want = set(selected)
            candidates = []
            for alt in self.resident:
                schema, *ids = alt.split("|")
                other = set(ids)
                if schema != bench or len(want & other) != 2:
                    continue
                lost, = want - other
                added, = other - want
                loss = (values[lost]-values[added])/3
                if 0 <= loss <= 0.02:
                    candidates.append((loss, -self.counts[alt], alt))
            if candidates:
                gap, _, chosen = min(candidates)
        protected = chosen in self.resident
        if protected:
            self.resident[chosen] = self.clock
            self.leases[chosen] += 1
        result = dict(desired=desired, served=chosen, protected=protected, gap=gap,
                      count=self.counts[desired], resident_count=len(self.resident),
                      blocks=len(self.layouts[chosen]["blocks"]))
        self.pending[tid] = result
        return result

    def release(self, tid):
        info = self.pending.pop(tid, None)
        if info and info["protected"]:
            self.leases[info["served"]] -= 1
        return info

    def finish(self, tid, request, manager, emit):
        info = self.release(tid)
        if not info:
            return
        key = info["served"]
        layout = self.layouts[key]
        logical = layout["blocks"]
        n = len(logical) * 16
        tokens = request.prompt_token_ids
        if not tokens or hashlib.sha256(array("I", tokens[:n]).tobytes()).hexdigest() != layout["digest"]:
            raise RuntimeError("Rendered prefix differs from the admission layout")
        if key in self.resident or request.num_computed_tokens < n:
            return
        evict = self.victims(key)
        if evict is None:
            return
        physical, = manager.get_blocks(request.request_id).blocks
        if len(physical) < len(logical):
            return
        pool = manager.block_pool
        blocks = physical[:len(logical)]
        if any(b.is_null or b.block_hash is None for b in blocks):
            return
        # Check shared chains before changing physical references.
        for i,b in zip(logical,blocks):
            if i in self.pinned and self.pinned[i].block_hash != b.block_hash:
                raise RuntimeError("KV hash mismatch for a shared demonstration block")
        for k in evict:
            del self.resident[k]
        self.clock += 1
        self.resident[key] = self.clock
        keep = self.blocks_for(self.resident)
        drop = [self.pinned.pop(i) for i in sorted(set(self.pinned)-keep, reverse=True)]
        pool.free_blocks(drop)
        acquire = []
        for i,b in zip(logical,blocks):
            if i not in self.pinned:
                self.pinned[i] = b
                acquire.append(b)
        pool.touch(acquire)
        assert len(self.pinned) <= self.budget
        emit("demo_admission", task_id=tid, admitted=key, evicted=evict, demand=self.counts[key],
             pinned=len(self.pinned), acquired=len(acquire), released=len(drop), budget=self.budget)


def install(scheduler, emit):
    if getattr(scheduler, "_w3_demo_policy", False):
        return
    initialize, finish = scheduler.__init__, scheduler._free_request
    @wraps(initialize)
    def start(engine, *args, **kwargs):
        initialize(engine, *args, **kwargs)
        manifest = json.loads(Path(os.environ["W3_DEMO_LAYOUTS"]).read_bytes())
        group, = engine.kv_cache_config.kv_cache_groups
        if group.kv_cache_spec.block_size != 16 or manifest["block_tokens"] != 16:
            raise RuntimeError("The archived layout requires 16-token KV blocks")
        pool = engine.kv_cache_manager.block_pool
        mode = os.environ["W3_DEMO_POLICY"]
        if mode not in ("admission","substitute"):
            raise ValueError(mode)
        state = Retention(manifest["layouts"], int((pool.num_gpu_blocks-1)*0.20), mode)
        lock = threading.Lock()
        engine._demo_state, engine._demo_lock = state, lock

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    msg = json.loads(self.rfile.readline(65536))
                    op = msg.pop("op")
                    with lock:
                        if op == "status":
                            reply = dict(policy=mode, layouts=len(state.layouts), budget=state.budget,
                                         gap=0.02, worker=int(os.environ["W3_WORKER"]))
                        elif op == "initialize_layouts":
                            if state.counts or state.pending or state.resident:
                                raise ValueError("Cannot replace layouts after admission has started")
                            state.layouts = json.loads(Path(os.environ["W3_DEMO_LAYOUTS"]).read_bytes())["layouts"]
                            reply = {"layouts": len(state.layouts)}
                        elif op == "select":
                            reply = state.select(**msg)
                        elif op == "release":
                            state.release(msg["tid"])
                            reply = {}
                        else:
                            raise ValueError(op)
                except Exception as exc:
                    reply = {"error": repr(exc)}
                self.wfile.write(json.dumps(reply).encode()+b"\n")

        path = socket_path(os.environ["W3_WORKER"])
        server = socketserver.UnixStreamServer(path, Handler)
        os.chmod(path, 0o600)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        engine._demo_server = server
        emit("demo_policy_config", mode=mode, budget_blocks=state.budget, block_tokens=16, gap=.02)

    @wraps(finish)
    def on_finish(engine, request, *args, **kwargs):
        match = FIRST_TURN.search(request.request_id)
        if match:
            with engine._demo_lock:
                engine._demo_state.finish(match.group(1),request,engine.kv_cache_manager,emit)
        return finish(engine,request,*args,**kwargs)
    scheduler.__init__, scheduler._free_request = start,on_finish
    scheduler._w3_demo_policy = True
