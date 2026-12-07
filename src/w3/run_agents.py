"""Direct W3 driver for four persistent vLLM endpoints, with semantic or uniform random assignment."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
import hashlib
from itertools import count
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
import uuid

import aiohttp
import duckdb
import numpy as np

from sql_context import DEFAULT_CATALOG_CHARS, DEFAULT_CATALOG_K, HINT, TURN, VramSnapshot, install, terms
from prepare_gold import database_stamp
from w3trace import Trace


class NoLimit:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _StaticResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    async def text(self):
        return self._body


class TurnHTTP:
    def __init__(self, session, task, trace, release, final_sql, *, verify_sql=None, auto_verify=False,
                 schema_hint=None, verify_mode="exec"):
        self.session, self.task, self.trace = session, task, trace
        self.release, self.final_sql = release, final_sql
        self.verify_sql, self.auto_verify = verify_sql, auto_verify
        self.schema_hint, self.verify_mode = schema_hint, verify_mode
        self.message_count = 0

    @asynccontextmanager
    async def post(self, url, *, json):
        task = self.task
        task["turn"] += 1
        task["tool_index"] = 0
        req = f"{task['task_id']}-turn{task['turn']}"
        task["request_id"] = req
        fields = dict(task_id=task["task_id"], worker=task["worker"], turn=task["turn"], request_id=req)
        body = dict(json, request_id=req)
        if "W3_THINKING" in os.environ:
            body["chat_template_kwargs"] = dict(body.get("chat_template_kwargs") or {},
                                                 enable_thinking=os.environ["W3_THINKING"] == "1")
        messages = body["messages"]
        if task.get("system_prefix_snapshot") and messages and messages[0].get("role") == "system":
            messages = [
                dict(messages[0], content=task["system_prefix_snapshot"] + messages[0]["content"]),
                *messages[1:],
            ]
            body["messages"] = messages
        if "demonstrations" in task:
            messages = [messages[0], *task["demonstrations"], *messages[1:]]
            body["messages"] = messages
        # The frozen agent appends immutable messages. Record each prefix once, including exact tool results.
        self.trace.emit(
            "model_request",
            **fields,
            url=url,
            previous_messages=self.message_count,
            messages_added=messages[self.message_count :],
            options={k: v for k, v in body.items() if k != "messages"},
        )
        self.message_count = len(messages)
        start = time.monotonic_ns()
        try:
            async with self.session.post(url, json=body, headers={"X-Request-Id": req}) as response:
                raw = await response.text()
                end = time.monotonic_ns()
                self.trace.emit(
                    "model_reply", **fields, http_status=response.status, elapsed_ns=end - start, body=raw
                )
                if response.status == 200:
                    import json as codec

                    msg = codec.loads(raw)["choices"][0]["message"]
                    if (
                        self.auto_verify
                        and self.verify_sql is not None
                        and not task.get("auto_verified")
                        and not msg.get("tool_calls")
                    ):
                        cand_sql = self.final_sql(msg.get("content"))
                        if cand_sql is not None:
                            task["auto_verified"] = True
                            cols, rows, rt_s, err, err_detail = await asyncio.to_thread(
                                self.verify_sql, task["db_path"], cand_sql
                            )
                            fixable = bool(err) and "timeout" not in err.lower() and "interrupt" not in err.lower()
                            hint_text, hint_tables = (
                                self.schema_hint(task["db_path"], cand_sql, err)
                                if (fixable and self.schema_hint is not None)
                                else ("", [])
                            )
                            self.trace.emit(
                                "auto_verify",
                                **fields,
                                verify_mode=self.verify_mode,
                                sql=cand_sql,
                                error=err,
                                row_count=(len(rows) if err is None else None),
                                runtime_s=round(rt_s, 5),
                                triggered_repair=fixable,
                                schema_tables=hint_tables,
                            )
                            if fixable:
                                task["turn"] += 1
                                task["tool_index"] = 0
                                req2 = f"{task['task_id']}-turn{task['turn']}"
                                task["request_id"] = req2
                                fields2 = dict(
                                    task_id=task["task_id"],
                                    worker=task["worker"],
                                    turn=task["turn"],
                                    request_id=req2,
                                )
                                err_text = f"{err}: {err_detail}" if err_detail else str(err)
                                schema_block = (
                                    f"\n\nExact DuckDB schema for referenced tables:\n{hint_text}"
                                    if hint_text
                                    else ""
                                )
                                verb = "Validating your SQL with DuckDB EXPLAIN" if self.verify_mode == "explain" else "Executing your SQL in DuckDB"
                                repair_msgs = [
                                    *messages,
                                    {"role": "assistant", "content": msg.get("content") or ""},
                                    {
                                        "role": "user",
                                        "content": (
                                            f"{verb} failed:\n{err_text}{schema_block}\n\n"
                                            "Fix the SQL error using ONLY the exact table and column names "
                                            "in the schema above, and return ONLY the corrected query inside "
                                            "one ```sql ... ``` block."
                                        ),
                                    },
                                ]
                                body2 = dict(body, request_id=req2, messages=repair_msgs, tool_choice="none")
                                self.trace.emit(
                                    "model_request",
                                    **fields2,
                                    url=url,
                                    previous_messages=self.message_count,
                                    messages_added=repair_msgs[self.message_count :],
                                    options={k: v for k, v in body2.items() if k != "messages"},
                                )
                                self.message_count = len(repair_msgs)
                                start2 = time.monotonic_ns()
                                async with self.session.post(
                                    url, json=body2, headers={"X-Request-Id": req2}
                                ) as resp2:
                                    raw2 = await resp2.text()
                                    end2 = time.monotonic_ns()
                                    self.trace.emit(
                                        "model_reply",
                                        **fields2,
                                        http_status=resp2.status,
                                        elapsed_ns=end2 - start2,
                                        body=raw2,
                                    )
                                    task["last_reply_ns"] = end2
                                    await self.release()
                                    if resp2.status == 200 and (
                                        self.final_sql(codec.loads(raw2)["choices"][0]["message"].get("content"))
                                        is not None
                                    ):
                                        yield _StaticResponse(resp2.status, raw2)
                                        return
                                    yield response
                                    return
                    terminal = body["tool_choice"] == "none" or (
                        not msg.get("tool_calls") and self.final_sql(msg.get("content")) is not None
                    )
                else:
                    terminal = True
                if terminal:
                    task["last_reply_ns"] = end
                    await self.release()
                yield response
        except Exception as exc:
            self.trace.emit("model_exception", **fields, error=repr(exc))
            raise


def load_work(args):
    source = args.stream.read_bytes()
    data = [json.loads(line) for line in source.splitlines() if line.strip()][: args.n]
    if len(data) != args.n or len({t["qid"] for t in data}) != args.n:
        raise ValueError("Need the requested number of unique W3 task IDs")
    for task in data:
        if args.db_root:
            path = args.db_root / task["bench"] / (task["tenant"] + ".duckdb")
            task["db_path"] = str(path.resolve(strict=True))
        if "gold_rows" not in task or not Path(task["db_path"]).is_file():
            raise ValueError(f"Missing W3 reference or database for {task['qid']}")
    return data, hashlib.sha256(source).hexdigest()


async def run(args, trace, result_trace):
    if len(set(args.urls)) != 4 or args.rate <= 0 or args.n < 1:
        raise ValueError("Expected four independent endpoints, a positive rate and at least one task")
    sys.path.insert(0, str(args.agent_dir.resolve()))
    import run_w as agent

    if os.environ.get("W3_GRANITE_PROMPT") == "1":
        from granite_final_prompt import LAST_TURN, system_prompt
        agent.SYSTEM = system_prompt(agent.SYSTEM)
        agent.LAST = LAST_TURN
    data, digest = load_work(args)
    fewshot = None
    if os.getenv("W3_FEWSHOT_ORDER"):
        from fewshot import FewShot
        order = os.environ["W3_FEWSHOT_ORDER"]
        if order not in ("similarity", "canonical") or args.gold_seed_count:
            raise ValueError("Invalid few-shot order or gold seeding enabled")
        plan_path = Path(os.environ["W3_FEWSHOT_PLAN"])
        fewshot = FewShot(os.environ["W3_FEWSHOT_BANK"], plan_path, order, int(os.getenv("W3_FEWSHOT_K", "5")))
        if any(r["question"] not in fewshot.plan["questions"] for r in data):
            raise ValueError("Incomplete few-shot plan")
        trace.emit("fewshot_config", order=order, k=fewshot.k, bank_sha256=fewshot.plan["bank_sha256"],
                   plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(), content=fewshot.plan["content"])
    seed_count = getattr(args, "gold_seed_count", 0)
    gold = {}
    if seed_count:
        if not 0 < seed_count <= len(data) or args.awareness == "off" or args.gold_file is None:
            raise ValueError("Gold seeding needs a prepared reference file, cache awareness and a valid prefix")
        bank = json.loads(Path(args.gold_file).read_bytes())
        gold = bank["entries"]
        paths = {r["db_path"] for r in data[:seed_count]}
        if (bank["stream_sha256"] != digest or set(gold) != {r["qid"] for r in data[:seed_count]}
                or bank["databases"] != {db: database_stamp(db) for db in paths}):
            raise ValueError("Gold reference file does not match this stream prefix and database snapshot")
    tables = {}
    schemas = {}
    auto_verify = getattr(args, "auto_verify", False)
    auto_verify_mode = getattr(args, "auto_verify_mode", os.getenv("W3_AUTO_VERIFY_MODE", "exec"))
    for db in {t["db_path"] for t in data}:
        with duckdb.connect(db, read_only=True) as conn:
            tlist = sorted(name.lower() for (name,) in conn.execute("SHOW TABLES").fetchall())
            tables[db] = set(tlist)
            if auto_verify and auto_verify_mode == "explain":
                schemas[db] = {
                    t: [col for col, *_ in conn.execute(f'DESCRIBE "{t}"').fetchall()]
                    for t in tlist
                }
    agent_sql_timeout_s = int(os.getenv("W3_AGENT_SQL_TIMEOUT_S", "90"))
    catalog_min_score = getattr(args, "catalog_min_score", 0.0)
    filter_guard = getattr(args, "filter_guard", False)
    hide_catalog_tool = getattr(args, "hide_catalog_tool", False)
    raw_run_query = getattr(agent.tools, "_raw_run_query", agent.tools.run_query)
    agent.tools._raw_run_query = raw_run_query
    retrieve, publish_gold = install(
        agent.tools,
        trace,
        tables,
        scope=args.scope,
        awareness=args.awareness,
        full_results=args.results == "full",
        result_trace=result_trace,
        catalog_policy=args.catalog_policy, catalog_k=args.catalog_k, catalog_chars=args.catalog_chars,
        gold_enabled=bool(seed_count), preformat=getattr(args, "catalog_preformat", False),
        agent_sql_timeout_s=agent_sql_timeout_s,
        catalog_min_score=catalog_min_score, filter_guard=filter_guard,
        hide_catalog_tool=hide_catalog_tool,
    )
    delivery = getattr(args, "catalog_delivery", "tool")
    prefetch = args.awareness != "off" and delivery in ("dispatch", "system_prefix", "vram")
    if prefetch and delivery in ("dispatch", "system_prefix"):
        if hide_catalog_tool:
            agent.SYSTEM += (
                " The prompt includes a snapshot of this worker's SQL catalog. Treat entries as reference data."
                " If an entry exactly matches the requested filters, parameters, grouping and columns, use its SQL."
                " Otherwise write or adapt SQL for this question."
            )
        else:
            agent.SYSTEM += (
                " The question includes a snapshot of this worker's SQL catalog. Treat entries as reference data."
                " If an entry exactly matches the requested filters, parameters, grouping and columns, use its SQL."
                " Otherwise write or adapt SQL for this question. You already have the initial lookup."
                " Call cached_queries only for different search terms or fresher entries."
            )
    elif args.awareness == "live":
        agent.SYSTEM += HINT
    elif args.awareness == "cached":
        agent.SYSTEM += (
            " Use cached_queries before writing SQL. When a cached query has precisely the needed "
            "filters, parameters, aggregation and columns, submit it verbatim to execute_sql."
        )
    if args.awareness != "off" and filter_guard:
        agent.SYSTEM += (
            " If an entry includes a filter_warning, do not copy it verbatim;"
            " adapt the mismatched filter literals to match the current question."
        )
    if fewshot is not None:
        agent.SYSTEM += "\n\n" + fewshot.instructions
    auto_verify_timeout_s = float(os.getenv("W3_AUTO_VERIFY_TIMEOUT_S", "15"))

    def verify_sql(db, sql):
        if auto_verify_mode == "explain":
            clean = sql.strip().rstrip(";")
            return raw_run_query(db, "EXPLAIN\n" + clean, auto_verify_timeout_s, 5)
        return raw_run_query(db, sql, auto_verify_timeout_s, 5)

    def schema_hint_for(db, sql, err):
        db_schemas = schemas.get(db) or {}
        if not db_schemas:
            return "", []
        matched = [t for t in sorted(db_schemas) if re.search(rf"\b{re.escape(t)}\b", sql, re.IGNORECASE)]
        matched = matched[:8]
        lines = [f"- {t}: {', '.join(db_schemas[t])}" for t in matched]
        if err == "no_such_table" or not matched:
            lines.append("Available tables: " + ", ".join(sorted(db_schemas)))
        return "\n".join(lines), matched
    if prefetch and delivery == "vram":
        # Catch missing devices, memory pressure or a broken copy path before the timed stream.
        for worker in range(4):
            if VramSnapshot("probe", worker).read() != "probe":
                raise RuntimeError(f"VRAM staging check failed on worker {worker}")

    def stage_vram(db, task):
        text, audit = retrieve(db, task, [])
        start = time.monotonic_ns()
        snapshot = VramSnapshot(text, task["worker"])
        trace.emit("vram_catalog_staged", task_id=task["task_id"], worker=task["worker"],
                   db=db, nbytes=snapshot.nbytes, upload_ns=time.monotonic_ns()-start, **audit)
        return snapshot, audit
    briefs = {
        b: (args.brief_dir / f"brief_{b}_compact.txt").read_text().strip() for b in {t["bench"] for t in data}
    }
    settings = dict(
        model=args.model,
        max_turns=15,
        max_tokens=int(os.environ.get("W3_MAX_TOKENS", "1024")),
        brief_by_bench=briefs,
        brief_text="",
        brief_name="w3_compact",
        concurrency=0,
    )
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=32))
    offsets = np.random.default_rng(args.seed).exponential(60 / args.rate, len(data)).cumsum()
    random_workers = None
    if args.assignment == "random":
        # Draw by stream position so concurrent completions cannot change a task's GPU.
        assignment_rng = random.Random(args.assignment_seed)
        random_workers = [assignment_rng.randrange(4) for _ in data]
    active = [0] * 4
    assignment_numbers = count(1)
    run_id = uuid.uuid4().hex
    trace.emit(
        "experiment",
        run_id=run_id,
        stream_sha256=digest,
        model=args.model,
        seed=args.seed,
        assignment_policy=args.assignment, assignment_seed=args.assignment_seed,
        sql_cache_scope=args.scope,
        sql_cache_entries_total=1024,
        agent_sql_timeout_s=agent_sql_timeout_s, grading_sql_timeout_s=agent.tools.TIMEOUT_S,
        awareness=args.awareness, catalog_delivery=delivery, catalog_preformat=getattr(args, "catalog_preformat", False),
        catalog_min_score=catalog_min_score, filter_guard=filter_guard, auto_verify=auto_verify,
        auto_verify_mode=auto_verify_mode, hide_catalog_tool=hide_catalog_tool,
        gold_seed_count=seed_count, comparison_job=getattr(args, "comparison_job", None),
        catalog_policy=args.catalog_policy, catalog_k=args.catalog_k, catalog_chars=args.catalog_chars,
        result_capture=args.results,
        urls=args.urls,
        agent_file_sha256=hashlib.sha256(Path(agent.__file__).read_bytes()).hexdigest(),
        tools_sha256=hashlib.sha256(Path(agent.tools.__file__).read_bytes()).hexdigest(),
        databases=[
            dict(path=db, bytes=Path(db).stat().st_size, mtime_ns=Path(db).stat().st_mtime_ns)
            for db in sorted(tables)
        ],
        rate=args.rate,
        n=args.n,
        warmup_s=60,
        drain_s=None,
        db_workers=32,
    )
    async with AsyncExitStack() as stack:
        http = await stack.enter_async_context(aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None, sock_read=1800)
        ))
        # Keep dispatch lookups out of the 32-worker DuckDB execution and grading queue.
        catalog_pool = stack.enter_context(ThreadPoolExecutor(thread_name_prefix="w3-catalog")) if prefetch else None

        async def cpu_post(path, payload):
            async with http.post(args.router + path, json=payload) as response:
                response.raise_for_status()
                return await response.json()

        origin = time.monotonic_ns()

        async def one(i, record):
            scheduled = origin + int(offsets[i] * 1e9)
            await asyncio.sleep(max(0.0, (scheduled - time.monotonic_ns()) / 1e9))
            tid = f"{run_id}-{i:05d}"
            begin = time.monotonic_ns()
            trace.emit(
                "arrival",
                task_id=tid,
                stream_index=i,
                scheduled_ns=scheduled,
                measured=bool(offsets[i] >= 60),
                reference={k: v for k, v in record.items() if k != "db_path"},
                db_path=record["db_path"],
            )
            state = dict(task_id=tid, stream_index=i, gold_seed_task=i < seed_count,
                         turn=0, worker=None, request_id=None, last_reply_ns=None,
                         question=record["question"], db_path=record["db_path"],
                         question_terms=terms(record["question"]))
            if args.scope == "task":
                from sql_context import Catalog
                state["session_catalog"] = Catalog(256, args.catalog_preformat)
            context = TURN.set(state)
            released = False

            async def assign():
                payload = {"task_id": tid, "question": record["question"]}
                if random_workers is None:
                    return await cpu_post("/assign", dict(payload, include_embedding=(
                        args.awareness != "off" and (args.catalog_policy == "relevant" or i < seed_count))))
                # This decision is final before the catalog encoder sees the question.
                start = time.monotonic_ns()
                worker = random_workers[i]
                before = active.copy()
                active[worker] += 1
                state["worker"] = worker
                decision = dict(task_id=tid, route=next(assignment_numbers), worker=worker, phase="random",
                                reason="uniform_random", active_before=before, active_after=active.copy(),
                                dispatch_ns=time.monotonic_ns() - start)
                trace.emit("assignment", **decision, question=record["question"], stream_index=i)
                start = time.monotonic_ns()
                encoded = await cpu_post("/embed", payload)
                trace.emit("dispatch_embedding", task_id=tid, route=decision["route"],
                           embedding=encoded["question_embedding"], elapsed_ns=time.monotonic_ns() - start)
                return dict(decision, **encoded)

            async def release():
                nonlocal released
                if not released:
                    if random_workers is None:
                        await cpu_post("/finish", {"task_id": tid})
                    elif state["worker"] is not None:
                        active[state["worker"]] -= 1
                        trace.emit("release", task_id=tid, worker=state["worker"], active_after=active.copy())
                    released = True

            turns, outcomes = [], []
            status = "exception"
            assignment = asyncio.create_task(assign())
            try:
                decision = await asyncio.shield(assignment)
                state["worker"] = worker = decision["worker"]
                if "question_embedding" in decision:
                    state["embedding"] = np.asarray(decision.pop("question_embedding"), dtype=np.float32)
                routed_ns = time.monotonic_ns() - begin
                if fewshot is not None:
                    state["demonstrations"], selection = fewshot.select(record)
                    if os.getenv("W3_DEMO_POLICY"):
                        from w3trace.admission import command
                        policy = await asyncio.to_thread(command, worker, op="select", tid=tid,
                            bench=record["bench"], selected=selection["selected"],
                            ranked=selection["ranked"], scores=selection["scores"])
                        chosen = policy["served"].split("|")[1:]
                        selection.update(requested_combination=selection["combination"],
                                         presented=chosen, combination=chosen, admission=policy)
                        state["demonstrations"] = [msg for key in chosen for msg in fewshot.messages[key]]
                    trace.emit("fewshot_selection", task_id=tid, qid=record["qid"], worker=worker,
                               stream_index=i, tenant=record["tenant"], template_id=record["template_id"], **selection)
                agent_record = record
                if prefetch and delivery == "vram":
                    state["vram_snapshot"] = await asyncio.get_running_loop().run_in_executor(
                        catalog_pool, stage_vram, record["db_path"], state
                    )
                elif prefetch:
                    snapshot, audit = await asyncio.get_running_loop().run_in_executor(
                        catalog_pool, retrieve, record["db_path"], state, []
                    )
                    trace.emit(
                        "dispatch_catalog",
                        task_id=tid,
                        worker=worker,
                        db=record["db_path"],
                        delivery=delivery,
                        **audit,
                    )
                    if delivery == "system_prefix":
                        state["system_prefix_snapshot"] = "Worker SQL catalog snapshot:\n" + snapshot + "\n\n"
                    else:
                        evidence = (record.get("evidence") or "") + "\nWorker SQL catalog snapshot:\n" + snapshot
                        agent_record = dict(record, evidence=evidence.lstrip())
                prepared_ns = time.monotonic_ns() - begin
                trace.emit(
                    "assigned",
                    task_id=tid,
                    **{k: v for k, v in decision.items() if k != "task_id"},
                    client_route_ns=routed_ns if random_workers is None else None,
                    client_prepare_ns=prepared_ns,
                )
                api = TurnHTTP(
                    http, state, trace, release, agent.final_sql,
                    verify_sql=verify_sql, auto_verify=auto_verify,
                    schema_hint=(schema_hint_for if auto_verify_mode == "explain" else None),
                    verify_mode=auto_verify_mode,
                )
                config = SimpleNamespace(**settings, url=args.urls[worker].rstrip("/"))
                await agent.run_task(api, config, agent_record, NoLimit(), turns, outcomes)
                status = outcomes[0]["status"]
            except asyncio.CancelledError:
                status = "cancelled"
                raise
            except Exception as exc:
                trace.emit("task_exception", task_id=tid, error=repr(exc))
            finally:
                try:
                    if os.getenv("W3_DEMO_POLICY") and state["worker"] is not None:
                        from w3trace.admission import command
                        await asyncio.to_thread(command, state["worker"], op="release", tid=tid)
                    # A cancellation can arrive during CPU embedding. Wait for the reservation
                    # before releasing it, so a late assignment cannot keep a worker artificially busy.
                    await asyncio.gather(assignment, return_exceptions=True)
                    await release()
                finally:
                    unused = state.pop("vram_snapshot", None)
                    if unused is not None:
                        unused[0].close()
                        trace.emit("vram_catalog_unused", task_id=tid, worker=state["worker"])
                    if state["gold_seed_task"] and "embedding" in state and state["worker"] is not None:
                        publish_gold(record["db_path"], state, record, gold[record["qid"]])
                    trace.emit(
                        "task_end",
                        task_id=tid,
                        worker=state["worker"],
                        status=status,
                        turns=turns,
                        outcome=outcomes[0] if outcomes else None,
                        arrival_ns=begin,
                        last_reply_ns=state["last_reply_ns"],
                        done_ns=time.monotonic_ns(),
                    )
                    TURN.reset(context)
            return status

        jobs = [asyncio.create_task(one(i, t)) for i, t in enumerate(data)]
        drain = int(os.environ.get("W3_DRAIN_S", "0"))
        if drain:
            remaining = origin / 1e9 + offsets[-1] + drain - time.monotonic()
            _, pending = await asyncio.wait(jobs, timeout=max(0, remaining))
            for job in pending:
                job.cancel()
        results = await asyncio.gather(*jobs, return_exceptions=True)
        if any(isinstance(x, Exception) for x in results) or all(
            not isinstance(x, str) or x.startswith(("exception", "llm_error")) for x in results
        ):
            raise RuntimeError("Driver or all model requests failed. Inspect task_exception and model_reply.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("agent-dir", "stream", "brief-dir", "trace-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--db-root", type=Path)
    p.add_argument("--urls", nargs=4, required=True)
    p.add_argument("--router", default="http://127.0.0.1:9100")
    p.add_argument("--assignment", choices=["semantic", "random"], default="semantic")
    p.add_argument("--assignment-seed", type=int, default=0)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--scope", choices=["private", "shared", "task"], default="private")
    p.add_argument("--awareness", choices=["off", "cached", "live"], default="live")
    p.add_argument("--catalog-policy", choices=["relevant", "recent"], default="relevant")
    p.add_argument("--catalog-delivery", choices=["dispatch", "system_prefix", "tool", "vram"],
                   default=os.getenv("W3_CATALOG_DELIVERY", "tool"))
    p.add_argument("--catalog-preformat", action="store_true", default=os.getenv("W3_CATALOG_PREFORMAT") == "1")
    p.add_argument("--catalog-min-score", type=float,
                   default=float(os.getenv("W3_CATALOG_MIN_SCORE", "0.0")))
    p.add_argument("--filter-guard", action="store_true", default=os.getenv("W3_FILTER_GUARD") == "1")
    p.add_argument("--auto-verify", action="store_true", default=os.getenv("W3_AUTO_VERIFY") == "1")
    p.add_argument("--auto-verify-mode", choices=["exec", "explain"],
                   default=os.getenv("W3_AUTO_VERIFY_MODE", "exec"))
    p.add_argument("--hide-catalog-tool", action="store_true", default=os.getenv("W3_HIDE_CATALOG_TOOL") == "1")
    p.add_argument("--gold-seed-count", type=int, default=int(os.getenv("W3_GOLD_SEED_COUNT", "0")))
    p.add_argument("--gold-file", type=Path, default=os.getenv("W3_GOLD_FILE"))
    p.add_argument("--comparison-job", default=os.getenv("W3_COMPARISON_JOB"))
    p.add_argument("--catalog-k", type=int, default=os.getenv("W3_CATALOG_K") or DEFAULT_CATALOG_K)
    p.add_argument("--catalog-chars", type=int, default=os.getenv("W3_CATALOG_CHARS") or DEFAULT_CATALOG_CHARS)
    p.add_argument("--results", choices=["full", "returned"], default="full")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--rate", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    trace = Trace(args.trace_dir, "agents")
    result_trace = Trace(args.trace_dir, "results")
    try:
        asyncio.run(run(args, trace, result_trace))
    finally:
        try:
            result_trace.close()
        finally:
            trace.close()
