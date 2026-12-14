"""CPU-only checks of the live agent path, cache concurrency, and token trace hooks."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch
import unittest

try:
    import duckdb
    import numpy as np
    from aiohttp import web
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("Run in the W3 agent environment")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "base"))
from analyze_trace import analyze, events
from router import Router, make_server
from run_agents import run
from prepare_gold import prepare
from sql_context import DEFAULT_CATALOG_CHARS, DEFAULT_CATALOG_K, Catalog, TURN, install, terms
from w3trace import Trace
from w3trace.engine import instrument


def state(task, worker):
    return dict(task_id=task, request_id=task + "-turn1", worker=worker, tool_index=0)


class TraceTests(unittest.TestCase):
    def test_default_tool_returns_ten_ranked_complete_statements(self):
        catalog = Catalog()
        statements = []
        for i in range(12):
            sql = f"SELECT {i} /* {'long sql ' * 215}*/"
            statements.append(sql)
            cosine = 1.0 - i / 20
            source = dict(task_id=str(i), embedding=np.array([cosine, np.sqrt(1.0 - cosine**2)]))
            key = ("tenant", sql, 40)
            _, entry = catalog.reserve(key, str(i), True, source)
            catalog.publish(key, entry, (["column"], [], 0, None, None), 1)
        text, audit = catalog.retrieve("tenant", dict(task_id="reader", embedding=np.array([1., 0.])), [])
        self.assertEqual([row["sql"] for row in json.loads(text)], statements[:10])
        self.assertEqual(audit["skipped_for_budget"], [])
        self.assertGreater(len(text), 16384)

    def test_preformatted_catalog_matches_tool_output(self):
        original, optimized = Catalog(), Catalog(preformat=True)
        key = ("db", "SELECT 'é' AS value", 40)
        reader = dict(task_id="reader", embedding=np.ones(2))
        for cat in (original, optimized):
            cat.reserve(key,"source",True,dict(task_id="writer",embedding=np.ones(2)))
        for status in ("RUNNING","CACHED"):
            if status == "CACHED":
                for cat in (original, optimized):
                    cat.publish(key,cat.running[key],(["value"],[],0,None,None),2)
            for budget in (8,1024):
                expected, audit = original.retrieve("db",reader,["value"],max_chars=budget)
                with patch("sql_context.json.dumps", side_effect=AssertionError("serialized during lookup")):
                    actual, opt = optimized.retrieve("db",reader,["value"],max_chars=budget)
                self.assertEqual(expected, actual)
                self.assertEqual(audit["selected"],opt["selected"])
                self.assertEqual(audit["skipped_for_budget"],opt["skipped_for_budget"])

    def test_catalog_relevance_budget_scope_and_eviction(self):
        cat = Catalog(4)
        question = dict(task_id="buyer", embedding=np.array([1., 0.]), question_terms=terms("sales in 2023"))

        def put(db, sql, source, v, ready=True):
            key = (db, sql, 200)
            task = dict(task_id=source, embedding=np.array(v))
            _, entry = cat.reserve(key, source, True, task)
            if ready:
                cat.publish(key, entry, (["value"], [], 0., None, None), 10)
            return key, entry

        old = "SELECT SUM(sales) FROM stores WHERE year = 2023"
        put("a", old, "old", [1., 0.])
        put("a", "SELECT SUM(sales) FROM stores WHERE year = 2024", "near", [1., 0.])
        live_key, ongoing = put("a", "SELECT COUNT(orders) FROM orders", "live", [0., 1.], ready=False)
        put("b", old, "other-db", [1., 0.])
        for policy, expected in (("relevant", "old"), ("recent", "live")):
            payload, audit = cat.retrieve("a", question, [], policy=policy, k=1)
            self.assertEqual(audit["selected"][0]["source"], expected)
            self.assertEqual(set(audit["candidate_sources"]), {"old", "near", "live"})
            if policy == "relevant":
                self.assertEqual(json.loads(payload)[0]["sql"], old)
        _, audit = cat.retrieve("a", question, ["2024"], k=1, live=False)
        self.assertEqual(audit["selected"][0]["source"], "near")
        self.assertNotIn("live", audit["candidate_sources"])
        _, audit = cat.retrieve("a", dict(question, task_id="old"), [])
        self.assertNotIn("old", audit["candidate_sources"])
        long_sql = "SELECT SUM(sales) FROM stores WHERE year = 2023 /*" + "x"*2048 + "*/"
        put("a", long_sql, "long", [1., 0.])
        text, audit = cat.retrieve("a", question, [], k=4, max_chars=200)
        self.assertLessEqual(len(text), 200)
        self.assertIn("long", audit["skipped_for_budget"])
        self.assertTrue(all(item["sql"] in (old, live_key[1], "SELECT SUM(sales) FROM stores WHERE year = 2024")
                            for item in json.loads(text)))
        cat.fail(live_key, ongoing, ValueError("failed"))
        put("a", "SELECT COUNT(*) FROM items", "new", [0., 1.])
        _, audit = cat.retrieve("a", question, [])
        self.assertNotIn("old", audit["candidate_sources"])
        self.assertNotIn("live", audit["candidate_sources"])

    def setUp(self):
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        self.tmp = Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
        self.db = str(self.tmp / "test.duckdb")
        with duckdb.connect(self.db) as c:
            c.execute("CREATE TABLE items AS SELECT range AS id FROM range(600)")
        self.trace = Trace(self.tmp, "agents")
        self.resources.callback(self.trace.close)

    def test_running_completed_and_private_isolation(self):
        spec = importlib.util.spec_from_file_location("fixture_tools", AGENT / "tools_duckdb.py")
        tools = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools)
        connect = tools.connect
        entered, allow = threading.Event(), threading.Event()

        def blocking(db):
            if TURN.get()["task_id"] == "leader":
                entered.set()
                if not allow.wait(10):
                    raise RuntimeError("fixture timeout")
            return connect(db)

        tools.connect = blocking
        install(tools, self.trace, {self.db: {"items"}})
        sql = "select id from items order by id"

        def call(task, worker, name):
            ctx = TURN.set(state(task, worker))
            try:
                statement = sql if task == "leader" else "SELECT id\nFROM items /* same rows */ ORDER BY id;"
                return tools.call(self.db, name, {"sql": statement} if name == "execute_sql" else {})[0]
            finally:
                TURN.reset(ctx)

        joined = threading.Event()
        emit = self.trace.emit

        def observe(event, **fields):
            emit(event, **fields)
            if event == "sql_lookup" and fields["outcome"] == "coalesced":
                joined.set()

        with patch.object(self.trace, "emit", observe), ThreadPoolExecutor(3) as pool:
            leader = pool.submit(call, "leader", 0, "execute_sql")
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(json.loads(call("view", 0, "cached_queries"))[0]["status"], "RUNNING")
                self.assertIn("no matching", call("private", 1, "cached_queries"))
                follower = pool.submit(call, "follower", 0, "execute_sql")
                self.assertTrue(joined.wait(5))
            finally:
                allow.set()
            self.assertEqual(leader.result(), follower.result())
            self.assertEqual(call("later", 0, "execute_sql"), leader.result())
        catalog = json.loads(call("view", 0, "cached_queries"))[0]
        self.assertEqual((catalog["row_count"], catalog["columns"]), (600, ["id"]))
        self.trace.close()
        records = list(events(self.trace.path))
        lookups = [e for e in records if e["event"] == "sql_lookup"]
        self.assertEqual([e["outcome"] for e in lookups], ["miss", "coalesced", "hit"])
        self.assertEqual([e["matched_different_sql"] for e in lookups], [False, True, True])
        self.assertEqual(catalog["sql"], sql)
        self.assertEqual(len({e["source"] for e in lookups}), 1)
        self.assertEqual(sum(len(e["rows"]) for e in records if e["event"] == "sql_rows"), 600)
        self.assertEqual(sum(e["event"] == "sql_end" for e in records), 1)

    def test_gold_cache_lifecycle(self):
        spec = importlib.util.spec_from_file_location("seed_tools", AGENT / "tools_duckdb.py")
        tools = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools)
        retrieve, seed = install(tools, self.trace, {self.db: {"items"}}, gold_enabled=True)
        first = dict(state("first", 0), stream_index=0, gold_seed_task=True, embedding=np.ones(2))
        later = dict(state("later", 0), stream_index=100, embedding=np.ones(2))
        ordinary = "SELECT count(*) FROM items"
        gold_sql = "WITH totals AS (SELECT count(*) AS n FROM items) SELECT n FROM totals"
        def execute(task, sql):
            ctx = TURN.set(task)
            try:
                return tools.call(self.db, "execute_sql", {"sql":sql})
            finally:
                TURN.reset(ctx)
        execute(first, ordinary)
        self.assertFalse(retrieve(self.db,later,[])[1]["selected"])
        seed(self.db,first,{"qid":"q1","gold_sql":gold_sql},{"rows":[[600]],"columns":["n"]})
        self.assertFalse(retrieve(self.db,first,[])[1]["selected"])
        self.assertFalse(retrieve(self.db,dict(later,worker=1),[])[1]["selected"])
        self.assertEqual(json.loads(retrieve(self.db,later,[])[0])[0]["sql"],gold_sql)
        self.assertIn("600",execute(later,gold_sql)[0])
        execute(later,ordinary)
        execute(later,ordinary)
        self.trace.close()
        outcomes = [e["outcome"] for e in events(self.trace.path) if e["event"] == "sql_lookup"]
        self.assertEqual(outcomes, ["miss","hit","miss","hit"])

    def test_native_hook_accounting(self):
        class Processor:
            @staticmethod
            def assign_request_id(r):
                r.external_req_id, r.request_id = r.request_id, "internal"

        class Proposer:
            max_tree_depth = 3

            def propose(self, *args):
                return [[4, 5, 6]]

        class Scheduler:
            def update_from_output(self, sched, output):
                return self.make_spec_decoding_stats(None, 3, 1, {"internal": 1}, "internal")

            def make_spec_decoding_stats(self, *args):
                return "native"

        instrument(Scheduler, Proposer, Processor)
        batch = SimpleNamespace(
            req_ids=["internal"],
            num_tokens_no_spec=[3],
            req_id_to_index={"internal": 0},
            token_ids_cpu=np.array([[1, 2, 3]]),
        )
        with patch("w3trace.engine.emit", self.trace.emit):
            Processor.assign_request_id(SimpleNamespace(request_id="turn1"))
            self.assertEqual(Proposer().propose(3, batch, [[3]]), [[4, 5, 6]])
            s = SimpleNamespace(
                num_scheduled_tokens={"internal": 4}, scheduled_spec_decode_tokens={"internal": [4, 5, 6]}
            )
            out = SimpleNamespace(req_id_to_index={"internal": 0}, sampled_token_ids=[[4, 7]])
            self.assertEqual(Scheduler().update_from_output(s, out), "native")
        self.trace.close()
        rows = list(events(self.trace.path))
        proposal = next(e["requests"][0] for e in rows if e["event"] == "suffix_proposal")
        self.assertEqual(proposal["suffix"], [1, 2, 3])
        verified = next(e for e in rows if e["event"] == "suffix_verified")
        self.assertEqual((verified["drafted"], verified["invalid"], verified["accepted"]), (3, 1, 1))

    def test_driver(self):
        asyncio.run(self.check_driver("semantic"))

    def test_random_driver_without_router(self):
        asyncio.run(self.check_driver("random"))

    def test_gold_seed_driver(self):
        asyncio.run(self.check_driver("semantic", gold_prefix=8))

    def test_vram_tool_delivery(self):
        import ctypes as ct
        buffers = {}
        local = threading.local()
        class Runtime:
            def cudaSetDevice(self, worker):
                local.worker = worker
                return 0
            def cudaMalloc(self, ptr, size):
                buf = ct.create_string_buffer(size)
                address = ct.addressof(buf)
                buffers[address] = (local.worker, buf)
                ct.cast(ptr, ct.POINTER(ct.c_void_p))[0] = address
                return 0
            def cudaMemcpy(self, dest, src, size, direction):
                address = dest if direction == 1 else src
                assert buffers[address.value][0] == local.worker
                ct.memmove(dest, src, size)
                return 0
            def cudaFree(self, ptr):
                assert buffers.pop(ptr.value)[0] == local.worker
                return 0
        with patch("sql_context._load_cuda", return_value=Runtime()):
            asyncio.run(self.check_driver("semantic", vram=True))
        self.assertFalse(buffers)

    def test_catalog_min_score_and_filter_guard(self):
        cat = Catalog(preformat=True)
        entries = [
            (
                "match",
                "SELECT SUM(o_totalprice) FROM orders WHERE o_year = 1999 AND c_mktsegment = 'AUTOMOBILE'",
                "Total order price in 1999 for AUTOMOBILE segment",
                [1.0, 0.0],
            ),
            (
                "mismatch",
                "SELECT SUM(o_totalprice) FROM orders WHERE o_year = 1998 AND c_mktsegment = 'BUILDING'",
                "Total order price in 1998 for BUILDING segment",
                [0.8, 0.6],
            ),
            (
                "low",
                "SELECT COUNT(*) FROM nation",
                "How many nations",
                [0.0, 1.0],
            ),
        ]
        for src, sql, q, vec in entries:
            key = ("db", sql, 40)
            _, entry = cat.reserve(key, src, True, dict(task_id=src, embedding=np.array(vec), question=q))
            cat.publish(key, entry, (["value"], [], 0.0, None, None), 1)
        reader_q = "Total order price in 1999 for AUTOMOBILE segment"
        reader = dict(
            task_id="reader",
            embedding=np.array([1.0, 0.0]),
            question=reader_q,
            question_terms=terms(reader_q),
        )
        text, audit = cat.retrieve("db", reader, [], min_score=0.5, filter_guard=True)
        self.assertEqual(audit["filtered_low_score"], 1)
        self.assertEqual(audit["filter_warnings"], 1)
        rows = json.loads(text)
        self.assertEqual([s["source"] for s in audit["selected"]], ["match", "mismatch"])
        self.assertEqual(rows[0]["origin_question"], "Total order price in 1999 for AUTOMOBILE segment")
        self.assertNotIn("filter_warning", rows[0])
        self.assertEqual(rows[1]["origin_question"], "Total order price in 1998 for BUILDING segment")
        self.assertIn("filter_warning", rows[1])
        self.assertIn("1998", rows[1]["filter_warning"])
        self.assertIn("BUILDING", rows[1]["filter_warning"])

    def test_system_prefix_delivery_driver(self):
        asyncio.run(self.check_driver("semantic", delivery="system_prefix"))

    def test_auto_verify_repairs_sql_error(self):
        asyncio.run(self._check_auto_verify_repairs_sql_error())

    async def _check_auto_verify_repairs_sql_error(self):
        router_trace = Trace(self.tmp, "encoder")
        result_trace = Trace(self.tmp, "results")
        self.resources.callback(router_trace.close)
        self.resources.callback(result_trace.close)
        encoder = SimpleNamespace(encode_task=lambda tid, q: np.eye(4)[0])
        server = make_server(None, 0, encoder=encoder)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        urls, runners, seen_requests = [], [], []

        async def chat(request):
            body = await request.json()
            seen_requests.append(body)
            n_asst = sum(m["role"] == "assistant" for m in body["messages"])
            if n_asst == 0:
                msg = dict(role="assistant", content="```sql\nSELECT nonexistent_col FROM items\n```")
            else:
                self.assertEqual(body["tool_choice"], "none")
                self.assertIn("Executing your SQL in DuckDB failed:", body["messages"][-1]["content"])
                msg = dict(role="assistant", content="```sql\nSELECT COUNT(*) FROM items\n```")
            return web.json_response(
                dict(
                    id="chatcmpl-" + body["request_id"],
                    choices=[{"message": msg}],
                    usage=dict(prompt_tokens=50, completion_tokens=5),
                )
            )

        try:
            for _ in range(4):
                app = web.Application()
                app.router.add_post("/v1/chat/completions", chat)
                runner = web.AppRunner(app)
                await runner.setup()
                await web.TCPSite(runner, "127.0.0.1", 0).start()
                runners.append(runner)
                urls.append(f"http://127.0.0.1:{runner.addresses[0][1]}")
            stream = self.tmp / "autoverify_stream"
            stream.write_text(json.dumps(dict(
                qid="q0",
                question="Count all items",
                template_id="t0",
                pos=0,
                phrasing_id=0,
                is_repeat=False,
                db_path=self.db,
                bench="tpch",
                tenant="items",
                gold_rows=[["600"]],
                gold_sql="SELECT count(*) FROM items",
            )) + "\n")
            (self.tmp / "brief_tpch_compact.txt").write_text("items(id)")
            args = SimpleNamespace(
                n=1,
                rate=6000,
                urls=urls,
                router=f"http://127.0.0.1:{server.server_port}",
                agent_dir=AGENT,
                stream=stream,
                db_root=None,
                brief_dir=self.tmp,
                model="fixture",
                results="full",
                scope="private",
                awareness="off",
                catalog_delivery="tool",
                auto_verify=True,
                gold_seed_count=0,
                gold_file=None,
                catalog_policy="relevant",
                catalog_k=DEFAULT_CATALOG_K,
                catalog_chars=DEFAULT_CATALOG_CHARS,
                seed=0,
                assignment="random",
                assignment_seed=0,
                drain=30,
            )
            with patch.dict(sys.modules):
                sys.modules.pop("run_w", None)
                sys.modules.pop("tools_duckdb", None)
                await run(args, self.trace, result_trace)
        finally:
            for r in runners:
                await r.cleanup()
            server.shutdown()
            thread.join()
            server.server_close()
        for trace in (self.trace, router_trace, result_trace):
            trace.close()
        records = list(events(self.trace.path))
        verifies = [e for e in records if e["event"] == "auto_verify"]
        self.assertEqual(len(verifies), 1)
        self.assertTrue(verifies[0]["triggered_repair"])
        self.assertEqual(verifies[0]["error"], "no_such_column")
        self.assertEqual(len(seen_requests), 2)
        ends = [e for e in records if e["event"] == "task_end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["status"], "answered")
        self.assertTrue(ends[0]["outcome"]["correct"])

    async def check_driver(self, policy, gold_prefix=0, vram=False, delivery=None):
        router_trace = Trace(self.tmp, "encoder" if policy == "random" else "router")
        result_trace = Trace(self.tmp, "results")
        self.resources.callback(router_trace.close)
        self.resources.callback(result_trace.close)
        def embed(q):
            return np.eye(4)[int(q.split()[0])]
        encoder = SimpleNamespace(encode_task=lambda tid, q: embed(q))
        router = Router(embed, warmup_questions=8, trace=router_trace) if policy == "semantic" else None
        server = make_server(router, 0, encoder=encoder)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        urls, runners = [], []
        served_by = {}

        async def chat(worker, request):
            body = await request.json()
            tid = body["request_id"].rsplit("-turn", 1)[0]
            served_by.setdefault(tid, []).append(worker)
            n = sum(m["role"] == "assistant" for m in body["messages"])
            sql = "SELECT COUNT(*) FROM items"
            if n < 2:
                name = ["cached_queries", "execute_sql"][n]
                msg = dict(
                    role="assistant",
                    tool_calls=[
                        {
                            "id": f"tool{n}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps({} if n == 0 else {"sql": sql}),
                            },
                        }
                    ],
                )
            else:
                msg = dict(role="assistant", content="```sql\n" + sql + "\n```")
            await asyncio.sleep(0.01)
            return web.json_response(
                dict(
                    id="chatcmpl-" + body["request_id"],
                    choices=[{"message": msg}],
                    usage=dict(
                        prompt_tokens=100, completion_tokens=5, prompt_tokens_details={"cached_tokens": 20}
                    ),
                )
            )

        try:
            for worker in range(4):
                app = web.Application()
                app.router.add_post("/v1/chat/completions", partial(chat, worker))
                runner = web.AppRunner(app)
                await runner.setup()
                await web.TCPSite(runner, "127.0.0.1", 0).start()
                runners.append(runner)
                urls.append(f"http://127.0.0.1:{runner.addresses[0][1]}")
            if gold_prefix:
                target = self.tmp / "tpch/items.duckdb"
                target.parent.mkdir()
                Path(self.db).rename(target)
                self.db = str(target.resolve())
            records = [
                dict(
                    qid=f"q{i}",
                    question=f"{i % 4} question {i}",
                    template_id=f"t{i % 4}",
                    pos=i,
                    phrasing_id=0,
                    is_repeat=False,
                    db_path=self.db,
                    bench="tpch",
                    tenant="items",
                    gold_rows=[["600"]],
                    gold_sql="SELECT count(id) AS verified FROM items",
                )
                for i in range(16)
            ]
            stream = self.tmp / "stream"
            stream.write_text("".join(json.dumps(r) + "\n" for r in records))
            gold_file = self.tmp / "gold.json"
            if gold_prefix:
                spec = importlib.util.spec_from_file_location("prep_tools", AGENT / "tools_duckdb.py")
                prep_tools = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(prep_tools)
                prepare(stream, self.tmp, gold_prefix, prep_tools, gold_file)
            (self.tmp / "brief_tpch_compact.txt").write_text("items(id)")
            args = SimpleNamespace(
                n=16,
                rate=6000,
                urls=urls,
                router=f"http://127.0.0.1:{server.server_port}",
                agent_dir=AGENT,
                stream=stream,
                db_root=None,
                brief_dir=self.tmp,
                model="fixture",
                results="full",
                scope="private",
                awareness="live",
                catalog_delivery=delivery or ("vram" if vram else ("tool" if gold_prefix else "dispatch")),
                gold_seed_count=gold_prefix, gold_file=gold_file,
                catalog_policy="relevant", catalog_k=DEFAULT_CATALOG_K, catalog_chars=DEFAULT_CATALOG_CHARS,
                seed=0,
                assignment=policy, assignment_seed=0,
                drain=30,
            )
            # Each production job runs in a fresh interpreter with its own agent/tool installation.
            with patch.dict(sys.modules):
                sys.modules.pop("run_w", None)
                sys.modules.pop("tools_duckdb", None)
                await run(args, self.trace, result_trace)
        finally:
            for r in runners:
                await r.cleanup()
            server.shutdown()
            thread.join()
            server.server_close()
        for trace in (self.trace, router_trace, result_trace):
            trace.close()
        report = analyze(self.tmp, 8)
        self.assertEqual(report["assignment_count"], 16)
        self.assertEqual(report["assignment_policy"], policy)
        self.assertEqual(report["embeddings_logged"], 16)
        workers = [w for window in report["windows"] for w in window["workers"]]
        self.assertEqual(sum(w["raw"].get("correct", 0) for w in workers), 16)
        self.assertEqual(sum(w["raw"].get("tool.cached_queries", 0) for w in workers), 16)
        self.assertEqual(sum(w["raw"].get("catalog_calls", 0) for w in workers), 16)
        self.assertTrue(all(w["suffix_acceptance"] is None for w in workers))
        records = list(events(self.trace.path))
        snapshots = {e["task_id"]: e for e in records if e["event"] == "dispatch_catalog"}
        first_requests = [e for e in records if e["event"] == "model_request" and e["turn"] == 1]
        if vram:
            staged = {e["task_id"]:e for e in records if e["event"] == "vram_catalog_staged"}
            self.assertEqual(len(staged), 16)
            for e in first_requests:
                self.assertEqual(staged[e["task_id"]]["worker"], e["worker"])
                content = e["messages_added"][-1]["content"]
                self.assertRegex(content, r"^\d question \d+$")
            replies = {e["task_id"]: e["result"] for e in records
                       if e["event"] == "tool_end" and e["tool"] == "cached_queries"}
            lookups = [e for e in records if e["event"] == "catalog_lookup"]
            self.assertEqual(len(lookups), 16)
            self.assertTrue(all(e["lookup_origin"] == "staged_vram" for e in lookups))
            for e in records:
                if e["event"] == "model_request" and e["turn"] == 2:
                    self.assertEqual(e["messages_added"][-1]["content"], replies[e["task_id"]])
            return
        if gold_prefix:
            self.assertFalse(snapshots)
            seeds = [e for e in records if e["event"] == "gold_cache_seed"]
            self.assertEqual(sorted(e["stream_index"] for e in seeds), list(range(gold_prefix)))
            for e in seeds:
                self.assertEqual(e["sql"], "SELECT count(id) AS verified FROM items")
                self.assertEqual(e["columns"], ["verified"])
                self.assertTrue(any(v["event"] == "sql_rows" and v["source"] == e["source"]
                                    and v["rows"] == [[600]] for v in events(result_trace.path)))
                for lookup in (v for v in records if v["event"] == "catalog_lookup" and
                               e["source"] in v["candidate_sources"]):
                    self.assertNotEqual(lookup["task_id"], e["task_id"])
                    self.assertEqual(lookup["worker"], e["worker"])
            self.assertTrue(all("Worker SQL catalog snapshot:" not in e["messages_added"][-1]["content"]
                                for e in first_requests))
            return
        self.assertEqual(len(snapshots), 16)
        self.assertEqual(len(first_requests), 16)
        for e in first_requests:
            snapshot = snapshots[e["task_id"]]
            self.assertEqual(snapshot["worker"], e["worker"])
            if delivery == "system_prefix":
                self.assertEqual(snapshot["delivery"], "system_prefix")
                sys_msg = e["messages_added"][0]["content"]
                self.assertTrue(sys_msg.startswith("Worker SQL catalog snapshot:\n"))
                content = sys_msg.split("Worker SQL catalog snapshot:\n", 1)[1].split("\n\n", 1)[0]
                self.assertNotIn("Worker SQL catalog snapshot:\n", e["messages_added"][-1]["content"])
            else:
                prompt = e["messages_added"][-1]["content"]
                _, content = prompt.split("Worker SQL catalog snapshot:\n")
            if snapshot["selected"]:
                entries = json.loads(content)
                self.assertEqual(len(entries), len(snapshot["selected"]))
                self.assertTrue(all(entry["sql"] == "SELECT COUNT(*) FROM items" for entry in entries))
            else:
                self.assertIn("no matching catalog entries", content)
        assignments = [e for e in (records if policy == "random" else events(router_trace.path))
                       if e["event"] == "assignment"]
        self.assertTrue(any(max(e["active_after"]) > 1 for e in assignments))
        for e in assignments:
            self.assertEqual(served_by[e["task_id"]], [e["worker"]]*3)
        if policy == "random":
            rng = random.Random(0)
            ordered = sorted(assignments, key=lambda e: e["stream_index"])
            self.assertEqual([e["worker"] for e in ordered], [rng.randrange(4) for _ in range(16)])
            self.assertTrue(all(e["reason"] == "uniform_random" and "ranked" not in e for e in ordered))
            self.assertEqual([e for e in records if e["event"] == "release"][-1]["active_after"], [0]*4)
            self.assertTrue(all(w["routing_profiles_at_end"] is None and w["router_ms_p50"] is None
                                for w in report["windows"]))
            return
        for e in assignments[8:]:
            for k, profile in enumerate(e["profile_routes_before"]):
                vectors = [assignments[i - 1]["embedding"] for i in profile]
                self.assertAlmostEqual(np.mean(np.asarray(vectors) @ e["embedding"]), e["similarities"][k])
        self.assertEqual(router.status()["active"], [0] * 4)
        first = next(e for e in events(self.trace.path) if e["event"] == "model_request")
        with_id = "chatcmpl-" + first["request_id"]
        fixture = Trace(self.tmp, "engine-w0")
        fixture.emit("engine_request", worker=first["worker"], request_id=with_id, engine_id="fixture-only")
        fixture.emit(
            "suffix_verified",
            worker=first["worker"],
            engine_id="fixture-only",
            drafted=4,
            invalid=1,
            accepted=2,
        )
        fixture.close()
        enriched = analyze(self.tmp, 8)
        counts = [w["raw"] for window in enriched["windows"] for w in window["workers"]]
        self.assertEqual(sum(c.get("drafts", 0) for c in counts), 3)
        self.assertEqual(sum(c.get("accepted", 0) for c in counts), 2)
        self.assertEqual(enriched["unmatched_verification_events"], 0)
        self.assertEqual(enriched["model_replies_without_engine_id"], 47)


AGENT = Path(os.environ.get("W3_AGENT_DIR", Path(__file__).resolve().parents[2] / "vendor/dbkv-w3-pilot/harness/agent_duckdb"))
if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--agent-dir":
        AGENT = Path(sys.argv[2]).resolve()
        del sys.argv[1:3]
    unittest.main()
