"""Per-worker result caches and live catalogs for immutable W3 DuckDB files."""

from collections import OrderedDict
from concurrent.futures import Future
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
import os
import re
import threading
import time
import uuid

import numpy as np
import duckdb

DEFAULT_CATALOG_K = 10
DEFAULT_CATALOG_CHARS = 32768

TURN = ContextVar("agent_turn")
CALL = ContextVar("agent_tool_call", default=None)
CATALOG = {
    "type": "function",
    "function": {
        "name": "cached_queries",
        "description": "Retrieve a short list of SQL for this task from this database's query catalog. Optional terms focus the search on a particular tool step.",
        "parameters": {"type": "object", "properties": {"terms": {
            "type": "array", "items": {"type": "string"}, "maxItems": 12,
            "description": "Specific tables, columns, values or aggregates needed for this step."
        }}, "additionalProperties": False},
    },
}
HINT = (
    " Before writing SQL, use cached_queries to inspect completed and RUNNING queries on this database. "
    "If the tables, filters, parameters, aggregation and requested columns fit, submit that SQL verbatim "
    "to execute_sql to reuse the result or join its execution. Recheck before an expensive query. "
    "Candidates can have different dates, literals or grouping. If a candidate needs edits, "
    "execute your edited SQL. You may pass specific columns or values as terms when looking up a subtask. "
    "When none fits, write the SQL this question requires. Verify the final answer independently."
)


_parser_local = threading.local()


def _parser():
    if not hasattr(_parser_local, "conn"):
        # Parse SQL as data. Never bind or execute the agent's query here.
        _parser_local.conn = duckdb.connect(config={"threads": "1", "enable_external_access": "false"})
    return _parser_local.conn


@lru_cache(maxsize=1)
def _stable_functions():
    rows = _parser().execute("""
        SELECT function_name FROM duckdb_functions()
        WHERE internal AND function_type IN ('aggregate', 'scalar', 'window')
        GROUP BY function_name
        HAVING bool_and(coalesce(stability = 'CONSISTENT', false))
    """).fetchall()
    return frozenset(name for name, in rows)


@lru_cache(maxsize=256)
def _pure_macro(name, expanding):
    if name in expanding:
        return False
    definitions = _parser().execute("""
        SELECT DISTINCT macro_definition FROM duckdb_functions()
        WHERE internal AND database_name = 'system' AND schema_name = 'main'
          AND function_type = 'macro' AND function_name = ?
    """, [name]).fetchall()
    if not definitions:
        return False
    for definition, in definitions:
        if not definition:
            return False
        body = _parse_select("SELECT " + definition)
        if body is None or _check_node(body, frozenset(), frozenset(), expanding | {name}):
            return False
    return True


_SESSION_NAMES = frozenset("current_date current_time current_timestamp localtime localtimestamp "
                           "current_user session_user current_role current_schema current_catalog user".split())
# These produce rows solely from their arguments; file, catalog and dynamic SQL
# table functions must not be admitted based on a same-named scalar overload.
_ARGUMENT_TABLES = {"unnest", "range", "generate_series"}


def _check_node(node, tables, aliases, expanding):
    if isinstance(node, list):
        for item in node:
            reason = _check_node(item, tables, aliases, expanding)
            if reason:
                return reason
        return None
    if not isinstance(node, dict):
        return None
    kind = node.get("type")
    if node.get("cte_map"):
        aliases = aliases.union(e["key"].lower() for e in node["cte_map"]["map"])
    if kind == "BASE_TABLE":
        source = node["table_name"].lower()
        schema = node["schema_name"].lower()
        local_cte = not schema and source in aliases and source.isidentifier()
        if (node["catalog_name"] or schema not in ("", "main")
                or not (source in tables or local_cte) or node.get("at_clause")):
            return "non_benchmark_source"
    if kind == "TABLE_FUNCTION":
        func = node["function"]
        if func.get("function_name") not in _ARGUMENT_TABLES or func.get("schema") or func.get("catalog"):
            return "external_or_dynamic_table_function"
    if node.get("sample") or node.get("class") == "PARAMETER" or kind == "SHOW_REF":
        return "context_dependent"
    if kind == "COLUMN_REF" and len(node["column_names"]) == 1 and node["column_names"][0].lower() in _SESSION_NAMES:
        return "session_dependent"
    if node.get("class") == "FUNCTION" or node.get("class") == "WINDOW":
        name = node["function_name"]
        if (node.get("catalog") not in ("", "system") or node.get("schema") not in ("", "main")
                or (name not in _ARGUMENT_TABLES and name not in _stable_functions()
                    and not _pure_macro(name, expanding))):
            return "unstable_or_unverified_function"
    modifiers = [item["type"] for item in node.get("modifiers", [])]
    if any("LIMIT" in m for m in modifiers) and "ORDER_MODIFIER" not in modifiers:
        return "unordered_limit"
    return _check_node(list(node.values()), tables, aliases, expanding)


def _parse_select(sql):
    parsed = json.loads(_parser().execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0],
                        object_hook=_without_source_positions)
    statements = parsed.get("statements", [])
    if len(statements) == 1 and not statements[0].get("named_param_map"):
        return statements[0]["node"]
    return None


def _without_source_positions(node):
    node.pop("query_location", None)
    node.pop("query_location_length", None)
    return node


@lru_cache(maxsize=2048)
def _classify(sql, tables):
    try:
        node = _parse_select(sql)
        if node is None:
            return "not_single_parameter_free_select", sql
        reason = _check_node(node, tables, frozenset(), frozenset())
        if reason:
            return reason, sql
        encoded = json.dumps(node, separators=(",", ":")).encode()
        return None, hashlib.sha256(encoded).digest()
    except (duckdb.Error, ValueError, RecursionError):
        return "unparsed", sql


def eligible(sql, tables):
    return _classify(sql, frozenset(tables))[0]


_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset("a an and are as at be by each for from in is of on or that the to what which with".split())


def terms(text):
    return frozenset(_WORD.findall(text.casefold())) - _STOP


_PREDICATE_NAMES = (
    "Where", "Having", "Between", "In", "EQ", "NEQ", "GT", "GTE", "LT", "LTE", "Like", "ILike"
)
_FALLBACK_STR_LIT = re.compile(r"'((?:[^']|'')*)'")
_FALLBACK_NUM_LIT = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


def _is_trivial_number(token: str) -> bool:
    return token in ("0", "1", "2")


def extract_filter_mismatches(sql: str, question: str) -> list[str]:
    """Return deduplicated predicate literals in SQL that do not appear in question."""
    if not sql or not question:
        return []
    literals: list[str] = []
    seen_lits: set[str] = set()

    def add_lit(val: str) -> None:
        if val and val not in seen_lits:
            seen_lits.add(val)
            literals.append(val)

    parsed = False
    try:
        import sqlglot
        from sqlglot import exp

        tree = sqlglot.parse_one(sql, read="duckdb")
        pred_types = tuple(getattr(exp, name) for name in _PREDICATE_NAMES if hasattr(exp, name))
        for pred in tree.find_all(pred_types):
            for lit in pred.find_all(exp.Literal):
                if lit.is_string:
                    val = str(lit.this)
                    if len(val) >= 2:
                        add_lit(val)
                elif lit.is_number:
                    val = str(lit.this)
                    if isinstance(lit.parent, exp.Neg):
                        val = f"-{val}"
                    if not _is_trivial_number(val):
                        add_lit(val)
        parsed = True
    except Exception:
        parsed = False

    if not parsed:
        for raw in _FALLBACK_STR_LIT.findall(sql):
            val = raw.replace("''", "'")
            if len(val) >= 2:
                add_lit(val)
        for num in _FALLBACK_NUM_LIT.findall(sql):
            if not _is_trivial_number(num):
                add_lit(num)

    q_low = question.casefold()
    q_no_commas = q_low.replace(",", "")
    mismatches: list[str] = []
    for lit in literals:
        low = lit.casefold()
        if low not in q_low and low not in q_no_commas:
            mismatches.append(lit)
    return mismatches


@lru_cache(maxsize=1)
def _load_cuda():
    import ctypes as ct
    from ctypes.util import find_library
    runtime = ct.CDLL(find_library("cudart") or "libcudart.so")
    ptr = ct.c_void_p
    for name, signature in {
        "cudaSetDevice": [ct.c_int], "cudaMalloc": [ct.POINTER(ptr), ct.c_size_t],
        "cudaMemcpy": [ptr, ptr, ct.c_size_t, ct.c_int], "cudaFree": [ptr]
    }.items():
        fn = getattr(runtime, name)
        fn.argtypes = signature
        fn.restype = ct.c_int
    return runtime


def _cuda_check(status):
    if status:
        raise RuntimeError(f"CUDA catalog transfer failed with runtime error {status}")


class VramSnapshot:
    """One task's UTF-8 tool response, outside the model's KV cache."""
    def __init__(self, text, worker):
        import ctypes as ct
        self.runtime = _load_cuda()
        self.worker = worker
        self.ptr = ct.c_void_p()
        raw = text.encode("utf-8")
        self.nbytes = len(raw)
        _cuda_check(self.runtime.cudaSetDevice(worker))
        _cuda_check(self.runtime.cudaMalloc(ct.byref(self.ptr), self.nbytes))
        try:
            _cuda_check(self.runtime.cudaMemcpy(self.ptr, raw, self.nbytes, 1))
        except BaseException:
            self.close()
            raise

    def read(self):
        import ctypes as ct
        host = ct.create_string_buffer(self.nbytes)
        try:
            _cuda_check(self.runtime.cudaSetDevice(self.worker))
            _cuda_check(self.runtime.cudaMemcpy(host, self.ptr, self.nbytes, 2))
            return host.raw.decode("utf-8")
        finally:
            self.close()

    def close(self):
        if self.ptr.value is not None:
            _cuda_check(self.runtime.cudaSetDevice(self.worker))
            _cuda_check(self.runtime.cudaFree(self.ptr))
            self.ptr.value = None

    def __del__(self):
        # A cancelled executor await can discard its result before the task owns it.
        if getattr(self, "ptr", None):
            self.close()


class Catalog:
    def __init__(self, capacity=256, preformat=False):
        self.capacity = capacity
        self.preformat = preformat
        self.ready = OrderedDict()
        self.running = {}
        self.lock = threading.Lock()

    def view(self, status, sql, columns, row_count):
        view = dict(status=status, sql=sql, columns=columns, row_count=row_count)
        return json.dumps(view, ensure_ascii=False, separators=(",", ":")) if self.preformat else view

    def reserve(self, key, source, analytical, task=None, *, admit=True, gold_only=False, sql=None):
        with self.lock:
            if key in self.ready and (not gold_only or self.ready[key].get("gold")):
                self.ready.move_to_end(key)
                return "hit", self.ready[key]
            if gold_only:
                return "bypass", None
            if key in self.running:
                return "coalesced", self.running[key]
            sql = key[1] if sql is None else sql
            entry = dict(source=source, sql=sql, future=Future(), started_ns=time.time_ns(), analytical=analytical,
                         admit=admit)
            if analytical:
                task = task or {}
                entry.update(origin=task.get("task_id"), vector=task.get("embedding"), terms=terms(sql),
                             question=task.get("question"), view=self.view("RUNNING", sql, None, None))
            self.running[key] = entry
            return "miss", entry

    def seed_gold(self, key, source, task, columns, rows, *, sql=None):
        future = Future()
        future.set_result((columns, rows, 0., None, None))
        sql = key[1] if sql is None else sql
        entry = dict(source=source, sql=sql, analytical=True, gold=True, future=future,
                     origin=task["task_id"], vector=task["embedding"], terms=terms(sql),
                     question=task.get("question"), view=self.view("CACHED", sql, columns, len(rows)))
        with self.lock:
            if key in self.running:
                self.running[key]["superseded"] = True
            self.ready[key] = entry
            self.ready.move_to_end(key)
            if len(self.ready) > self.capacity:
                return self.ready.popitem(last=False)[1]["source"]

    def publish(self, key, entry, result, count):
        evicted = None
        with self.lock:
            del self.running[key]
            if result[3] is None and entry["admit"] and not entry.get("superseded", False):
                if entry["analytical"]:
                    entry["view"] = self.view("CACHED", entry["sql"], result[0], count)
                self.ready[key] = entry
                if len(self.ready) > self.capacity:
                    _, old = self.ready.popitem(last=False)
                    evicted = old["source"]
            entry["future"].set_result(result)
        return evicted

    def fail(self, key, entry, error):
        with self.lock:
            self.running.pop(key, None)
            entry["future"].set_exception(error)

    def retrieve(self, db, task, hints, *, live=True, policy="relevant",
                 k=DEFAULT_CATALOG_K, max_chars=DEFAULT_CATALOG_CHARS,
                 min_score=0.0, filter_guard=False):
        """Return whole, copyable SQL entries and an audit record for this point-in-time lookup."""
        started = time.monotonic_ns()
        candidates = []
        caller = task.get("task_id")
        with self.lock:
            # Freeze the visible status here. Publishing replaces the view instead of mutating it.
            for entries in ((self.running, self.ready) if live else (self.ready,)):
                candidates.extend((e, e["view"]) for key, e in reversed(entries.items())
                                  if key[0] == db and e["analytical"] and (caller is None or caller != e["origin"])
                                  and not (entries is self.running and key in self.ready))
        vector = task.get("embedding")
        lexical = terms(" ".join(hints)) if hints else task.get("question_terms", frozenset())
        semantic = {}
        if policy == "relevant" and vector is not None:
            origins = {e["origin"]: e["vector"] for e, _ in candidates if e["vector"] is not None}
            if origins:
                matrix = np.stack(list(origins.values()))
                # Small exact scan, avoid spinning up a BLAS thread team for one query.
                semantic = dict(zip(origins, np.einsum("ij,j->i", matrix, vector).tolist()))
        ranked = []
        for entry, view in candidates:
            cosine = semantic.get(entry["origin"])
            overlap = len(lexical & entry["terms"]) / len(lexical) if lexical and policy == "relevant" else 0.
            score = overlap if cosine is None else .8 * cosine + .2 * overlap
            ranked.append((score, cosine, overlap, entry["source"], view, entry))
        filtered_low_score = 0
        if policy == "relevant" and min_score > 0.0:
            kept = [item for item in ranked if item[0] >= min_score]
            filtered_low_score = len(ranked) - len(kept)
            ranked = kept
        if policy == "relevant":
            ranked.sort(key=lambda item: item[0], reverse=True)  # stable ties retain live/recency order
        parts, selected, oversized = [], [], []
        filter_warnings = 0
        chars = 2  # JSON array brackets
        question_text = (task.get("question") or "") if filter_guard else ""
        for score, cosine, overlap, source, view, entry in ranked:
            is_warning = False
            if filter_guard:
                enriched = json.loads(view) if self.preformat else dict(view)
                origin_q = entry.get("question") or ""
                if origin_q:
                    enriched["origin_question"] = origin_q[:240]
                mismatched = extract_filter_mismatches(entry["sql"], question_text)
                if mismatched:
                    enriched["filter_warning"] = (
                        f"CHECK_FILTERS: cached SQL uses literals not in your question "
                        f"({', '.join(mismatched[:6])}) — adapt predicates before executing."
                    )
                    is_warning = True
                piece = json.dumps(enriched, ensure_ascii=False, separators=(",", ":"))
            else:
                piece = view if self.preformat else json.dumps(view, ensure_ascii=False, separators=(",", ":"))
            cost = len(piece) + bool(parts)
            if chars + cost > max_chars:
                oversized.append(source)
                continue
            chars += cost
            parts.append(piece)
            if is_warning:
                filter_warnings += 1
            selected.append(dict(source=source, score=score, cosine=cosine, lexical=overlap))
            if len(parts) == k:
                break
        text = "[" + ",".join(parts) + "]" if parts else "(no matching catalog entries yet)"
        return text, dict(policy=policy, k=k, max_chars=max_chars, min_score=min_score, filter_guard=filter_guard,
                          candidate_count=len(candidates), filtered_low_score=filtered_low_score,
                          filter_warnings=filter_warnings,
                          candidate_sources=[e["source"] for e, _ in candidates], selected=selected,
                          skipped_for_budget=oversized, response_chars=len(text),
                          retrieval_ns=time.monotonic_ns() - started)


def install(tools, trace, tables, *, scope="private", awareness="live", full_results=True, result_trace=None,
            catalog_policy="relevant", catalog_k=DEFAULT_CATALOG_K, catalog_chars=DEFAULT_CATALOG_CHARS,
            gold_enabled=False, preformat=False, agent_sql_timeout_s=None,
            catalog_min_score=0.0, filter_guard=False, hide_catalog_tool=False):
    if agent_sql_timeout_s is not None and agent_sql_timeout_s <= 0:
        raise ValueError("Agent SQL timeout must be positive")
    if catalog_min_score < 0.0:
        raise ValueError("Catalog min score must be non-negative")
    if catalog_policy not in ("recent", "relevant") or catalog_k < 1 or catalog_chars < 64:
        raise ValueError("Catalog requires a supported policy, k >= 1 and a character budget >= 64")
    original_call = tools.call
    result_trace = result_trace or trace
    catalogs = [Catalog(256, preformat) for _ in range(4)] if scope == "private" else [Catalog(1024, preformat)]

    plain = os.environ.get("W3_SQL_POLICY") == "plain"
    def classify(sql, names):
        if plain:
            from plain_select import eligible as eligible_plain
            return eligible_plain(sql, names), sql
        return _classify(sql, frozenset(names))

    def catalog_for(task):
        if scope == "task":
            return task["session_catalog"]
        return catalogs[task["worker"] if scope == "private" else 0]

    def execute(db, sql, timeout, max_rows, source, fields, full):
        start = time.perf_counter()
        con = timer = None
        cols, preview, count = [], [], 0
        try:
            con = tools.connect(db)
            timer = threading.Timer(timeout, con.interrupt)
            timer.daemon = True
            timer.start()
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description]
            trace.emit(
                "sql_schema",
                **fields,
                source=source,
                columns=cols,
                types=[str(d[1]) for d in cur.description],
            )
            limit = None if max_rows is None else max_rows + 1
            while True:
                size = 512 if full or limit is None else min(512, limit - count)
                if size == 0:
                    break
                chunk = cur.fetchmany(size)
                if not chunk:
                    break
                result_trace.emit("sql_rows", **fields, source=source, offset=count, rows=chunk)
                if limit is None:
                    preview.extend(chunk)
                elif len(preview) < limit:
                    preview.extend(chunk[: limit - len(preview)])
                count += len(chunk)
            complete = full or limit is None or count < limit
            result = cols, preview, time.perf_counter() - start, None, None
        except Exception as exc:
            complete = False
            result = [], [], time.perf_counter() - start, tools.classify(exc), str(exc)
        finally:
            if timer:
                timer.cancel()
            if con:
                con.close()
        trace.emit(
            "sql_end",
            **fields,
            source=source,
            fetched_rows=count,
            complete=complete,
            runtime_s=result[2],
            error=result[3],
            detail=result[4],
        )
        return result, count if complete else None

    def run_query(db, sql, timeout=tools.TIMEOUT_S, max_rows=None):
        task = TURN.get()
        call = CALL.get()
        fields = dict(
            task_id=task["task_id"],
            worker=task["worker"],
            request_id=task["request_id"],
            call_id=call["id"] if call else None,
        )
        primary = bool(call and call["name"] == "execute_sql" and sql == call["sql"])
        if primary and agent_sql_timeout_s is not None:
            timeout = agent_sql_timeout_s
        role = "agent_sql" if primary else ("tool_internal" if call else "grading")
        catalog = catalog_for(task)
        source = uuid.uuid4().hex
        metadata = call and call["name"] in ("list_tables", "describe_table")
        reason, identity = ("disabled" if awareness == "off" else role), sql
        if awareness != "off" and (primary or metadata):
            reason, identity = classify(sql, tables[db])
        key = (db, identity, max_rows)
        if metadata and awareness != "off":
            reason = None
        if reason is None:
            admit = not (primary and task.get("gold_seed_task"))
            outcome, entry = catalog.reserve(key, source, primary, task, admit=admit, sql=sql)
        elif primary and gold_enabled and awareness != "off":
            outcome, entry = catalog.reserve(key, source, primary, task, gold_only=True)
            if outcome == "hit":
                reason = None
        else:
            outcome, entry = "bypass", None
        trace.emit(
            "sql_lookup",
            **fields,
            lookup=source,
            source=entry["source"] if entry else source,
            role=role,
            timeout_s=timeout,
            db=db,
            sql=sql,
            outcome=outcome,
            bypass_reason=reason,
            eligibility_policy="plain_select" if plain else "duckdb_snapshot_v2",
            key_policy="exact_sql" if plain else "duckdb_ast_v1",
            matched_different_sql=outcome in ("hit", "coalesced") and entry["sql"] != sql,
        )
        if outcome in ("hit", "coalesced"):
            begin = time.monotonic_ns()
            cols, rows, _, error, msg = entry["future"].result()
            if entry.get("gold") and max_rows is not None:
                rows = rows[:max_rows + 1]
            trace.emit(
                "sql_reuse",
                **fields,
                lookup=source,
                source=entry["source"],
                outcome=outcome,
                wait_ns=time.monotonic_ns() - begin,
                error=error,
            )
            return cols, rows, 0.0, error, msg
        try:
            result, count = execute(
                db, sql, timeout, max_rows, source, fields, full_results and role in ("agent_sql", "grading")
            )
        except BaseException as exc:
            if entry:
                catalog.fail(key, entry, exc)
            raise
        if entry:
            evicted = catalog.publish(key, entry, result, count)
            trace.emit("cache_publish", **fields, source=source, stored=result[3] is None and entry["admit"]
                       and not entry.get("superseded", False), evicted=evicted)
        return result

    def retrieve(db, task, hints):
        catalog = catalog_for(task)
        return catalog.retrieve(db, task, hints, live=awareness == "live", policy=catalog_policy,
                                k=catalog_k, max_chars=catalog_chars,
                                min_score=catalog_min_score, filter_guard=filter_guard)

    def call(db, name, args):
        task = TURN.get()
        tool_id = uuid.uuid4().hex
        # Aryan executes a turn's tool calls in model order, including malformed-argument fallbacks.
        task["tool_index"] += 1
        fields = dict(
            task_id=task["task_id"],
            worker=task["worker"],
            request_id=task["request_id"],
            call_id=tool_id,
            tool_index=task["tool_index"],
            tool=name,
        )
        ctx = CALL.set(dict(id=tool_id, name=name, sql=args.get("sql") if isinstance(args, dict) else None))
        trace.emit("tool_start", **fields, args=args)
        start = time.monotonic_ns()
        try:
            if name == "cached_queries" and awareness != "off":
                hints = args.get("terms", []) if isinstance(args, dict) else []
                hints = [word[:96] for word in hints[:12] if isinstance(word, str)] if isinstance(hints, list) else []
                pending = task.pop("vram_snapshot", None)
                readback_ns = None
                if pending is not None and not hints:
                    snapshot, audit = pending
                    read_start = time.monotonic_ns()
                    text = snapshot.read()
                    readback_ns = time.monotonic_ns() - read_start
                    del snapshot, pending
                    origin = "staged_vram"
                else:
                    if pending is not None:
                        pending[0].close()
                    text, audit = retrieve(db, task, hints)
                    origin = "fresh_catalog"
                trace.emit("catalog_lookup", **fields, db=db, hints=hints, lookup_origin=origin,
                           vram_read_and_free_ns=readback_ns, **audit)
                info = dict(sql=None, rows=len(audit["selected"]), error=None, runtime_s=0.0)
            else:
                text, info = original_call(db, name, args)
            trace.emit("tool_end", **fields, result=text, info=info, elapsed_ns=time.monotonic_ns() - start)
            return text, info
        except Exception as exc:
            trace.emit("tool_exception", **fields, error=repr(exc))
            raise
        finally:
            CALL.reset(ctx)

    tools.run_query = run_query
    tools.call = call
    if awareness != "off" and not hide_catalog_tool:
        tools.TOOL_SPECS = [*tools.TOOL_SPECS, CATALOG]
    def seed(db, task, record, prepared):
        source = uuid.uuid4().hex
        rows, columns = prepared["rows"], prepared["columns"]
        catalog = catalog_for(task)
        sql = record["gold_sql"]
        _, identity = classify(sql, tables[db])
        evicted = catalog.seed_gold((db, identity, tools.MAX_ROWS), source, task, columns, rows, sql=sql)
        trace.emit("gold_cache_seed", task_id=task["task_id"], worker=task["worker"], db=db,
                   stream_index=task["stream_index"], qid=record["qid"], source=source,
                   sql=record["gold_sql"], columns=columns, row_count=len(rows), evicted=evicted)
        result_trace.emit("sql_rows", task_id=task["task_id"], worker=task["worker"], source=source,
                          offset=0, rows=rows)

    return retrieve, seed
