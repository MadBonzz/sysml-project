"""CPU question router. One instance owns the load and history for four agent replicas."""
import argparse
from collections import deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from itertools import permutations
import os
from pathlib import Path
import random
import signal
import threading
import time
import uuid

import numpy as np
from encoder import BatchEncoder, MiniLM, Q4
from w3trace import Trace


def spherical_partition(vectors, rng):
    # On unit vectors, 1 - cosine is proportional to squared Euclidean distance (k-means++ seeding).
    centers = [vectors[rng.integers(len(vectors))]]
    for _ in range(3):
        nearest = (vectors @ np.stack(centers).T).max(axis=1)
        weights = np.maximum(0., 1. - nearest).astype(np.float64)
        weights[nearest >= .97] = 0.
        if not weights.any():
            return None
        index = rng.choice(len(vectors), p=weights / weights.sum())
        centers.append(vectors[index])
    centers = np.stack(centers)
    labels = None
    for _ in range(20):
        new_labels = (vectors @ centers.T).argmax(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.bincount(labels, minlength=4).min() == 0:
            return None
        centers = np.stack([vectors[labels == i].mean(axis=0) for i in range(4)])
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    sizes = np.bincount(labels, minlength=4)
    if min(sizes) < 2 or np.max((centers @ centers.T)[np.triu_indices(4, k=1)]) >= .97:
        return None
    fit = float(np.sum(vectors * centers[labels]))
    return fit, labels, centers, sizes


def seed_profiles(samples, history_size, seed):
    """Discover spherical clusters, then map them to existing GPU state by warm-up ownership."""
    vectors = np.stack([vector for vector, _ in samples])
    rng = np.random.default_rng(seed)
    partitions = (spherical_partition(vectors, rng) for _ in range(12))
    best = max((p for p in partitions if p is not None), key=lambda p: p[0], default=None)
    if best is None:
        return None
    _, labels, centers, sizes = best
    counts = np.zeros((4, 4), dtype=int)
    for label, (_, worker) in zip(labels, samples):
        counts[label, worker] += 1
    def local_matches(mapping):
        return sum(int(counts[c, w]) for c, w in enumerate(mapping))
    mapping = max(permutations(range(4)), key=local_matches)
    profiles = [[] for _ in range(4)]
    seed_indices = [[] for _ in range(4)]
    sizes_by_worker = [0] * 4
    for c, worker in enumerate(mapping):
        members = vectors[labels == c]
        most_central = np.argsort(members @ centers[c])[-min(8, history_size):]
        profiles[worker] = [members[i] for i in most_central]
        seed_indices[worker] = np.flatnonzero(labels == c)[most_central].tolist()
        sizes_by_worker[worker] = int(sizes[c])
    return profiles, dict(unique_questions=len(samples), cluster_sizes=sizes_by_worker,
                          warmup_local_matches=local_matches(mapping), seed_indices=seed_indices,
                          cluster_workers=[mapping[c] for c in labels])


class Router:
    def __init__(self, encode, seed=0, history_size=64, warmup_questions=32, trace=None, catalog_encoder=None):
        if history_size < 1:
            raise ValueError("history_size must be at least one")
        if warmup_questions < 8:
            raise ValueError("warmup_questions must be at least eight")
        self.encode = encode
        self.catalog_encoder = catalog_encoder
        self.rng = random.Random(seed)
        self.seed = seed
        self.history = [deque(maxlen=history_size) for _ in range(4)]
        self.profile_sums = None
        self.history_size = history_size
        self.warmup_questions = warmup_questions
        self.samples = {}
        self.profile_ids = [deque(maxlen=history_size) for _ in range(4)]
        self.trace = trace
        self.initialization = None
        self.assigned = [0] * 4
        self.load = [0] * 4
        self.dynamic = os.getenv("W3_DYNAMIC_POLICY") if os.getenv("W3_POOL") == "mixed" else None
        if self.dynamic:
            from complexity import BusyRates
            self.rates = BusyRates()
        self.reservations = {}
        self.lock = threading.Lock()

    def previous(self, task_id, question, include_embedding):
        record = self.reservations.get(task_id)
        if record is None:
            return None
        original, decision, vector = record
        if original != question:
            if self.trace:
                self.trace.emit("assignment_conflict", task_id=task_id, question=question)
            raise ValueError("This active task ID already has a different question")
        if self.trace:
            self.trace.emit("assignment_retry", task_id=task_id, route=decision["route"], worker=decision["worker"])
        reply = dict(decision, reused_assignment=True)
        if include_embedding:
            reply["question_embedding"] = vector.tolist()
        return reply

    def observe_warmup(self, question, vector, worker, route):
        key = " ".join(question.casefold().split())
        if key in self.samples:
            return
        self.samples[key] = (route, vector, worker)
        if len(self.samples) > 2 * self.warmup_questions:
            del self.samples[next(iter(self.samples))]
        if len(self.samples) >= self.warmup_questions:
            fitted = seed_profiles([(v, w) for _, v, w in self.samples.values()], self.history_size, self.seed)
            if fitted:
                profiles, self.initialization = fitted
                ids = [r for r, _, _ in self.samples.values()]
                for group, selected in zip(self.profile_ids, self.initialization.pop("seed_indices")):
                    group.extend(ids[i] for i in selected)
                clusters = self.initialization.pop("cluster_workers")
                if self.trace:
                    self.trace.emit("profiles_initialized", at_route=route, sample_routes=ids,
                                    cluster_workers=clusters, profile_routes=[list(h) for h in self.profile_ids],
                                    **self.initialization)
                for history, profile in zip(self.history, profiles):
                    history.extend(profile)
                self.profile_sums = np.stack([np.sum(h, axis=0, dtype=np.float64) for h in self.history])
                self.samples.clear()

    def assign(self, task_id, question, include_embedding=False):
        if include_embedding and self.catalog_encoder is not None:
            # Complete both embeddings before reserving capacity.
            vector = self.catalog_encoder.encode_task(task_id, question)
            return dict(self.route(task_id, question, False), question_embedding=vector.tolist())
        return self.route(task_id, question, include_embedding)

    def route(self, task_id, question, include_embedding):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a nonempty string")
        start = time.perf_counter()
        with self.lock:
            existing = self.previous(task_id, question, include_embedding)
            if existing:
                return existing
        # Model calls can overlap. Only the decision and reservation must be atomic.
        embed_start = time.monotonic_ns()
        try:
            vector = (self.encode.encode_task(task_id, question) if hasattr(self.encode, "encode_task")
                      else self.encode(question))
        except Exception as exc:
            if self.trace:
                self.trace.emit("embedding_error", task_id=task_id, question=question, error=repr(exc))
            raise
        embed_end = time.monotonic_ns()
        with self.lock:
            existing = self.previous(task_id, question, include_embedding)
            if existing:
                return existing
            order = list(range(4))
            self.rng.shuffle(order)
            warming = self.initialization is None
            score_start = time.monotonic_ns()
            if warming:
                scores = [None] * 4
                ranked = sorted(order, key=lambda i: (self.load[i], self.assigned[i]))
            else:
                # Dot product is linear. Do not normalize the mean: that changes the routing policy.
                scores = ((self.profile_sums @ vector) / [len(h) for h in self.history]).tolist()
                ranked = sorted(order, key=lambda i: (-scores[i], self.load[i]))
            complexity = {}
            if os.environ.get("W3_POOL") == "mixed":
                from complexity import predict
                score, cues, tier, details = predict(question, vector)
                complexity = dict(complexity_score=score, cues=cues, tier=tier, **details)
                if self.dynamic:
                    from complexity import pick_dynamic
                    ranked, dynamic_reason = pick_dynamic(self.dynamic, ranked, self.load,
                                                         self.rates.update(self.load), complexity)
                elif tier == "balance":
                    ranked.sort(key=lambda i: (self.load[i], self.assigned[i]))
                else:
                    ranked = [i for i in ranked if (i >= 2) == (tier == "granite")]
            score_ns = time.monotonic_ns() - score_start
            total_after = sum(self.load) + 1
            cap = 3 * total_after // 10  # largest integer count at or below 30%
            eligible = [i for i in ranked if self.load[i] + 1 <= cap]
            if self.dynamic:
                worker, reason, cap = ranked[0], dynamic_reason, None
            elif eligible:
                worker = eligible[0]
                reason = "least_loaded_warmup" if warming else ("affinity" if worker == ranked[0] else "capacity_spill")
            else:
                # All feasible choices exceed 30%. Minimize the selected agent's resulting load.
                worker = min(ranked, key=lambda i: self.load[i])
                reason = "integer_fallback"
            if complexity.get("tier") == "balance":
                reason = "predicted_neither_least_loaded"
                complexity["tier"] = "granite" if worker >= 2 else "qwen"
            before = self.load.copy()
            route = sum(self.assigned) + 1
            members = [list(h) for h in self.profile_ids] if self.trace else None
            self.load[worker] += 1
            self.assigned[worker] += 1
            if warming:
                self.observe_warmup(question, vector, worker, route)
            elif worker == ranked[0]:
                # A temporary overload assignment should not redefine the receiving agent's topic.
                history = self.history[worker]
                if len(history) == self.history_size:
                    self.profile_sums[worker] -= history[0]
                history.append(vector)
                self.profile_sums[worker] += vector
                self.profile_ids[worker].append(route)
            decision = dict(**complexity, task_id=task_id, route=route, worker=worker, ranked=ranked, similarities=scores,
                            active_before=before, active_after=self.load.copy(), capacity=cap,
                            reason=reason, phase="warmup" if warming else "specialized", reused_assignment=False,
                            profile_score_ns=score_ns,
                            router_ms=round((time.perf_counter() - start) * 1000, 3))
            self.reservations[task_id] = (question, decision, vector)
            if self.trace:
                self.trace.emit("assignment", **decision, question=question, embedding=vector,
                                profile_routes_before=members, embedding_start_ns=embed_start,
                                embedding_end_ns=embed_end, profile_appended=not warming and worker == ranked[0])
            reply = decision.copy()
            if include_embedding:
                reply["question_embedding"] = vector.tolist()
            return reply

    def finish(self, task_id):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        with self.lock:
            record = self.reservations.pop(task_id, None)
            if record is None:
                if self.trace:
                    self.trace.emit("release_unknown", task_id=task_id)
                return False
            if self.dynamic:
                self.rates.update(self.load, record[1]["worker"])
            self.load[record[1]["worker"]] -= 1
            if self.trace:
                self.trace.emit("release", task_id=task_id, route=record[1]["route"],
                                worker=record[1]["worker"], active_after=self.load.copy())
            return True

    def status(self):
        with self.lock:
            return dict(active=self.load.copy(), history_sizes=[len(h) for h in self.history],
                        phase="warmup" if self.initialization is None else "specialized",
                        warmup_collected=len(self.samples), initialization=self.initialization)


def make_server(router, port, *, encoder=None):
    embedding_only = router is None
    if embedding_only and encoder is None:
        raise ValueError("Embedding-only mode needs an encoder")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            payload = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/status":
                self.reply(200, {"mode": "embedding_only"} if embedding_only else router.status())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in (("/embed",) if embedding_only else ("/assign", "/finish")):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("Expected a JSON body of at most 1 MiB")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/embed":
                    tid, question = body["task_id"], body["question"]
                    if not isinstance(tid, str) or not tid.strip() or not isinstance(question, str) or not question.strip():
                        raise ValueError("Expected a nonempty task ID and question")
                    result = {"question_embedding": encoder.encode_task(tid, question).tolist()}
                elif self.path == "/assign":
                    result = router.assign(body["task_id"], body["question"], body.get("include_embedding") is True)
                else:
                    result = {"released": router.finish(body["task_id"])}
            except (ValueError, KeyError) as error:
                self.reply(400, {"error": str(error)})
                return
            self.reply(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(router, port, *, encoder=None):
    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        with make_server(router, port, encoder=encoder) as server:
            server.daemon_threads = False
            server.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--history-size", type=int, default=64)
    parser.add_argument("--warmup-questions", type=int, default=32)
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--embedding-batch", type=int, default=16)
    parser.add_argument("--embedding-only", action="store_true", help="Serve only question embeddings, without a router")
    parser.add_argument("--q4-dir", type=Path)
    args = parser.parse_args()
    directory = args.trace_dir or Path(os.environ.get("SCRATCH", ".")) / "w3-router/traces" / uuid.uuid4().hex
    component = "encoder" if args.embedding_only else "router"
    revision = args.model_dir / "REVISION"
    with ExitStack() as resources:
        def trace_for(name):
            trace = Trace(directory, name)
            resources.callback(trace.close)
            return trace

        def batch(model, trace):
            encoder = BatchEncoder(model, trace, args.embedding_batch)
            resources.callback(encoder.close)
            return encoder

        trace = trace_for(component)
        settings = dict(max_tokens=256, max_batch=args.embedding_batch)
        catalog = None
        if args.q4_dir:
            separate = os.environ.get("W3_ENCODER_SCOPE", "routing") == "routing"
            if separate:
                catalog = batch(MiniLM(args.model_dir), trace_for("catalog-encoder"))
            model = Q4(args.q4_dir)
            settings.update(model_dir=str(args.q4_dir), model_revision="36a6d64",
                            model="Qwen3-Embedding-0.6B", precision="model_q4.onnx", encoder_input=Q4.prompt,
                            catalog_encoder="MiniLM" if separate else "Qwen-Q4",
                            catalog_revision=revision.read_text().strip() if separate else "36a6d64")
        else:
            model = MiniLM(args.model_dir)
            settings.update(model_dir=str(args.model_dir), encoder_input="raw question",
                            model_revision=revision.read_text().strip() if revision.exists() else None)
        encoder = batch(model, trace)
        router = None
        if args.embedding_only:
            trace.emit("encoder_config", **settings)
        else:
            trace.emit("router_config", seed=args.seed, history_size=args.history_size, warmup=args.warmup_questions,
                       capacity_fraction=.30, **settings)
            router = Router(encoder, args.seed, args.history_size, args.warmup_questions, trace, catalog)
        serve(router, args.port, encoder=encoder)


if __name__ == "__main__":
    main()
