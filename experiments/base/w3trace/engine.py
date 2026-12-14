"""vLLM 0.33.0 hooks. Record existing CPU-side values at proposal and verification."""

from contextvars import ContextVar
from functools import wraps
import os
from importlib.metadata import version
import threading

from . import Trace

_step = ContextVar("suffix_verification")
_matches = ContextVar("suffix_matches", default=None)
_writer = None
_pid = None
_lock = threading.Lock()


def emit(event, **fields):
    global _writer, _pid
    with _lock:
        if os.getpid() != _pid:
            _pid = os.getpid()
            _writer = Trace(os.environ["W3_TRACE_DIR"], f"engine-w{os.environ['W3_WORKER']}")
    _writer.emit(event, worker=int(os.environ["W3_WORKER"]), **fields)


def instrument(scheduler, proposer, processor):
    if getattr(scheduler, "_w3_trace_installed", False):
        return
    make_id = processor.assign_request_id

    @wraps(make_id)
    def assign_id(request):
        result = make_id(request)
        emit("engine_request", request_id=request.external_req_id, engine_id=request.request_id)
        return result

    processor.assign_request_id = staticmethod(assign_id)

    propose = proposer.propose

    @wraps(propose)
    def propose_logged(self, num_speculative_tokens, input_batch, sampled_token_ids, *args, **kwargs):
        if os.environ.get("W3_POOL") == "mixed" and not getattr(self, "_mixed_verified", False):
            from pathlib import Path
            if self.num_speculative_tokens != 24 or self.suffix_cache.max_cached_requests != 0:
                raise RuntimeError("Mixed workers require 24-token request-local suffix decoding")
            marker = Path(os.environ["W3_TRACE_DIR"]) / f"suffix-w{os.environ['W3_WORKER']}.ready"
            marker.write_text("24")
            self._mixed_verified = True
        matches = {}
        ctx = _matches.set(matches)
        try:
            drafts = propose(self, num_speculative_tokens, input_batch, sampled_token_ids, *args, **kwargs)
        finally:
            _matches.reset(ctx)
        batch = []
        for i, tokens in enumerate(drafts):
            req = input_batch.req_ids[i] if i < len(input_batch.req_ids) else None
            entry = dict(engine_id=req, sampled=list(sampled_token_ids[i]), draft=list(tokens))
            if req in input_batch.req_id_to_index:
                count = int(input_batch.num_tokens_no_spec[i])
                index = input_batch.req_id_to_index[req]
                pattern = input_batch.token_ids_cpu[index, max(0, count - self.max_tree_depth):count]
                entry.update(position=count, suffix=pattern.tolist(), match=matches.get(req))
            else:
                entry["padding"] = True
            batch.append(entry)
        emit("suffix_proposal", requests=batch)
        return drafts

    proposer.propose = propose_logged

    update = scheduler.update_from_output

    @wraps(update)
    def update_logged(self, scheduler_output, model_runner_output):
        step = getattr(self, "_w3_decode_step", 0) + 1
        self._w3_decode_step = step
        ctx = _step.set((step, scheduler_output, model_runner_output))
        try:
            emit(
                "decode_step",
                step=step,
                scheduled=dict(scheduler_output.num_scheduled_tokens),
                drafts={k: list(v) for k, v in scheduler_output.scheduled_spec_decode_tokens.items()},
            )
            return update(self, scheduler_output, model_runner_output)
        finally:
            _step.reset(ctx)

    scheduler.update_from_output = update_logged

    make_stats = scheduler.make_spec_decoding_stats

    @wraps(make_stats)
    def verify(
        self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens, num_invalid_spec_tokens, request_id
    ):
        step, scheduled, sampled = _step.get()
        idx = sampled.req_id_to_index[request_id]
        emitted = list(sampled.sampled_token_ids[idx]) if sampled.sampled_token_ids else []
        emit(
            "suffix_verified",
            step=step,
            engine_id=request_id,
            scheduled_draft=list(scheduled.scheduled_spec_decode_tokens[request_id]),
            sampled_output=emitted,
            drafted=num_draft_tokens,
            accepted=num_accepted_tokens,
            invalid=(num_invalid_spec_tokens or {}).get(request_id, 0),
        )
        return make_stats(
            self,
            spec_decoding_stats,
            num_draft_tokens,
            num_accepted_tokens,
            num_invalid_spec_tokens,
            request_id,
        )

    scheduler.make_spec_decoding_stats = verify
    scheduler._w3_trace_installed = True


def instrument_cache(cache):
    if getattr(cache, "_w3_trace_installed", False):
        return
    start, speculate = cache.start_request, cache.speculate

    @wraps(start)
    def started(self, req_id, prompt_token_ids):
        result = start(self, req_id, prompt_token_ids)
        emit(
            "suffix_start",
            engine_id=req_id,
            prompt_tokens=list(map(int, prompt_token_ids)),
            max_tree_depth=self.max_tree_depth,
            max_cached_requests=self.max_cached_requests,
        )
        return result

    def log_removal(method, event):
        @wraps(method)
        def call(self, req_id):
            result = method(self, req_id)
            emit(event, engine_id=req_id)
            return result
        return call

    @wraps(speculate)
    def matched(self, req_id, *args, **kwargs):
        draft = speculate(self, req_id, *args, **kwargs)
        matches = _matches.get()
        if matches is not None:
            matches[req_id] = dict(
                length=draft.match_len,
                score=draft.score,
                probabilities=list(draft.probs),
                parents=list(draft.parents),
            )
        return draft

    cache.start_request, cache.speculate = started, matched
    cache.stop_request = log_removal(cache.stop_request, "suffix_stop")
    cache.evict_cached_response = log_removal(cache.evict_cached_response, "suffix_evict")
    cache._w3_trace_installed = True


def register():
    if not os.environ.get("W3_TRACE_DIR"):
        return
    if version("vllm") != "0.33.0":
        raise RuntimeError("W3 token tracing requires vLLM 0.33.0")
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
    from arctic_inference.suffix_decoding import SuffixDecodingCache

    if os.environ.get("W3_PUBLIC_LAYOUTS"):
        from isolation import install as isolate_prefixes
        isolate_prefixes()
    instrument_cache(SuffixDecodingCache)
    instrument(Scheduler, SuffixDecodingProposer, InputProcessor)
    if os.environ.get("W3_DEMO_POLICY"):
        from .admission import install
        install(Scheduler, emit)
