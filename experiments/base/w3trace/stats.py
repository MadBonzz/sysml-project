import os
from vllm.v1.metrics.loggers import StatLoggerBase
from .engine import emit


class StepStats(StatLoggerBase):
    def __init__(self, vllm_config, engine_index=0):
        self.enabled = bool(os.environ.get("W3_TRACE_DIR"))

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
        s, it = scheduler_stats, iteration_stats
        if not self.enabled or s is None:
            return
        pc, spec = s.prefix_cache_stats, s.spec_decoding_stats
        emit(
            "engine_stats",
            step=s.step_counter,
            running=s.num_running_reqs,
            waiting=s.num_waiting_reqs,
            kv_usage=s.kv_cache_usage,
            prefix_queries=pc.queries if pc else None,
            prefix_hits=pc.hits if pc else None,
            prefix_reset=pc.reset if pc else None,
            drafts=spec.num_drafts if spec else None,
            draft_tokens=spec.num_draft_tokens if spec else None,
            accepted_tokens=spec.num_accepted_tokens if spec else None,
            preempted=it.num_preempted_reqs if it else None,
        )

    def log_engine_initialized(self):
        if self.enabled:
            emit("engine_initialized")

    def log(self):
        pass
