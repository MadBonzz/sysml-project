# W3 implementation

Start with the [project results and evaluation walkthrough](../../README.md). All maintained experiment profiles use the same entry point, [eval.py](eval.py), and the same [node launcher](run_node.sbatch).

| Responsibility | Source |
|---|---|
| Resolve settings, validate inputs and score a published replay | [eval.py](eval.py) and [defaults](profiles.toml) and the profiles.toml in each [experiment](../) |
| Stage dependencies and the pinned upstream DuckDB agent | [setup_eval.sh](setup_eval.sh) |
| Encode questions with MiniLM or Q4 and assign incoming tasks | [router.py](router.py), [encoder.py](encoder.py) |
| Schedule arrivals, drive turns and grade final SQL | [run_agents.py](run_agents.py) |
| Cache SQL results and retrieve related queries | [sql_context.py](sql_context.py) |
| Select demonstrations and protect reusable token prefixes | [fewshot.py](fewshot.py), [build_layouts.py](build_layouts.py), [admission.py](w3trace/admission.py) |
| Capture engine and speculative decoding events | [w3trace/](w3trace/) |
| Route across models or separate prefill and decode | [mixed/split_pool/](../mixed/split_pool/) |
| Export per-task results | [export_december_runs.py](export_december_runs.py), [export_task_outcomes.py](export_task_outcomes.py) |

See the [reproduction guide](REPRODUCE.md) for frozen replays and the [design notes](DESIGN.md) for the original proposals, trace fields and cold-start study.
