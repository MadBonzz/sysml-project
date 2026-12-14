# How the experiments evolved

Read the rows in order to follow the research. The profiles in each folder inherit from [one set of defaults](base/profiles.toml). [Setup and commands](../README.md#run-an-evaluation) apply to all W3 studies. [Full analysis](agent_summary.md) and [all measured profiles](results/summary.csv) provide the numbers behind the decisions.

## 1. What can agents share?

**Shourya’s [PostgreSQL and Redis experiments](postgres/)** used a controlled CH workload with overlapping reads and writes. The [replay audit](postgres/results/low-concurrency-20261104/rq2-rq3-audit.json) recorded 432,000 operations in 216 trials. The work separated invalidation, proactive refresh and eviction. The later W3 studies hold the databases fixed so freshness is no longer a changing variable.

**Uday’s [cache-aware agent study](https://github.com/heyuday/sysml-project/tree/30a27f26c8d98e1fdbc29e3564fc5a5e2cb1c6d7)** gave four agents four wordings of a task. Followers could inspect earlier SQL and rerun it verbatim. On the sequential PostgreSQL SF10 Q9 workload, mean follower time fell from 26.5 to 3.7 seconds. A restrictive SELECT check excluded many Q2 queries. Both the catalog tool and the eligibility problem reappear below. See the linked repository for the agent implementation, cloud setup and individual traces.

**Aryan’s [serving experiments](https://github.com/KilroyHere/dbkv/blob/b66e34a024f0e0a383273d7f6b3f92f054c08974/results/phase2_gateway.md)** explored how concurrent agent turns compete for GPU time. At 250 tasks/minute the earlier gateway raised throughput from 105 to 199 tasks/minute. This motivated measuring completed work, time to reply and correctness separately.

## 2. A common SQL workload

Aryan’s [W3 baseline](https://github.com/KilroyHere/dbkv/blob/b66e34a024f0e0a383273d7f6b3f92f054c08974/results/p1_baseline.md) used one tensor-parallel Qwen3-32B across four GPUs. Stock serving peaked around 55 tasks/minute. In [Phase 2](https://github.com/KilroyHere/dbkv/blob/b66e34a024f0e0a383273d7f6b3f92f054c08974/results/p2_summary.md), suffix decoding cut median latency by 54–57% on four of five seeds at 60/minute. EXPLAIN-based scheduling reduced SF100 median latency on both measured seeds. Gateway throughput gains did not reliably increase correct completions.

The experiments here reuse W3’s executable gold SQL, agent loop, schemas and Poisson arrivals. They replace that single 32B instance with four independent workers. The [first 1,000 tasks](fewshot/published/pilot-original.jsonl.gz) are drawn from the seed-0 stream. The later [3,000-task variants](workloads/) use expanded families. Do not pool these populations.

## 3. From lower latency to higher accuracy

| Study | What changed and why the next experiment followed |
|---|---|
| [Worker specialization](routing/) | Mean embedding similarity grouped related tasks. Median latency fell, but p95 increased. We examined the SQL tool path. |
| [Reuse and cache quality](cache/) | Preformatting saved time. Seeding verified results improved correctness, raising the question of whether ordinary demonstrations could teach useful SQL patterns. |
| [Few-shot retrieval](fewshot/) | Examples increased answer quality and prompt length. We reduced five to three, ordered them consistently, protected popular prefixes and substituted close resident combinations. |
| [SQL admission revisited](cache/) | Many repeated CTEs bypassed the broker. Broader keys helped reuse. Raising the timeout to 90 seconds added little reuse. |
| [Reasoning and model size](models/) | We compared longer reasoning, Granite, 14B and lower arrival rates. Qwen often produced SQL directly. Granite used longer tool trajectories. |
| [Repetition and serving](workloads/) | More repetitions did not consistently increase prefix reuse. Splitting prefill and decode or pairing models introduced new bottlenecks. |
| [Embedding scope](embeddings/) | The larger Q4 encoder improved prefix reuse, but the MiniLM control remained faster and more accurate. |
| [Aditya’s placement and repair studies](aditya/) | Prompt position changed prefix reuse. EXPLAIN and schema feedback recovered some errors at a tail-latency cost. |
| [Learned model selection](mixed/) | The paired study trained on 200 separate questions. Live runs showed why queue length alone misprices work on a slower backend. |

## 4. Reading results

Each user task stays on its assigned worker. A task may generate several requests to the model and database. First-turn prefix hits measure reusable prompt tokens. SQL hits measure reusable database results. Accepted suffix tokens measure verified speculative decoding. Their denominators differ.

Use the [33-run index](results/index.csv) for the initial campaign, [Aditya’s eight summaries](aditya/full_experiment_summary.json) for his extension and [the paired and mixed index](mixed/results/index.csv) for calibration, the isolated retry, cancelled runs and final replays. Earlier deadlines and Slurm limits can censor the slowest answers. Compare latency on matched question IDs when coverage differs.
