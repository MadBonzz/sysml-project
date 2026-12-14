# Question-level results for the Perlmutter W3 campaign

[summary.csv](summary.csv) collects 50 measurement records. These include the original 33 runs, Aditya’s eight published summaries, four calibration batches, an isolated retry, two cancelled static policies and two completed dynamic policies. Each calibration question was evaluated with both models. The retry is a separate attempt, not a new training question. Regenerate this file with `python experiments/results/summarize.py`. The script checks answer and success counts against both run inventories.

Use the terminal and answered columns to identify partial coverage. Accuracy is correct SQL divided by arrivals. For the interrupted VRAM pilot only 337 of 1,000 planned tasks arrived. Historical cancelled runs are unsuitable for latency rankings. The newest [mixed task and routing exports](../mixed/results/) include full terminal records and timing fields. Aditya’s [published JSON](../aditya/full_experiment_summary.json) supplies reported aggregate metrics.

## Original campaign

[index.csv](index.csv) lists one row per trace directory with benchmark arrivals. The 33 runs contain 42,337 arrivals, including the interrupted staging run and failed or timed-out model runs. A Slurm allocation can contain several arms, so use the full run name as the key. Question IDs can repeat across runs.

[metrics/](metrics/) contains one compressed CSV per run. Each row gives the workload question ID, terminal status, worker, correct-final-SQL flag, arrival-to-final-reply latency in seconds, turn count, token counters and recorded database timing. The final column contains the generated SQL for answered questions. Unfinished arrivals retain their own rows. Only an answered task can contribute a correct final SQL. Latency is blank for other statuses. Turn-level counters are summed only when all recorded turns provide the field. The timing and token columns describe the schedule that actually ran.

The team archive at `/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k/task-outcomes/` also contains a compressed JSONL for each run with the generated SQL, grader outcome, per-turn measurements and recorded timestamps. [SHA256SUMS](SHA256SUMS) covers the shared JSONLs, public metrics files and index. The [exporter](../base/export_task_outcomes.py) accepts the parent directory of raw trace directories and an output directory.

The [December launcher sources](december-launch-sources.tar.gz) retain the Python, shell and Slurm files under their original lane names for the model, repeat-factor, embedding and serving-topology experiments. Extract into a staging directory to inspect a historical version. The [reproduction guides](../base/REPRODUCE.md) identify the required databases, runtime environments, models and plans.
