# W3 baseline and semantic routing comparison

Both runs replayed the same 1,000 W3 questions at 60 arrivals per minute. Random assignment used Perlmutter job 62253158. Semantic assignment used job 62253159. Both arms used four private GPU workers, SQL caching and live context retrieval, prefix KV caching, and suffix decoding.

## Local results

- [Word report](W3%20semantic%20routing%20report.docx) covers the experiment, findings, limitations and all 17 comparative figures.
- [Figure book](comparative-figures.pdf) contains the vector plots. The [figures directory](figures/) holds individual SVGs.
- [Analysis tables](tables/) include 100-question cohorts, per-worker cohorts, matched questions, GPU telemetry in 30-second bins, template distributions and similarity by worker pair.
- [Reduced data](comparison.json) contains the plot inputs, counts, paired summaries, engine join diagnostics and run settings.

The summary excludes the first 54 warmup arrivals. Paired answer latency uses the 866 post-warmup questions answered in both arms. Accuracy and the 60-second deadline use all 946 post-warmup questions. Trend figures include all 1,000 arrivals. GPU samples span first arrival through the last task outcome in each run.

## Data on Perlmutter

The full model, routing, tool, SQL-row, engine and GPU traces remain under `/pscratch/sd/s/sj945/w3-router/traces/62253158` and `/pscratch/sd/s/sj945/w3-router/traces/62253159`. Each trace directory includes its frozen code, model path and dependency versions. The remote analysis and compact outputs are under `/pscratch/sd/s/sj945/w3-router/posthoc-62253158-62253159`. The source stream is `/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3/streams/w3_mix_s0.jsonl`.

A checksum-backed export in `/pscratch/sd/s/sj945/w3-router/export-62253158-62253159-vfal_e81/w3-pilot.tar.gz` contains the raw run files, exact pilot stream with gold rows, run settings, workload provenance and a per-file SHA-256 manifest. Its SHA-256 is `50e209950fda0a1104e115c3a7eb74031e44b0a088abf865cbd32bca4a264820`. The local copy contains only analysis outputs and the report.
