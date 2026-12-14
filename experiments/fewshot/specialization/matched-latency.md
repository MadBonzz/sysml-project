# Matched latency comparisons

Each question was answered in both runs in its comparison. Each cell shows first setup → second setup. End-to-end latency stops at the final SQL reply, before grading. Server TTFT includes scheduler wait and scheduled-to-first-token time. The calls were nonstreaming, so client-observed first-token timestamps are unavailable. The main TTFT metric averages successful model calls within each question. TPOT divides total generation milliseconds by total post-first-token intervals within each question, using calls with at least two output tokens. Percentiles are computed across questions with linear interpolation. The question-level TTFT and TPOT have different units and cannot be added to get task latency.

## Arrival to final SQL reply (s)

| Comparison | Matched questions | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Random baseline → semantic routing | 918 | 55.04 → 46.28 | 24.84 → 16.31 | 194.83 → 200.72 | 367.09 → 362.85 |
| Semantic routing → preformatted cache reuse | 938 | 46.65 → 22.13 | 16.38 → 9.25 | 199.67 → 63.81 | 345.40 → 263.24 |
| Cache reuse alone → canonical few-shot | 697 | 21.37 → 153.89 | 8.69 → 85.44 | 55.80 → 508.02 | 301.12 → 648.88 |
| Similarity-order → canonical-order few-shot | 589 | 131.47 → 137.64 | 74.08 → 70.24 | 430.29 → 477.74 | 663.93 → 651.76 |

## Server TTFT per model call, queue included (s)

| Comparison | Matched questions | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Random baseline → semantic routing | 918 | 0.41 → 0.45 | 0.13 → 0.11 | 1.99 → 3.24 | 4.24 → 6.15 |
| Semantic routing → preformatted cache reuse | 938 | 0.46 → 0.10 | 0.11 → 0.09 | 3.21 → 0.23 | 6.13 → 0.32 |
| Cache reuse alone → canonical few-shot | 697 | 0.09 → 20.81 | 0.08 → 10.84 | 0.20 → 78.50 | 0.29 → 103.35 |
| Similarity-order → canonical-order few-shot | 589 | 15.17 → 17.21 | 3.45 → 6.99 | 68.41 → 64.99 | 93.78 → 102.76 |

## TPOT after the first token (ms/token)

| Comparison | Matched questions | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Random baseline → semantic routing | 918 | 17.25 → 13.10 | 12.74 → 10.39 | 46.75 → 32.09 | 64.48 → 51.33 |
| Semantic routing → preformatted cache reuse | 938 | 13.20 → 9.89 | 10.47 → 9.09 | 32.53 → 19.26 | 52.56 → 24.55 |
| Cache reuse alone → canonical few-shot | 697 | 9.88 → 40.67 | 9.22 → 32.73 | 18.52 → 96.27 | 24.58 → 119.42 |
| Similarity-order → canonical-order few-shot | 589 | 35.73 → 39.05 | 30.42 → 31.24 | 86.35 → 93.38 | 102.37 → 119.71 |

## First model call only, queue-inclusive TTFT (s)

| Comparison | Matched questions | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Random baseline → semantic routing | 918 | 0.34 → 0.31 | 0.04 → 0.04 | 1.34 → 0.42 | 8.50 → 10.53 |
| Semantic routing → preformatted cache reuse | 938 | 0.30 → 0.06 | 0.04 → 0.04 | 0.40 → 0.14 | 10.18 → 0.41 |
| Cache reuse alone → canonical few-shot | 697 | 0.05 → 16.48 | 0.04 → 7.23 | 0.14 → 69.42 | 0.39 → 88.92 |
| Similarity-order → canonical-order few-shot | 589 | 12.23 → 13.68 | 1.64 → 3.02 | 60.47 → 52.06 | 85.96 → 89.21 |

## Cumulative server TTFT across calls (s)

| Comparison | Matched questions | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Random baseline → semantic routing | 918 | 3.37 → 3.96 | 0.92 → 0.72 | 16.89 → 26.50 | 39.50 → 68.42 |
| Semantic routing → preformatted cache reuse | 938 | 3.98 → 0.79 | 0.73 → 0.57 | 26.50 → 2.21 | 68.18 → 3.94 |
| Cache reuse alone → canonical few-shot | 697 | 0.70 → 89.06 | 0.49 → 36.31 | 1.99 → 344.23 | 4.23 → 485.41 |
| Similarity-order → canonical-order few-shot | 589 | 59.08 → 76.59 | 14.53 → 22.23 | 267.15 → 307.51 | 373.28 → 499.60 |

## Scheduled-to-first-token time per model call (s)

| Comparison | Matched questions | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Random baseline → semantic routing | 918 | 0.16 → 0.14 | 0.12 → 0.10 | 0.41 → 0.38 | 0.57 → 0.62 |
| Semantic routing → preformatted cache reuse | 938 | 0.14 → 0.10 | 0.10 → 0.09 | 0.39 → 0.22 | 0.61 → 0.31 |
| Cache reuse alone → canonical few-shot | 697 | 0.09 → 0.85 | 0.08 → 0.73 | 0.18 → 1.77 | 0.28 → 3.84 |
| Similarity-order → canonical-order few-shot | 589 | 0.74 → 0.79 | 0.68 → 0.67 | 1.58 → 1.65 | 1.95 → 3.85 |
