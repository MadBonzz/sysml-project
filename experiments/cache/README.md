# SQL cache and retrieval

Use the [common runner](../../README.md#launch-one-profile) with the names in [profiles.toml](profiles.toml). Look up cached SQL through the catalog tool. An execution hit requires a reusable completed result. The two events have different denominators.

| Profile | Intervention | Correct / 1,000 | Median | DB hit |
|---|---|---:|---:|---:|
| semantic | Reference | 130 | 16.6 s | 15.55% |
| gold100 | Seed early cache entries with verified SQL and rows | 195 | 15.7 s | 15.52% |
| preformat | Prepare reusable text on CPU | 103 | 9.3 s | 18.23% |
| substitution | Later three-shot reference | 229 | 95.5 s | 1.84% |
| broad-cache | Admit deterministic read-only CTEs and parsed keys | 234 | 107.2 s | 4.54% |
| timeout90 | Increase agent SQL timeout from 60 to 90 seconds | 217 | 101.1 s | 4.80% |

Gold seeding and preformatting were separate branches. For `gold100` [prepare the matching gold file](../base/REPRODUCE.md#prepare-gold-references) before GPU allocation. Treat this as a diagnostic with privileged labels. Compare questions 101–1,000 for downstream effects. See the [gold study](gold/report.pdf).

`vram-staging` was stopped after 337 arrivals. Optional search terms often required fresh retrieval. The [CPU formatting study](preformat/report.pdf) instead reused formatted entries and still performed selection when requested. Concurrency changes the contents of live catalogs, which limits causal attribution.

The later runs use [three demonstrations](../fewshot/). Broader admission helped cache reuse. A timed-out call still leaves no successful row to reuse. The higher timeout had little effect on the hit rate. `broad-cache-40` also changes the arrival rate.
