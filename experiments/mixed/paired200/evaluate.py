"""Compare the frozen first router and matched training sizes on held-out W3 families."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_tier import fit, train

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "paired100"
SECOND = HERE / "batch2"


def read(directory, name):
    return json.loads((directory / f"{name}.json").read_text())


def combine():
    rows = []
    seen = set()
    for directory in (FIRST, SECOND):
        batch = list(map(json.loads, (directory / "stream.jsonl").read_bytes().splitlines()))
        if len(batch) != 100:
            raise ValueError("Each batch must contain 100 tasks")
        for row in batch:
            identities = {("text", " ".join(row["question"].casefold().split())),
                          ("sql", " ".join(row["gold_sql"].casefold().split())),
                          ("params", row["template_id"], json.dumps(row["params"], sort_keys=True))}
            if identities & seen:
                raise ValueError(f"Reused calibration instance {row['qid']}")
            seen.update(identities)
            rows.append(row)
    ids = [row["qid"] for row in rows]
    data = {}
    for name in ("vectors", "qwen", "granite"):
        first, second = read(FIRST, name), read(SECOND, name)
        if set(first) != set(ids[:100]) or set(second) != set(ids[100:]):
            raise ValueError(f"Unmatched data in {name}")
        data[name] = {**first, **second}
    for name, values in data.items():
        (HERE / f"{name}.json").write_text(json.dumps(values))
    (HERE / "stream.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows, ids, data


def evaluate():
    rows, ids, data = combine()
    x = np.array([data["vectors"][key] for key in ids])
    q, g = [np.array([int(data[name][key]["correct"]) for key in ids]) for name in ("qwen", "granite")]
    old = read(FIRST, "classifier")
    frozen = x[100:] @ old["weights"] + old["bias"] >= old["threshold"]
    train(HERE)
    held = read(HERE, "heldout_predictions")
    new = np.array([held[key]["tier"] == "qwen" for key in ids])
    def metrics(pick, qwen, granite):
        return dict(n=len(qwen), sent_qwen=int(pick.sum()), label_matches=int(sum(pick == qwen)),
                    correct=int(np.where(pick, qwen, granite).sum()),
                    recovered=int(sum(~pick & (qwen == 0) & (granite == 1))),
                    lost=int(sum(~pick & (qwen == 1) & (granite == 0))))
    report = dict(frozen_on_new=metrics(frozen, q[100:], g[100:]),
                  expanded_on_new=metrics(new[100:], q[100:], g[100:]),
                  expanded_all=metrics(new, q, g))
    # Deployment reuses template families. Exclude each evaluated instance
    # while allowing other W3 parameter settings from the same family.
    loo = np.empty(len(x), dtype=bool)
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        weights, bias = fit(x[keep], q[keep])
        loo[i] = x[i] @ weights + bias >= 0.5
    report["instance_holdout_new"] = metrics(loo[100:], q[100:], g[100:])
    report["instance_holdout_all"] = metrics(loo, q, g)
    # Hold out identical test families for both sizes. The smaller fit uses
    # 100 randomly sampled training instances per fold, repeated over 30 seeds.
    families = np.array([row["template_id"] for row in rows])
    small = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        picks = np.zeros(len(ids), dtype=bool)
        for family in np.unique(families):
            test = families == family
            sample = rng.choice(np.flatnonzero(~test), 100, replace=False)
            weights, bias = fit(x[sample], q[sample])
            picks[test] = x[test] @ weights + bias >= 0.5
        small.append(metrics(picks, q, g))
    report["matched_100_mean"] = {key: float(np.mean([v[key] for v in small])) for key in small[0]}
    report["matched_100_repeats"] = small
    (HERE / "comparison.json").write_text(json.dumps(report, indent=2))
    print({k:v for k,v in report.items() if k != "matched_100_repeats"})


if __name__ == "__main__":
    evaluate()
