"""Write the cross-run table from stored measurements, without launching the agents."""
import csv
import gzip
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "base"))
from eval import profiles, score


def collect():
    inventory = {}
    for directory in (HERE, HERE.parent / "mixed/results"):
        with (directory / "index.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                inventory[row["run"]] = row
    data = []
    for name, profile in profiles().items():
        if not profile["run"]:
            continue
        result = score(profile)
        key = result.pop("published_run")
        row = inventory.pop(key, None)
        if row:
            assert result["correct"] == int(row["correct_final_sql"])
            assert result["answered"] == int(row["answered"])
            assert result["arrivals"] == int(row["arrivals"])
            result["terminal"] = int(row["terminal"])
        else:
            result["arrivals"] = result["terminal"] = result["planned"]
        data.append(dict(profile=name, run=key, **result))
    for run, item in inventory.items():
        with gzip.open(HERE.parent / "mixed/results" / (run + ".csv.gz"), "rt", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == int(item["arrivals"])
        times = [float(r["latency_s"]) for r in rows if r["status"] == "answered"]
        correct = sum(int(r["correct_final_sql"]) for r in rows)
        assert len(times) == int(item["answered"]) and correct == int(item["correct_final_sql"])
        pct = statistics.quantiles(times, n=100, method="inclusive") if len(times)>1 else None
        result = dict(run=run, planned=len(rows), arrivals=len(rows), terminal=int(item["terminal"]),
                      answered=len(times), correct=correct, accuracy_pct=round(100*correct/len(rows), 2),
                      median_s=round(statistics.median(times), 2), mean_s=round(statistics.mean(times), 2))
        for n in (90,95,99):
            result[f"p{n}_s"] = round(pct[n-1],2) if pct else None
        if run == "retry-one":
            result["profile"] = "isolated retry"
        elif "paired" in run:
            result["profile"] = "paired-" + run.split("-")[2]
        else:
            result["profile"] = "cancelled static " + run.split("-")[2]
        data.append(result)
    return sorted(data,key=lambda r:r["run"])


if __name__ == "__main__":
    fields = "run profile planned arrivals terminal answered correct accuracy_pct median_s mean_s p90_s p95_s p99_s source".split()
    with (HERE / "summary.csv").open("w",newline="",encoding="utf8") as out:
        writer = csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        for row in collect():
            row.setdefault("source","task CSV")
            writer.writerow(row)
