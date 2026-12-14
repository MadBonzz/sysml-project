"""Offline paired routing. Run from the repository root with NumPy."""
import json
import sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from train_tier import fit


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def main():
    rows = [json.loads(line) for line in (D / "stream.jsonl").read_text().splitlines()]
    ids = [r["qid"] for r in rows]
    family = np.array([r["template_id"] for r in rows])
    vectors, qwen, granite = map(read, ["vectors", "qwen", "granite"])
    assert set(ids) == set(vectors) == set(qwen) == set(granite) and len(set(ids)) == 200
    x = np.array([vectors[k] for k in ids])
    q, g = [np.array([int(m[k]["correct"]) for k in ids]) for m in (qwen, granite)]
    tq, tg = [np.array([m[k]["latency_s"] for k in ids], float) for m in (qwen, granite)]
    assert np.all(np.isfinite(tq)) and not g[np.isnan(tg)].any()
    idx = np.arange(len(ids))
    results, predictions = {}, {}
    for name, tests in [
        ("family", [idx[family == f] for f in np.unique(family)]),
        ("instance", [[i] for i in idx]),
        ("batch2", [idx[100:]])]:
        old, advantage, gap = np.full((3, len(ids)), np.nan)
        for test in tests:
            train = np.ones(len(ids), bool)
            train[test] = False
            if name == "family":
                assert not set(family[test]) & set(family[train])
            for scores, target in [(old, q), (advantage, q-g)]:
                w, b = fit(x[train], target[train])
                scores[test] = x[test] @ w + b
            gap[test] = np.nanmedian(tg[train]) - np.median(tq[train])
        valid = np.isfinite(old)
        assert valid.sum() == (100 if name == "batch2" else 200)
        policies = {"qwen": valid, "granite": ~valid, "original": old >= .5,
                    "gain": advantage >= 0}
        for cost in (7200, 3600, 1800):
            policies[f"gain_{cost}"] = advantage + gap/cost >= 0
        # Diagnostic only. Match the old Granite count by ranking held-out scores.
        matched = valid.copy()
        k = int((old < .5).sum())
        matched[np.argsort(advantage)[:k]] = False
        policies["matched"] = matched
        results[name] = {}
        predictions[name] = {ids[i]: dict(old=old[i], qwen_advantage=advantage[i],
                                         gap_s=gap[i]) for i in idx[valid]}
        for policy, pick in policies.items():
            y = np.where(pick, q, g)[valid]
            t = np.where(pick, tq, tg)[valid]
            results[name][policy] = dict(n=len(y), correct=int(y.sum()),
                granite=int((valid & ~pick).sum()), answered=int(np.isfinite(t).sum()),
                granite_only_captured=int((valid & ~pick & (g>q)).sum()),
                qwen_only_lost=int((valid & ~pick & (q>g)).sum()),
                neither_to_granite=int((valid & ~pick & (q+g==0)).sum()),
                median_s=float(np.nanmedian(t)), mean_s=float(np.nanmean(t)))
            print(name, policy, *[round(v,1) for v in results[name][policy].values()])
            base = policies["original"]
            bt = np.where(base, tq, tg)[valid]
            common = np.isfinite(bt) & np.isfinite(t)
            diff = y - np.where(base, q, g)[valid]
            results[name][policy].update(common=int(common.sum()),
                common_medians=[float(np.median(a[common])) for a in (bt, t)],
                wins=int(sum(diff>0)), losses=int(sum(diff<0)))
    assert results["family"]["original"]["correct"] == read("summary")["simulated_correct"]
    w, b = fit(x, q-g)
    classifier = dict(encoder="all-MiniLM-L6-v2", weights=w.tolist(), bias=b,
                      score_name="qwen_minus_granite", seconds_per_correct=3600,
                      threshold=float((np.median(tq)-np.nanmedian(tg))/3600))
    for key, value in [("gain_results", results), ("gain_predictions", predictions),
                       ("gain_classifier", classifier),
                       ("gain_only_classifier", dict(classifier, threshold=0, seconds_per_correct=None))]:
        (D / (key+".json")).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
