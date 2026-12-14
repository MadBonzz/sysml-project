"""Keep the original Qwen gate, then distinguish Granite wins from joint failures."""
import json
import os
from pathlib import Path
import sys
from collections import Counter
import numpy as np

D = Path(__file__).resolve().parent
src = D.parents[1] / "base"
sys.path[:0] = [str(src), str(D.parent), str(D.parent / "split_pool")]
from train_tier import fit
from router import Router


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def main():
    q, g, vectors = map(read, ("qwen", "granite", "vectors"))
    assert set(q) == set(g) == set(vectors) and len(q) == 200
    failures = [i for i in vectors if not q[i]["correct"]]
    x = np.asarray([vectors[i] for i in failures])
    y = np.asarray([int(g[i]["correct"]) for i in failures])
    assert len(y) == 121 and sum(y) == 33
    w, b = fit(x, y)
    model = read("classifier")
    model["conditional_granite"] = dict(weights=w.tolist(), bias=b, threshold=.5)
    (D / "balance_classifier.json").write_text(json.dumps(model, indent=2))
    successes = [i for i in vectors if q[i]["correct"]]
    w, b = fit(np.asarray([vectors[i] for i in successes]),
               np.asarray([int(g[i]["correct"]) for i in successes]))
    model["granite_given_success"] = dict(weights=w.tolist(), bias=b, threshold=.5)
    (D / "dynamic-balance_classifier.json").write_text(json.dumps(model, indent=2))
    os.environ.pop("W3_DYNAMIC_POLICY", None)
    os.environ["W3_POOL"] = "mixed"
    for variant in ("balance", "gain"):
        os.environ["W3_TIER_CLASSIFIER"] = str(D / (variant + "_classifier.json"))
        router = Router(lambda i: np.asarray(vectors[i]))
        counts = Counter()
        for i in vectors:
            a = router.assign(i, i)
            worker = a["worker"]
            assert a["tier"] == ("qwen" if worker < 2 else "granite")
            assert router.assign(i, i)["worker"] == worker
            if a["reason"] == "predicted_neither_least_loaded":
                assert a["active_before"][worker] == min(a["active_before"])
                counts["balance"] += 1
            else:
                counts[a["tier"]] += 1
        assert counts["qwen"] and counts["granite"] and bool(counts["balance"]) == (variant == "balance")
        for i in vectors:
            router.finish(i)
        assert sum(router.load) == 0
        print(variant, "training-set smoke check", counts)


if __name__ == "__main__":
    main()
