"""Fit a linear Qwen-success classifier using the live router's MiniLM embeddings."""
import argparse
import json
from pathlib import Path
import numpy as np


def fit(x, labels):
    # Dual ridge regression with unpenalized intercept. Unit vectors, fixed lambda.
    center = x.mean(axis=0)
    centered = x - center
    alpha = np.linalg.solve(centered @ centered.T + np.eye(len(x)), labels - labels.mean())
    weights = centered.T @ alpha
    return weights, float(labels.mean() - center @ weights)


def train(directory):
    tasks = [json.loads(line) for line in (directory / "stream.jsonl").open()]
    ids = [row["qid"] for row in tasks]
    vectors = json.loads((directory / "vectors.json").read_text())
    outcomes = [json.loads((directory / f"{model}.json").read_text()) for model in ("qwen", "granite")]
    if not ids or len(set(ids)) != len(ids) or any(set(data) != set(ids) for data in [vectors, *outcomes]):
        raise ValueError("Expected unique matched questions, embeddings and paired outcomes")
    for model in outcomes:
        for key, result in model.items():
            if result["status"] not in ("answered", "no_sql", "max_turns", "llm_error:context"):
                raise ValueError(f"Review infrastructure failure at {key}: {result}")
    qwen, granite = [np.array([int(model[key]["correct"]) for key in ids]) for model in outcomes]
    x = np.array([vectors[key] for key in ids])
    if x.shape != (len(ids), 384) or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4):
        raise ValueError("Expected normalized 384-dimensional MiniLM vectors")
    families = np.array([row["template_id"] for row in tasks])
    if len(np.unique(families)) < 2:
        raise ValueError("Family holdout needs at least two template families")
    scores = np.empty(len(x))
    for family in np.unique(families):
        test = families == family
        weights, bias = fit(x[~test], qwen[~test])
        scores[test] = x[test] @ weights + bias
    choose_qwen = scores >= 0.5
    report = dict(both=int(sum(qwen & granite)), qwen_only=int(sum(qwen & (1-granite))),
                  granite_only=int(sum(granite & (1-qwen))), neither=int(sum((1-qwen) & (1-granite))),
                  out_of_fold_qwen=int(choose_qwen.sum()), label_matches=int(sum(choose_qwen == qwen)),
                  simulated_correct=int(np.where(choose_qwen, qwen, granite).sum()))
    weights, bias = fit(x, qwen)
    model = dict(encoder="all-MiniLM-L6-v2", weights=weights.tolist(), bias=bias, threshold=0.5)
    predictions = {key: dict(score=float(score), tier="qwen" if score >= 0.5 else "granite")
                   for key, score in zip(ids, scores)}
    for name, value in [("classifier", model), ("heldout_predictions", predictions), ("summary", report)]:
        (directory / f"{name}.json").write_text(json.dumps(value, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    train(parser.parse_args().directory)
