"""Select the model using a fitted MiniLM classifier or the original pilot rule."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import math
import time


class BusyRates:
    """Exponentially decay completed work and exposure in busy seconds only."""
    def __init__(self):
        self.previous = time.monotonic()
        self.busy = [0.] * 4
        self.completed = [0.] * 4

    def update(self, active, released=None):
        now = time.monotonic()
        elapsed = now - self.previous
        self.previous = now
        decay = math.exp(-elapsed / 180.)
        for i, n in enumerate(active):
            if n:
                self.busy[i] = decay * self.busy[i] + 180. * (1 - decay)
                self.completed[i] *= decay
        if released is not None:
            self.completed[released] += 1
        # Paired calibration runs, 60 busy seconds of prior exposure.
        return [(self.completed[i] + 60. / prior) / (self.busy[i] + 60.)
                for i, prior in enumerate((7.5, 7.5, 52., 52.))]


def pick_dynamic(policy, ranked, active, rates, decision):
    backlog = [a/r for a,r in zip(active, rates)]
    projected = [(a+1)/r for a,r in zip(active, rates)]
    tier = decision["tier"]
    decision.update(rates_per_s=rates, backlog_s=backlog, projected_s=projected,
                    dynamic_policy=policy, initial_tier=tier)
    if policy == "gain":
        model = load_classifier(os.environ["W3_TIER_CLASSIFIER"])
        diff = min(backlog[2:]) - min(backlog[:2])
        threshold = model["threshold"] - diff / model["seconds_per_correct"]
        tier = "qwen" if decision["complexity_score"] >= threshold else "granite"
        decision.update(dynamic_threshold=threshold, extra_backlog_s=diff)
        reason = "dynamic_gain"
    elif policy == "balance":
        reason = "dynamic_" + decision["predicted_outcome"]
    else:
        raise ValueError(policy)
    choices = [i for i in ranked if tier == "balance" or (i >= 2) == (tier == "granite")]
    choices.sort(key=projected.__getitem__)
    decision["tier"] = "granite" if choices[0] >= 2 else "qwen"
    return choices, reason

FEATURES = {
    "ranking": r"\b(rank(?:ed|ing)?|top|bottom|percentile|quartile|decile|ties)\b",
    "comparison": r"\b(versus|vs|ratio|proportion|percentage|percent|share|compared|difference|relative)\b",
    "temporal": r"\b(consecutive|preceding|previous|prior|rolling|cumulative|moving average|year.over.year|quarter.over.quarter)\b",
    "nested": r"\b(above average|below average|exceeds? the average|greater than the average|more than once|at least twice|never|no orders|not exists|except|anti.join)\b",
    "relational": r"\b(self.join|intersect|union|cross.channel|both|across channels)\b",
}

@lru_cache(maxsize=1)
def load_classifier(path):
    data = json.loads(Path(path).read_text())
    if data["encoder"] != "all-MiniLM-L6-v2" or len(data["weights"]) != 384:
        raise ValueError("Tier classifier requires MiniLM embeddings")
    return data


def predict(question, embedding=None):
    path = os.getenv("W3_TIER_CLASSIFIER")
    if path:
        model = load_classifier(path)
        score = float(embedding @ model["weights"] + model["bias"])
        tier = "qwen" if score >= model["threshold"] else "granite"
        details = {}
        if "granite_given_success" in model and tier == "qwen":
            gate = model["granite_given_success"]
            conditional = float(embedding @ gate["weights"] + gate["bias"])
            details["granite_given_qwen_success"] = conditional
            details["predicted_outcome"] = "qwen_only"
            if conditional >= gate["threshold"]:
                details["predicted_outcome"] = "both"
                tier = "balance"
        if "conditional_granite" in model and tier == "granite":
            gate = model["conditional_granite"]
            conditional = float(embedding @ gate["weights"] + gate["bias"])
            details["granite_given_qwen_failure"] = conditional
            details["predicted_outcome"] = "granite_only"
            if conditional < gate["threshold"]:
                details["predicted_outcome"] = "neither"
                tier = "balance"
        return score, [model.get("score_name", "qwen_success_score")], tier, details
    cues = [name for name, pattern in FEATURES.items() if re.search(pattern,question,re.I)]
    score = len(cues) + int(len(question.split()) >= 80)
    return score, cues, "granite" if score >= 2 else "qwen", {}


def estimate(question, embedding=None):
    return predict(question, embedding)[:3]

