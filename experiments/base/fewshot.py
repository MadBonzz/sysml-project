"""Prepare one deterministic MiniLM ranking per question for paired order comparisons."""
import argparse
import hashlib
import json
from pathlib import Path


DEMO_INSTRUCTIONS = (
    "Five worked examples follow. Each starts with a user question and ends with a final SQL answer. "
    "Some examples include tool calls; [truncated] marks a tool result omitted from the example. "
    "After the fifth example, answer the new user question using the schema below and the tools available to you. "
    "The 15-reply budget begins with that new question."
)

def messages_for(example, content):
    messages = example["messages"]
    if messages[0]["role"] == "system":  # Older standalone teacher exports.
        messages = messages[1:]
    if messages[0]["role"] != "user":
        raise ValueError(f"Missing demonstration question: {example['qid']}")
    if content == "compact":
        return [messages[0], messages[-1]]
    output = []
    for message in messages:
        msg = dict(message)
        if content == "truncated" and msg["role"] == "tool":
            msg["content"] = "[truncated]"
        if msg.get("tool_calls"):
            msg["tool_calls"] = [dict(c, id=f"{example['qid']}-{c['id']}") for c in msg["tool_calls"]]
        if "tool_call_id" in msg:
            msg["tool_call_id"] = f"{example['qid']}-{msg['tool_call_id']}"
        output.append(msg)
    return output


class FewShot:
    def __init__(self, bank, plan, order, k=5):
        if k not in (3, 5):
            raise ValueError("Expected three or five worked examples")
        self.k = k
        self.instructions = (DEMO_INSTRUCTIONS if k == 5 else
                             DEMO_INSTRUCTIONS.replace("Five worked", "Three worked").replace("the fifth", "the third"))
        self.plan = json.loads(Path(plan).read_bytes())
        raw = Path(bank).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.plan["bank_sha256"]:
            raise ValueError("Teacher bank differs from the ranking plan")
        self.messages = {r["qid"]: messages_for(r, self.plan["content"]) for r in map(json.loads, raw.splitlines())}
        self.order = order

    def select(self, record):
        selection = self.plan["questions"][record["question"]]
        picked = selection["selected"][:self.k]
        if len(set(picked)) != self.k or picked != selection["ranked"][:self.k]:
            raise ValueError("Selected examples differ from the top-ranked examples")
        ordered = sorted(picked) if self.order == "canonical" else picked
        messages = [m for example in ordered for m in self.messages[example]]
        return messages, dict(order=self.order, ranked=selection["ranked"], scores=selection["scores"],
                              selected=picked, combination=sorted(picked), presented=ordered)


def prepare(args):
    import numpy as np
    from encoder import MiniLM
    raw = args.bank.read_bytes()
    examples = sorted(map(json.loads, raw.splitlines()), key=lambda r: r["qid"])
    if len({r["qid"] for r in examples}) != 20:
        raise ValueError("Expected twenty distinct teacher IDs")
    import itertools
    with args.stream.open() as f:
        records = list(map(json.loads, itertools.islice(f, args.n)))
    if len(records) != args.n:
        raise ValueError("Incomplete workload")
    questions = list(dict.fromkeys(r["question"] for r in records))
    model = MiniLM(args.model)
    teacher_vecs = np.asarray(model.batch([r["question"] for r in examples])[0])
    plan = dict(content=args.content, bank_sha256=hashlib.sha256(raw).hexdigest(),
                encoder_revision=(args.model/"REVISION").read_text().strip(), questions={})
    for start in range(0, len(questions), 16):
        batch = questions[start:start+16]
        vecs, _ = model.batch(batch)
        for question, vector in zip(batch, vecs):
            scores = teacher_vecs @ vector
            indices = np.argsort(-scores, kind="stable")
            ranked = [examples[i]["qid"] for i in indices]
            plan["questions"][question] = dict(ranked=ranked, scores=[float(scores[i]) for i in indices],
                                               selected=ranked[:5])
    args.out.write_text(json.dumps(plan))
    print(f"Prepared {len(questions)} distinct questions, {args.n} tasks, 20 candidates, top five")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("bank", "model", "stream", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--content", choices=["full", "truncated", "compact"], required=True)
    parser.add_argument("--n", required=True, type=int)
    prepare(parser.parse_args())
