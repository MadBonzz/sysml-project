"""One CPU MiniLM session. Concurrent arrivals can share a forward pass."""

from concurrent.futures import Future
from pathlib import Path
import os
import queue
import threading
import time
import numpy as np


class OnnxEncoder:
    def __init__(self, directory, pad):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        options = ort.SessionOptions()
        if hasattr(os, "sched_getaffinity"):
            options.intra_op_num_threads = len(os.sched_getaffinity(0))
        self.model = ort.InferenceSession(
            str(Path(directory) / "onnx/model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = [item.name for item in self.model.get_inputs()]

    def batch(self, questions):
        tokens = self.tokenizer.encode_batch([self.prompt + q for q in questions])
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        lengths = mask.sum(axis=1)
        fields = dict(input_ids=np.array([t.ids for t in tokens], dtype=np.int64), attention_mask=mask)
        vectors = self.embed(tokens, fields, lengths)
        inputs = [dict(token_ids=t.ids[:int(n)], token_count=int(n), truncated=bool(t.overflowing))
                  for t, n in zip(tokens, lengths)]
        return vectors, inputs

    def __call__(self, question):
        return self.batch([question])[0][0]


class MiniLM(OnnxEncoder):
    prompt = ""

    def __init__(self, directory):
        super().__init__(directory, "[PAD]")

    def embed(self, tokens, fields, lengths):
        # all-MiniLM-L6-v2 embeds raw English text; chat or instruction wrappers distort the input.
        fields["token_type_ids"] = np.array([t.type_ids for t in tokens], dtype=np.int64)
        hidden, = self.model.run(["last_hidden_state"], {name: fields[name] for name in self.inputs})
        vectors = []
        for row, mask in zip(hidden, fields["attention_mask"]):
            pooled = row[mask.astype(bool)].mean(axis=0)
            vectors.append(pooled / np.linalg.norm(pooled))
        return vectors


class Q4(OnnxEncoder):
    prompt = "Instruct: Retrieve analytical questions that request the same SQL operations and filters.\nQuery:"

    def __init__(self, directory):
        super().__init__(directory, "<|endoftext|>")
        self.output = self.model.get_outputs()[0].name

    def embed(self, tokens, fields, lengths):
        fields["position_ids"] = np.maximum(fields["attention_mask"].cumsum(axis=1) - 1, 0)
        empty = np.empty((len(tokens), 8, 0, 128), dtype=np.float32)
        fields.update({name: empty for name in self.inputs if name.startswith("past_key_values.")})
        hidden, = self.model.run([self.output], {name: fields[name] for name in self.inputs})
        pooled = hidden[np.arange(len(tokens)), lengths - 1]
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


class BatchEncoder:
    def __init__(self, model, trace, max_batch=16):
        if max_batch < 1:
            raise ValueError("batch size must be positive")
        self.model, self.trace, self.max_batch = model, trace, max_batch
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def encode_task(self, task_id, question):
        future = Future()
        self.queue.put((task_id, question, time.monotonic_ns(), future))
        return future.result()

    def _serve(self):
        while (first := self.queue.get()) is not None:
            batch = [first]
            closing = False
            while len(batch) < self.max_batch:
                try:
                    item = self.queue.get_nowait()
                    if item is None:
                        closing = True
                        break
                    batch.append(item)
                except queue.Empty:
                    break
            started = time.monotonic_ns()
            try:
                vectors, inputs = self.model.batch([row[1] for row in batch])
                self.trace.emit(
                    "embedding_batch",
                    task_ids=[r[0] for r in batch],
                    queued_ns=[r[2] for r in batch],
                    started_ns=started,
                    ended_ns=time.monotonic_ns(),
                    inputs=inputs,
                )
                for row, vector in zip(batch, vectors, strict=True):
                    row[3].set_result(vector)
            except Exception as exc:
                for row in batch:
                    if not row[3].done():
                        row[3].set_exception(exc)
            if closing:
                break

    def close(self):
        # Caller first joins all request handlers / driver tasks.
        self.queue.put(None)
        self.thread.join()
