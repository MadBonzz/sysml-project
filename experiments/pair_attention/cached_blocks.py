"""Offline pair-attention results and online assembly of a three-segment prefix."""
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
import time

import torch
from transformers import DynamicCache

from run import rr, residual


def block_keys(exp, triple, positions):
    segments = [-1, *triple]
    lengths = [len(exp.s), *(len(exp.examples[i]) for i in triple)]
    starts = [0, *accumulate(lengths)]
    groups = []
    for dest in (2, 3):
        keys = []
        for src in range(dest + 1):
            distance = starts[dest] - starts[src]
            if positions == "adjacent" and src != dest:
                distance = lengths[src]
            keys.append((segments[dest], segments[src], distance))
        groups.append(keys)
    return groups


def compile_block(exp, projections, distance, causal, representation):
    q, k, v = (part.cuda() for part in projections)
    # Qwen3's ordinary RoPE depends only on relative displacement in the score.
    # Distances are token offsets. A self block has distance zero.
    qc, qs = exp.rotation(range(distance, distance + q.shape[2]), q)
    kc, ks = exp.rotation(range(k.shape[2]), k)
    repeats = q.shape[1] // k.shape[1]
    logits = rr(q, qc, qs) @ rr(k, kc, ks).repeat_interleave(repeats, 1).transpose(-1, -2)
    logits *= q.shape[-1] ** -0.5
    if causal:
        mask = torch.ones(logits.shape[-2:], device=q.device, dtype=torch.bool).tril()
        logits.masked_fill_(~mask, -torch.inf)
    if representation == "scores":
        return logits.contiguous(), v.contiguous()
    values = v.repeat_interleave(repeats, 1)
    weighted = logits.softmax(-1) @ values
    return weighted.contiguous(), logits.logsumexp(-1).contiguous()


class BlockBank:
    def __init__(self, directory, representation="summary"):
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=True)
        self.entries = {}
        if representation not in ("summary", "scores"):
            raise ValueError(representation)
        self.representation = representation

    def build(self, exp, triples):
        distances = defaultdict(set)
        for triple in triples:
            for strategy in ("adjacent", "actual"):
                for keys in block_keys(exp, triple, strategy):
                    for dest, src, distance in keys:
                        distances[dest, src].add(distance)
        contexts = defaultdict(list)
        for dest, src in distances:
            if src == dest or src == -1:
                contexts[(-1, dest)].append(((dest, src), 1, int(src == dest)))
            elif exp.layout == "anchored":
                contexts[(-1, src, dest)].append(((dest, src), 2, 1))
            else:
                contexts[(src, dest)].append(((dest, src), 1, 0))
        for context, requests in contexts.items():
            exp.cache_context([exp.s if x == -1 else exp.examples[x] for x in context], requests)
            for pair, _, _ in requests:
                for distance in sorted(distances[pair]):
                    tensors = compile_block(exp, exp.cache[pair], distance, pair[0] == pair[1],
                                            self.representation)
                    key = (*pair, distance)
                    path = self.directory / ("_".join(map(str, key)) + ".pt")
                    torch.save(tuple(t.cpu() for t in tensors), path)
                    self.entries[key] = (path, sum(t.numel() * t.element_size() for t in tensors))
            exp.cache.clear()
        return len(contexts)

    def load(self, groups):
        host = {k: torch.load(self.entries[k][0], map_location="cpu", weights_only=True)
                for keys in groups for k in keys}
        torch.cuda.synchronize()
        start = time.perf_counter()
        device = [[tuple(t.cuda() for t in host[k]) for k in keys] for keys in groups]
        torch.cuda.synchronize()
        return device, time.perf_counter() - start


def merged_outputs(groups):
    outputs = []
    for entries in groups:
        log_sums = torch.stack([entry[1] for entry in entries], dim=-1)
        weights = log_sums.softmax(-1)
        out = weights[..., :1] * entries[0][0]
        for idx in range(1, len(entries)):
            out.addcmul_(entries[idx][0], weights[..., idx:idx+1])
        outputs.append(out)
    return torch.cat(outputs, dim=2)


def stitched_outputs(groups):
    """Join literal cached score matrices, normalize across all source tokens, apply pair V."""
    outputs = []
    for entries in groups:
        scores = torch.cat([entry[0] for entry in entries], dim=-1)
        values = torch.cat([entry[1] for entry in entries], dim=2)
        values = values.repeat_interleave(scores.shape[1] // values.shape[1], dim=1)
        outputs.append(scores.softmax(-1) @ values)
    return torch.cat(outputs, dim=2)


def native_cache(exp, ids, past=None):
    state = DynamicCache.from_legacy_cache(tuple(past)) if past else None
    result = exp.net(input_ids=torch.tensor([ids], device="cuda"), past_key_values=state, use_cache=True)
    return list(result.past_key_values.to_legacy_cache())


def assembled_cache(exp, first_kv, suffix, entries):
    """Online path. Pair products are absent. Q/K/V used to score pairs stay offline."""
    return cache_from_outputs(exp, first_kv, suffix, merged_outputs(entries))


def cache_from_outputs(exp, first_kv, suffix, outputs):
    x = exp.embedding(suffix)
    start = first_kv[0][0].size(2)
    cos, sin = exp.rotation(range(start, start + len(suffix)), x)
    result = []
    for index, layer in enumerate(exp.net.layers):
        attention = layer.self_attn
        norm = layer.input_layernorm(x)
        shape = (1, len(suffix), -1, attention.head_dim)
        k = attention.k_norm(attention.k_proj(norm).view(shape)).transpose(1, 2)
        v = attention.v_proj(norm).view(shape).transpose(1, 2)
        first_k, first_v = first_kv[index]
        result.append((torch.cat((first_k, rr(k, cos, sin)), dim=2), torch.cat((first_v, v), dim=2)))
        if index + 1 < len(exp.net.layers):
            x = residual(layer, x, outputs[index:index+1])
    return result


def independent_cache(exp, triple, singletons):
    """Control with each segment encoded only under S. Shift keys to actual positions."""
    result = []
    offset = len(exp.s)
    rotations = []
    for i in triple:
        k = singletons[i][0][0][:, :, len(exp.s):]
        rotations.append(exp.rotation([offset - len(exp.s)] * k.shape[2], k))
        offset += k.shape[2]
    for layer in range(len(exp.net.layers)):
        system = singletons[triple[0]][layer]
        keys = [system[0][:, :, :len(exp.s)]]
        values = [system[1][:, :, :len(exp.s)]]
        for idx, segment in enumerate(triple):
            k, v = singletons[segment][layer]
            keys.append(rr(k[:, :, len(exp.s):], *rotations[idx]))
            values.append(v[:, :, len(exp.s):])
        result.append((torch.cat(keys, 2), torch.cat(values, 2)))
    return result
