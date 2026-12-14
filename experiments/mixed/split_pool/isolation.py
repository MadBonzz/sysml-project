"""Only approved demonstration prefix blocks are shared across W3 tasks."""
from array import array
import hashlib
import json
import os


def install():
    import vllm.v1.core.kv_cache_utils as kv
    original = kv.generate_block_hash_extra_keys
    if getattr(original, "_w3_isolation", False):
        return
    with open(os.environ["W3_PUBLIC_LAYOUTS"]) as f:
        manifest = json.load(f)
    assert manifest["block_tokens"] == 16
    allowed = {}
    for layout in manifest["layouts"].values():
        allowed.setdefault(16*len(layout["blocks"]),set()).add(layout["digest"])

    def extra(request,start,end,mm):
        keys, cursor = original(request,start,end,mm)
        # Even smoke requests without an explicit task salt must be isolated.
        salt = request.cache_salt or request.request_id
        limit = getattr(request, "_w3_public_limit", None)
        if limit is None:
            tokens = array("I",request.prompt_token_ids or [])
            raw = memoryview(tokens).cast("B")
            digest = hashlib.sha256()
            prev = limit = 0
            for n in sorted(allowed):
                if n > len(tokens):
                    break
                digest.update(raw[4*prev:4*n])
                if digest.hexdigest() in allowed[n]:
                    limit = n
                prev = n
            request._w3_public_limit = limit
        retained = tuple(k for k in (keys or ()) if k != ("cache_salt",request.cache_salt))
        if start <= limit < end:
            retained += (("w3_private_task",salt),)
        return retained or None,cursor
    extra._w3_isolation = True
    kv.generate_block_hash_extra_keys = extra

