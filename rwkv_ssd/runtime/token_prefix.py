"""Partition a fully encoded request without changing its token stream."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import struct


def reusable_prefix_length(full_ids: Sequence[int], standalone_ids: Sequence[int]) -> int:
    """Return the common prefix length while leaving a real token to score.

    A text boundary can fall inside a tokenizer token. Cache only the IDs
    that actually match the beginning of the whole request. Keep its last
    token for suffix evaluation because a stored state has no next logits.
    """
    limit = min(max(0, len(full_ids) - 1), len(standalone_ids))
    for i in range(limit):
        if full_ids[i] != standalone_ids[i]:
            return i
    return limit


def token_prefix_key(namespace: str, prefix_ids: Sequence[int]) -> str:
    """Name a prefix by execution namespace and exact ordered token IDs."""
    digest = hashlib.sha256(namespace.encode('utf-8') + b'\0')
    for token_id in prefix_ids:
        digest.update(struct.pack('<I', token_id))
    return 'rwkvcpp-token-prefix-v1:' + digest.hexdigest()
