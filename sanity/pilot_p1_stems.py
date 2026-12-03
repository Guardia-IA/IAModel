"""Claves de ``p1.json``: chunks simples (``chunk_001``) y solapes C2 (``chunk_001_002``)."""

from __future__ import annotations

import re

_SINGLE_CHUNK_RE = re.compile(r"^chunk_(\d+)$", re.IGNORECASE)
_OVERLAP_CHUNK_RE = re.compile(r"^chunk_(\d+)_(\d+)$", re.IGNORECASE)


def is_p1_chunk_stem(key: str) -> bool:
    s = (key or "").strip()
    return bool(_SINGLE_CHUNK_RE.match(s) or _OVERLAP_CHUNK_RE.match(s))


def parse_overlap_stem(stem: str) -> tuple[str, str] | None:
    """``chunk_001_002`` → (``chunk_001``, ``chunk_002``)."""
    m = _OVERLAP_CHUNK_RE.match((stem or "").strip())
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return f"chunk_{a:03d}", f"chunk_{b:03d}"


def sam3_anchor_stem(p1_stem: str) -> str:
    """
    Chunk ancla para ApplySam3Review / roi_fp_review (primer índice del solape o el propio stem).
    """
    pair = parse_overlap_stem(p1_stem)
    if pair:
        return pair[0]
    return (p1_stem or "").strip()


def iter_sorted_p1_chunk_stems(p1_scores: dict) -> list[str]:
    def sort_key(stem: str) -> tuple:
        pair = parse_overlap_stem(stem)
        if pair:
            left = int(re.search(r"(\d+)", pair[0]).group(1))
            right = int(re.search(r"(\d+)", pair[1]).group(1))
            return (1, left, right)
        m = _SINGLE_CHUNK_RE.match(stem)
        if m:
            return (0, int(m.group(1)), 0)
        return (2, 0, 0)

    stems = [str(k) for k in p1_scores if is_p1_chunk_stem(str(k))]
    return sorted(stems, key=sort_key)