"""Window-level and event-level metrics for campaign2."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def binary_window_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y = y.astype(bool)
    pred = pred.astype(bool)
    pos = y
    neg = ~pos
    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & neg).sum())
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    rec = 100.0 * tp / max(n_pos, 1)
    fpr = 100.0 * fp / max(n_neg, 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "recall_pct": rec,
        "fp_rate_pct": fpr,
    }


def threshold_sweep(
    y: np.ndarray,
    probs: np.ndarray,
    thresholds: Sequence[float],
) -> List[Dict[str, float]]:
    rows = []
    for thr in thresholds:
        m = binary_window_metrics(y, probs >= thr)
        m["threshold"] = thr
        rows.append(m)
    return rows


def event_recall_or(
    *,
    clip_uids: Sequence[str],
    clip_is_positive: Sequence[bool],
    window_probs: Sequence[float],
    window_clip_uid: Sequence[str],
    threshold: float,
) -> Dict[str, float]:
    """Backward-compatible wrapper around event_level_metrics."""
    return event_level_metrics(clip_uids, clip_is_positive, window_probs, threshold)


def event_level_metrics(
    clip_uids: Sequence[str],
    window_positive: Sequence[bool],
    window_probs: Sequence[float],
    threshold: float,
) -> Dict[str, float]:
    """
  - Positive clip: at least one scored window with train_label==1 (pos_core).
  - Event recall: OR — any window from that clip >= threshold.
  - Negative clip: appears in test with only train_label==0 windows.
  - Event FP: clip-level false alarm if any window from that clip >= threshold.
    """
    by_clip_probs: Dict[str, List[float]] = defaultdict(list)
    pos_clips: set[str] = set()
    neg_clips: set[str] = set()

    for uid, is_pos, p in zip(clip_uids, window_positive, window_probs):
        by_clip_probs[uid].append(float(p))

    for uid, is_pos in zip(clip_uids, window_positive):
        if is_pos:
            pos_clips.add(uid)
        else:
            neg_clips.add(uid)
    neg_clips -= pos_clips

    detected = sum(
        1 for uid in pos_clips if any(p >= threshold for p in by_clip_probs.get(uid, ()))
    )
    false_clips = sum(
        1 for uid in neg_clips if any(p >= threshold for p in by_clip_probs.get(uid, ()))
    )
    n_pos = len(pos_clips)
    n_neg = len(neg_clips)
    return {
        "threshold": threshold,
        "n_events_pos": n_pos,
        "n_events_neg": n_neg,
        "events_detected": detected,
        "events_missed": n_pos - detected,
        "event_recall_pct": 100.0 * detected / max(n_pos, 1),
        "event_false_clips": false_clips,
        "event_fp_rate_pct": 100.0 * false_clips / max(n_neg, 1),
        "event_fp_per_1000_neg_clips": 1000.0 * false_clips / max(n_neg, 1),
    }


def event_level_from_pred(
    clip_uids: Sequence[str],
    window_positive: Sequence[bool],
    window_pred: Sequence[bool],
) -> Dict[str, float]:
    """Same as event_level_metrics but decisions are precomputed (e.g. AND of two models)."""
    by_clip: Dict[str, List[bool]] = defaultdict(list)
    pos_clips: set[str] = set()
    neg_clips: set[str] = set()

    for uid, is_pos, fire in zip(clip_uids, window_positive, window_pred):
        by_clip[uid].append(bool(fire))
        if is_pos:
            pos_clips.add(uid)
        else:
            neg_clips.add(uid)
    neg_clips -= pos_clips

    detected = sum(1 for uid in pos_clips if any(by_clip.get(uid, ())))
    false_clips = sum(1 for uid in neg_clips if any(by_clip.get(uid, ())))
    n_pos = len(pos_clips)
    n_neg = len(neg_clips)
    return {
        "n_events_pos": n_pos,
        "n_events_neg": n_neg,
        "events_detected": detected,
        "events_missed": n_pos - detected,
        "event_recall_pct": 100.0 * detected / max(n_pos, 1),
        "event_false_clips": false_clips,
        "event_fp_rate_pct": 100.0 * false_clips / max(n_neg, 1),
        "event_fp_per_1000_neg_clips": 1000.0 * false_clips / max(n_neg, 1),
    }


def format_event_metrics_line(m: Dict[str, float], *, prefix: str = "") -> str:
    return (
        f"{prefix}event_rec={m['event_recall_pct']:.1f}% "
        f"(tp_clip={int(m['events_detected'])}/{int(m['n_events_pos'])}) | "
        f"event_FP={m['event_fp_rate_pct']:.1f}% "
        f"(fp_clips={int(m['event_false_clips'])}/{int(m['n_events_neg'])}, "
        f"~{m['event_fp_per_1000_neg_clips']:.1f}/1000 neg clips)"
    )


def fp_buckets_in_robbery_files(
    windows_meta: List[Dict],
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, Dict[str, float]]:
    """P0-1: FP on neg-folder vs in-robbery-file windows."""
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, meta in enumerate(windows_meta):
        if meta.get("train_label", 0) == 1:
            continue
        src = meta.get("neg_source", "neg_folder")
        if src == "in_robbery_file":
            dist = float(meta.get("core_distance_sec", 0.0))
            if dist < 2.0:
                key = "rob_file_near_core"
            elif dist < 5.0:
                key = "rob_file_mid"
            else:
                key = "rob_file_far"
        else:
            key = "neg_folder"
        buckets[key].append(i)

    out: Dict[str, Dict[str, float]] = {}
    for key, idxs in buckets.items():
        sub_y = np.zeros(len(idxs), dtype=np.int64)
        sub_p = (probs[idxs] >= threshold).astype(np.int64)
        m = binary_window_metrics(sub_y, sub_p)
        m["count_windows"] = len(idxs)
        out[key] = m
    return out


def recall_at_fpr_score(val_metrics: Dict, target_fpr_pct: float, min_recall_pct: float) -> float:
    """Checkpoint score: maximize recall with FP <= target; penalize if recall below floor."""
    block = (val_metrics.get("binary") or {}).get("softmax_argmax") or {}
    if not block:
        block = (val_metrics.get("binary") or {}).get("softmax_threshold") or {}
    rec = float(block.get("recall_robbery_pct", 0.0))
    fpr = float(block.get("false_positive_rate_pct", 100.0))
    if rec <= 0.0:
        return -1.0
    if rec < min_recall_pct:
        return -1.0
    if fpr > target_fpr_pct:
        return rec - (fpr - target_fpr_pct)
    return rec + 0.01 * (target_fpr_pct - fpr)