#!/usr/bin/env python3
"""Puntúa los checkpoints como producción: buffers de 96 frames, stride 48.

La unidad legacy es el clip entero reescalado a 96 (así se eligió el checkpoint).
La unidad replay corta el clip crudo a 12 fps, tira el buffer que no pasa sanity
y se queda con el máximo. El umbral sale de validación al 80 % de recall.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

CAMPAIGN_DIR = Path(__file__).resolve().parent
TRAINING_DIR = CAMPAIGN_DIR.parent
IAMODEL_DIR = CAMPAIGN_DIR.parents[2]
for p in (str(TRAINING_DIR), str(CAMPAIGN_DIR), str(IAMODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from campaign_paths import artifacts_root, load_campaign_config  # noqa: E402
from sanity_split import _load_sanity, _resolve_npy  # noqa: E402
from train_model_operations import (  # noqa: E402
    build_model,
    features_from_xy,
    fpr_at_recall,
)


def _positive(uid: str, positives: set[int]) -> int:
    for part in Path(uid).parts:
        if part.isdigit() and int(part) in positives:
            return 1
        if part.isdigit():
            return 0
    return 0


def _tensor(
    raw: np.ndarray,
    mask: Optional[np.ndarray],
    seq_len: int,
    feature_contract: str,
) -> Optional[torch.Tensor]:
    xy = np.asarray(raw[:, :8, :2], dtype=np.float32)
    if xy.size == 0:
        return None
    joint_valid = np.isfinite(xy).all(axis=-1)
    if mask is not None and mask.ndim == 1 and len(mask) == xy.shape[0]:
        frame_ok = np.asarray(mask).astype(bool)
        if feature_contract == "v2":
            joint_valid = joint_valid & frame_ok[:, None]
        else:
            xy = xy[frame_ok]
            joint_valid = joint_valid[frame_ok]
    if xy.shape[0] == 0:
        return None
    xy = np.nan_to_num(xy, nan=0.0, posinf=0.0, neginf=0.0)
    flat = features_from_xy(
        xy,
        seq_len,
        feature_contract,
        joint_valid if feature_contract == "v2" else None,
    )
    return torch.from_numpy(flat.astype(np.float32))


def _score_tensor(model, device, x: torch.Tensor) -> float:
    with torch.no_grad():
        logits = model(x.unsqueeze(0).to(device))
        return float(torch.softmax(logits, dim=1)[0, 1].item())


def _clip_scores(
    model,
    device,
    uid: str,
    roots: List[Path],
    *,
    seq_len: int,
    window: int,
    stride: int,
    feature_contract: str,
    evaluate_sanity_pose,
    sanity_config,
) -> Dict[str, Any]:
    path = _resolve_npy(uid, roots)
    if path is None:
        return {"legacy": None, "replay": None, "windows": 0, "windows_kept": 0}
    raw = np.load(path)
    mask_path = path.parent / "valid_mask.npy"
    mask = np.load(mask_path) if mask_path.is_file() else None
    legacy_x = _tensor(raw, mask, seq_len, feature_contract)
    legacy = _score_tensor(model, device, legacy_x) if legacy_x is not None else None
    scores: List[float] = []
    n_win = 0
    t = int(raw.shape[0])
    starts = list(range(0, max(t - window + 1, 1), stride)) or [0]
    for start in starts:
        chunk = raw[start : start + window]
        if chunk.shape[0] < 8:
            continue
        n_win += 1
        ok, _meta = evaluate_sanity_pose(chunk, config=sanity_config)
        if not ok:
            continue
        chunk_mask = None
        if mask is not None and len(mask) == t:
            chunk_mask = mask[start : start + window]
        x = _tensor(chunk, chunk_mask, seq_len, feature_contract)
        if x is None:
            continue
        scores.append(_score_tensor(model, device, x))
    replay = max(scores) if scores else None
    return {"legacy": legacy, "replay": replay, "windows": n_win, "windows_kept": len(scores)}


def _metrics_at(y: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (probs >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n_pos = tp + fn
    n_neg = fp + tn
    return {
        "threshold": float(threshold),
        "recall": float(tp / n_pos) if n_pos else 0.0,
        "fpr": float(fp / n_neg) if n_neg else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def _eval_split(rows: List[Dict[str, Any]], key: str, target: float) -> Dict[str, Any]:
    usable = [r for r in rows if r.get(key) is not None]
    if not usable:
        return {"n": 0}
    y = np.asarray([r["label"] for r in usable], dtype=np.int64)
    p = np.asarray([r[key] for r in usable], dtype=np.float64)
    fpr, rec, thr = fpr_at_recall(y, p, target)
    return {"n": len(usable), "fpr_at_recall": fpr, "recall": rec, "threshold": thr, "at_threshold": _metrics_at(y, p, thr)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay 96/stride 48 de campaign_sanity")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    config = load_campaign_config(Path(args.config) if args.config else None)
    selection = config.get("selection") or {}
    window = int(selection.get("replay_window_frames", 96))
    stride = int(selection.get("replay_stride_frames", 48))
    target = float(selection.get("target_recall", 0.80))
    positives = {int(x) for x in (config.get("robbery_classes") or [6, 14])}
    run_root = artifacts_root(args.run_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate_sanity_pose, sanity_cls = _load_sanity()
    sanity_config = sanity_cls()
    reports = []
    for cell in config.get("cells") or []:
        cell_id = cell["id"]
        plan_path = run_root / "plans" / cell_id / "training_plan.json"
        if not plan_path.is_file():
            plan_path = run_root / "plans" / f"{cell_id}_training_plan.json"
        if not plan_path.is_file():
            print(f"[replay] sin plan para {cell_id}, se omite")
            continue
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        roots = [Path(p) for p in (plan.get("data_roots") or [])]
        models_dir = run_root / "models" / cell_id
        ckpts = sorted(models_dir.glob("modelo_*.pt")) if models_dir.is_dir() else []
        if not ckpts:
            print(f"[replay] sin checkpoints en {models_dir}")
            continue
        for ckpt_path in ckpts:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ckpt.get("config") or {}
            seq_len = int(ckpt.get("seq_len") or cfg.get("seq_len") or 96)
            contract = str(cfg.get("feature_contract") or ("v2" if int(ckpt.get("input_dim") or 0) == 48 else "v1"))
            model = build_model(cfg["arch"], int(ckpt["input_dim"]), int(ckpt.get("num_classes", 2)), cfg)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device).eval()
            per_split = {}
            flat_rows: Dict[str, List[Dict[str, Any]]] = {}
            for split in ("val", "test"):
                rows = []
                uids = list((plan.get("split_uids") or {}).get(split) or [])
                print(f"[replay] {cell_id} {ckpt_path.name} {split} n={len(uids)}", flush=True)
                for i, uid in enumerate(uids, start=1):
                    if i == 1 or i % 200 == 0 or i == len(uids):
                        print(f"  {split} {i}/{len(uids)}", flush=True)
                    scored = _clip_scores(
                        model,
                        device,
                        uid,
                        roots,
                        seq_len=seq_len,
                        window=window,
                        stride=stride,
                        feature_contract=contract,
                        evaluate_sanity_pose=evaluate_sanity_pose,
                        sanity_config=sanity_config,
                    )
                    scored["uid"] = uid
                    scored["label"] = _positive(uid, positives)
                    rows.append(scored)
                flat_rows[split] = rows
                per_split[split] = {
                    "legacy": _eval_split(rows, "legacy", target),
                    "replay": _eval_split(rows, "replay", target),
                }
            val_thr = (per_split.get("val") or {}).get("replay", {}).get("threshold")
            test_rows = [r for r in flat_rows.get("test") or [] if r.get("replay") is not None]
            locked = None
            if val_thr is not None and test_rows:
                locked = _metrics_at(
                    np.asarray([r["label"] for r in test_rows]),
                    np.asarray([r["replay"] for r in test_rows], dtype=np.float64),
                    float(val_thr),
                )
            report = {
                "cell_id": cell_id,
                "checkpoint": str(ckpt_path),
                "window": window,
                "stride": stride,
                "target_recall": target,
                "splits": per_split,
                "test_at_val_replay_threshold": locked,
            }
            reports.append(report)
            print(
                f"[replay] {cell_id} {ckpt_path.name} "
                f"val replay FPR@R80={per_split['val']['replay'].get('fpr_at_recall')} "
                f"test@val_thr={locked}",
                flush=True,
            )
    out = run_root / "reports" / "replay_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_id": args.run_id, "models": reports}, indent=2) + "\n", encoding="utf-8")
    print(f"[replay] informe → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
