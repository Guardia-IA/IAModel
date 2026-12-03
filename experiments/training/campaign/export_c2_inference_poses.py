#!/usr/bin/env python3
"""
Materializa la pose que usa C2 (motion) antes y después del preprocess de inferencia.

C2 en chunk normal (source_window=clip):
  poses_full.npy [T,8,2] + valid_mask.npy → quitar filas inválidas
  (= mismo contenido que poses.npy en el export C1)
  → NaN→0 → normalize_sequence → add_velocity → temporal_resize(96)

Este script escribe:
  - poses_c2_filtered.npy     [T', 8, 2]  coords en espacio imagen (para dibujar esqueleto)
  - poses_c2_model_seq.npy    [96, 8, 4]  pose normalizada + velocidad (entrada al TCN)
  - export_c2_meta.json       contadores y rutas fuente

Uso:
  python export_c2_inference_poses.py \\
    --chunk-dir /ruta/sesion/chunk_001 \\
    --out-dir /ruta/sesion/chunk_001/c2_debug
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CAMPAIGN_DIR = Path(__file__).resolve().parent
TRAINING_DIR = CAMPAIGN_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from score_pose_ensemble import load_poses  # noqa: E402
from train_model_operations import add_velocity, normalize_sequence, temporal_resize  # noqa: E402


def build_model_sequence(poses: np.ndarray, seq_len: int = 96) -> np.ndarray:
    x = normalize_sequence(poses.copy())
    x = add_velocity(x)
    x = temporal_resize(x, seq_len)
    return x.astype(np.float32)


def export_chunk(chunk_dir: Path, out_dir: Path, *, use_valid_mask: bool, seq_len: int) -> dict:
    poses_full = chunk_dir / "poses_full.npy"
    valid_mask = chunk_dir / "valid_mask.npy"
    if not poses_full.is_file():
        raise SystemExit(f"No existe {poses_full}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw = np.load(poses_full)
    vm_path = valid_mask if valid_mask.is_file() else None
    filtered = load_poses(poses_full, vm_path, use_mask=use_valid_mask)
    model_seq = build_model_sequence(filtered, seq_len=seq_len)

    np.save(out_dir / "poses_c2_filtered.npy", filtered)
    np.save(out_dir / "poses_c2_model_seq.npy", model_seq)

    poses_npy = chunk_dir / "poses.npy"
    same_as_poses_npy = None
    if poses_npy.is_file():
        pn = np.nan_to_num(np.load(poses_npy), nan=0.0)
        same_as_poses_npy = bool(pn.shape == filtered.shape and np.allclose(pn, filtered))

    meta = {
        "chunk_dir": str(chunk_dir),
        "poses_full": str(poses_full),
        "valid_mask": str(vm_path) if vm_path else None,
        "used_valid_mask_filter": use_valid_mask and vm_path is not None,
        "T_raw": int(raw.shape[0]),
        "T_after_mask": int(filtered.shape[0]),
        "seq_len_after_resize": int(model_seq.shape[0]),
        "filtered_equals_poses_npy": same_as_poses_npy,
        "outputs": {
            "poses_c2_filtered.npy": "[T', 8, 2] skeleton coords (post-mask)",
            "poses_c2_model_seq.npy": "[96, 8, 4] normalize+velocity+resize",
        },
    }
    (out_dir / "export_c2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Exportar tensores de entrada C2 motion")
    ap.add_argument("--chunk-dir", type=Path, required=True)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <chunk-dir>/c2_debug",
    )
    ap.add_argument(
        "--no-valid-mask-filter",
        action="store_true",
        help="Como solape chunk_k-1_k (used_valid_mask_filter=false)",
    )
    ap.add_argument("--seq-len", type=int, default=96)
    args = ap.parse_args()

    out = args.out_dir or (args.chunk_dir / "c2_debug")
    meta = export_chunk(
        args.chunk_dir,
        out,
        use_valid_mask=not args.no_valid_mask_filter,
        seq_len=args.seq_len,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())