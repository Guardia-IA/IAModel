#!/usr/bin/env python3
"""
Genera un CSV de muestra a partir del JSON de preflight_sanity_data_result.py,
para recorrer clips FAIL con c1_pose_debug_viewer.py (--playlist-csv).

Ejemplo (en el servidor, donde está el JSON):

  cd IAModel/sanity
  python3 export_sanity_fail_sample_csv.py \\
    --json /home/angel/preflight_sanity_20261203_145749.json \\
    --out ./sanity_fail_sample_100.csv \\
    --total 100 --cat6 35

  cd ../experiments/triton_pose_extract
  python3 -u scripts/c1_pose_debug_viewer.py \\
    --playlist-csv ../../sanity/sanity_fail_sample_100.csv --skip-extract
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


VIDEO_META_KEYS = (
    "video_source",
    "video_path",
    "source_video",
    "clip_path",
    "mp4",
)


def _resolve_video_path(clip_dir: Path) -> str:
    clip_dir = clip_dir.resolve()
    meta_p = clip_dir / "meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        for key in VIDEO_META_KEYS:
            raw = meta.get(key)
            if not raw:
                continue
            p = Path(str(raw)).expanduser()
            if p.is_file():
                return str(p.resolve())
        t0 = meta.get("t_start") or ""
        t1 = meta.get("t_end") or ""
        vs = meta.get("video_source") or meta.get("video_path") or ""
        if vs:
            return str(Path(str(vs)).expanduser().resolve())
        _ = (t0, t1)
    for mp4 in sorted(clip_dir.glob("*.mp4")):
        return str(mp4.resolve())
    return ""


def _row_from_failure(rec: dict[str, Any]) -> dict[str, str]:
    clip_dir = Path(str(rec.get("clip_dir") or "")).expanduser()
    user_dir = str(rec.get("user_dir") or "")
    if not user_dir and clip_dir.is_dir():
        users = sorted(clip_dir.glob("user_*"))
        if users:
            user_dir = str(users[0].resolve())
    video = _resolve_video_path(clip_dir) if clip_dir.is_dir() else ""
    return {
        "category": str(rec.get("category", "")),
        "clip_name": str(rec.get("clip_name") or clip_dir.name),
        "clip_relpath": str(rec.get("clip_relpath") or ""),
        "clip_dir": str(clip_dir) if clip_dir else "",
        "user_dir": user_dir,
        "video_path": video,
        "sanity_fail_reason": str(rec.get("sanity_fail_reason") or ""),
        "poses_full": str(rec.get("poses_full") or ""),
        "poses_npy": str(rec.get("poses_npy") or ""),
        "track_id": str(rec.get("track_id") if rec.get("track_id") is not None else ""),
    }


def _sample_failures(
    failures: list[dict[str, Any]],
    *,
    total: int,
    cat6: int,
    seed: int,
) -> list[dict[str, Any]]:
    by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in failures:
        try:
            cat = int(rec.get("category"))
        except (TypeError, ValueError):
            cat = -1
        by_cat[cat].append(rec)

    cat6_list = list(by_cat.get(6, []))
    others: list[dict[str, Any]] = []
    for cat, rows in by_cat.items():
        if cat == 6:
            continue
        others.extend(rows)

    rng = random.Random(seed)
    rng.shuffle(cat6_list)
    rng.shuffle(others)

    want_cat6 = min(cat6, len(cat6_list))
    rest = max(0, total - want_cat6)
    want_other = min(rest, len(others))

    picked = cat6_list[:want_cat6] + others[:want_other]
    if len(picked) < total:
        pool = [r for r in failures if r not in picked]
        rng.shuffle(pool)
        picked.extend(pool[: total - len(picked)])

    rng.shuffle(picked)
    return picked[:total]


VIEWER_CSV_FIELDS = [
    "idx",
    "category",
    "clip_name",
    "clip_relpath",
    "clip_dir",
    "user_dir",
    "video_path",
    "sanity_fail_reason",
    "poses_full",
    "poses_npy",
    "track_id",
]


def write_viewer_playlist_csv(
    failures: list[dict[str, Any]],
    out_path: Path,
    *,
    total: int = 100,
    cat6: int = 35,
    seed: int = 42,
    export_all: bool = False,
) -> tuple[int, int, int]:
    """
    Escribe CSV compatible con c1_pose_debug_viewer.py --playlist-csv.
    Returns (n_rows, n_cat6, missing_video_path).
    """
    if not failures:
        raise ValueError("sin sanity_failures para exportar")
    if export_all:
        picked = failures
    else:
        picked = _sample_failures(
            failures, total=max(1, total), cat6=max(0, cat6), seed=seed
        )
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    missing_video = 0
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=VIEWER_CSV_FIELDS)
        w.writeheader()
        for i, rec in enumerate(picked, start=1):
            row = _row_from_failure(rec)
            row["idx"] = str(i)
            if not row["video_path"]:
                missing_video += 1
            w.writerow(row)
    n6 = sum(1 for r in picked if int(r.get("category") or -1) == 6)
    return len(picked), n6, missing_video


def main() -> int:
    ap = argparse.ArgumentParser(description="CSV muestra de sanity_failures (preflight JSON)")
    ap.add_argument("--json", type=Path, required=True, help="Informe preflight_sanity_*.json")
    ap.add_argument("--out", type=Path, required=True, help="CSV de salida")
    ap.add_argument("--total", type=int, default=100, help="Filas totales (default 100)")
    ap.add_argument("--cat6", type=int, default=35, help="Mínimo deseado de categoría 6 (default 35)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--all",
        action="store_true",
        help="Exportar todos los sanity_failures (ignora --total/--cat6)",
    )
    ap.add_argument(
        "--only-category",
        type=int,
        default=None,
        metavar="N",
        help="Solo fallos de esta categoría de carpeta (6 = robos). Combinar con --all",
    )
    args = ap.parse_args()

    data = json.loads(args.json.expanduser().read_text(encoding="utf-8"))
    failures = list(data.get("sanity_failures") or [])
    if args.only_category is not None:
        want = int(args.only_category)
        failures = [r for r in failures if int(r.get("category") or -1) == want]
    if not failures:
        raise SystemExit(f"Sin sanity_failures (filtro categoría={args.only_category}) en {args.json}")

    n_rows, n6, missing = write_viewer_playlist_csv(
        failures,
        args.out,
        total=args.total,
        cat6=args.cat6,
        seed=args.seed,
        export_all=args.all,
    )
    print(
        f"Wrote {n_rows} rows -> {args.out.resolve()} "
        f"(cat6={n6}, sin video_path={missing})",
        flush=True,
    )
    if missing:
        print(
            "AVISO: filas sin video_path: rellena a mano o mira meta.json (video_source).",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())