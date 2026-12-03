#!/usr/bin/env python3
"""
Inventario data_result + filtros de calidad (collect) + sanity_pose sobre poses.

Uso:
  python3 -u preflight_sanity_data_result.py --data-root /ruta/data_result
  python3 -u preflight_sanity_data_result.py --data-root /ruta/data_result --debug 5

En SSH, usa ``python3 -u`` (o ``stdbuf -oL``) para ver la traza en tiempo real.

Evalúa sanity en ``poses_full.npy`` si existe (grilla alineada a C3); si no, ``poses.npy``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Sin buffering en pipes/SSH (además recomendar ``python3 -u`` en CLI).
os.environ.setdefault("PYTHONUNBUFFERED", "1")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
        sys.stderr.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except Exception:
        pass


def _log(msg: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    print(msg, file=stream, flush=True)


IAMODEL_DIR = Path(__file__).resolve().parents[1]
SANITY_DIR = Path(__file__).resolve().parent
TRAINING_DIR = IAMODEL_DIR / "experiments" / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from model_config import (  # noqa: E402
    MAX_OCCLUSION_RATIO,
    MIN_CLIP_SECONDS,
    MIN_VALID_FRAMES,
    MIN_VALID_PCT,
)
from train_model_operations import (  # noqa: E402
    MIN_SEQ_LEN,
    _parse_category_dir_name,
    _user_quality_ok,
    _to_int,
)


def _load_sanity_module():
    app = types.ModuleType("app")
    app.application = types.ModuleType("app.application")
    sys.modules.setdefault("app", app)
    sys.modules.setdefault("app.application", app.application)
    pilot_path = SANITY_DIR / "pilot_p1_stems.py"
    spec_p = importlib.util.spec_from_file_location("app.application.pilot_p1_stems", pilot_path)
    pilot_mod = importlib.util.module_from_spec(spec_p)
    sys.modules["app.application.pilot_p1_stems"] = pilot_mod
    assert spec_p.loader is not None
    spec_p.loader.exec_module(pilot_mod)
    sanity_path = SANITY_DIR / "sanity_pose.py"
    spec_s = importlib.util.spec_from_file_location("sanity_pose", sanity_path)
    sanity_mod = importlib.util.module_from_spec(spec_s)
    sys.modules["sanity_pose"] = sanity_mod
    assert spec_s.loader is not None
    spec_s.loader.exec_module(sanity_mod)
    return sanity_mod


def _fmt_eta(seconds: float) -> str:
    if seconds < 0 or not np.isfinite(seconds):
        return "??:??"
    s = int(seconds + 0.5)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{sec:02d}s"


def _collect_clip_dirs(
    data_root: Path,
    *,
    progress_every: int = 250,
) -> list[tuple[int, str, Path]]:
    """(folder_cat, cat_str, clip_dir) sorted."""
    out: list[tuple[int, str, Path]] = []
    if not data_root.is_dir():
        raise SystemExit(f"No existe data_root: {data_root}")
    t_scan = time.monotonic()
    _log("[escaneo] listando categorías bajo data_result…")
    cat_dirs = [p for p in sorted(data_root.iterdir()) if p.is_dir()]
    _log(f"[escaneo] {len(cat_dirs)} carpetas en la raíz (nombres numéricos = categorías)")
    for ci, cat_dir in enumerate(cat_dirs, start=1):
        cat_str = cat_dir.name
        folder_cat = _parse_category_dir_name(cat_str)
        if folder_cat is None:
            _log(f"[escaneo]   omitida (no es cat): {cat_str}")
            continue
        _log(f"[escaneo] ({ci}/{len(cat_dirs)}) cat {cat_str} — listando clips…")
        n_cat = 0
        try:
            children = list(cat_dir.iterdir())
        except OSError as e:
            _log(f"[escaneo]   ERROR leyendo {cat_dir}: {e}", err=True)
            continue
        for clip_dir in sorted(children):
            if not clip_dir.is_dir():
                continue
            out.append((int(folder_cat), cat_str, clip_dir))
            n_cat += 1
            if progress_every > 0 and n_cat % progress_every == 0:
                _log(
                    f"[escaneo]   cat {cat_str}: {n_cat} clip_dirs "
                    f"(acumulado corpus {len(out)}) +{_fmt_eta(time.monotonic() - t_scan)}"
                )
        _log(f"[escaneo]   cat {cat_str}: {n_cat} clip_dirs")
    _log(f"[escaneo] corpus total: {len(out)} clip_dirs en {_fmt_eta(time.monotonic() - t_scan)}")
    return out


def _inventory_by_category(all_clips: list[tuple[int, str, Path]]) -> Counter:
    c: Counter = Counter()
    for folder_cat, _, _ in all_clips:
        c[folder_cat] += 1
    return c


def _resolve_poses_path(user_dir: Path, pose_source: str) -> tuple[Path | None, str]:
    full_p = user_dir / "poses_full.npy"
    filt_p = user_dir / "poses.npy"
    if pose_source == "full":
        if full_p.is_file():
            return full_p, "poses_full"
        return None, "missing_poses_full"
    if filt_p.is_file():
        return filt_p, "poses"
    if full_p.is_file():
        return full_p, "poses_full"
    return None, "missing_poses"


def _sanity_input_path(user_dir: Path) -> tuple[Path | None, str]:
    full_p = user_dir / "poses_full.npy"
    if full_p.is_file():
        return full_p, "poses_full"
    filt_p = user_dir / "poses.npy"
    if filt_p.is_file():
        return filt_p, "poses"
    return None, "missing"


@dataclass
class ClipEval:
    folder_cat: int
    cat_str: str
    clip_name: str
    track_id: int | None
    stage: str  # quality_reject | sanity_pass | sanity_fail | skip
    detail: str = ""
    sanity_fail_reason: str | None = None


@dataclass
class RunStats:
    started: float = field(default_factory=time.monotonic)
    clip_dirs_total: int = 0
    clip_dirs_evaluated: int = 0
    by_category_clip_dirs: Counter = field(default_factory=Counter)
    quality_ok: int = 0
    quality_fail: Counter = field(default_factory=Counter)
    quality_fail_by_cat: dict[int, Counter] = field(default_factory=lambda: defaultdict(Counter))
    sanity_pass: int = 0
    sanity_fail: int = 0
    sanity_fail_reasons: Counter = field(default_factory=Counter)
    sanity_fail_by_cat: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    sanity_pass_by_cat: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    rows: list[ClipEval] = field(default_factory=list)


def _evaluate_user(
    *,
    user_dir: Path,
    user_meta: dict[str, Any],
    meta: dict[str, Any],
    pose_source: str,
    min_clip_seconds: float,
    min_valid_frames: int,
    min_valid_pct: float,
    max_occlusion_ratio: float,
    evaluate_sanity_pose: Any,
    sanity_config: Any,
) -> tuple[bool, str, bool | None, str | None]:
    """
    Returns (quality_ok, quality_reason, sanity_ok|None, sanity_fail_reason).
  """
    train_path, train_kind = _resolve_poses_path(user_dir, pose_source)
    if train_path is None:
        return False, train_kind, None, None
    try:
        poses_train = np.load(train_path)
    except Exception:
        return False, "load_error", None, None
    if poses_train.ndim != 3 or poses_train.shape[-1] != 2:
        return False, "bad_pose_shape", None, None

    effective_len = int(poses_train.shape[0])
    if train_kind == "poses_full":
        mask_path = user_dir / "valid_mask.npy"
        if mask_path.is_file():
            try:
                vm = np.load(mask_path)
                if vm.ndim == 1 and len(vm) == poses_train.shape[0]:
                    effective_len = int(vm.sum())
                    if effective_len < MIN_SEQ_LEN:
                        return False, "valid_mask_too_short", None, None
                else:
                    return False, "valid_mask_mismatch", None, None
            except Exception:
                return False, "valid_mask_load_error", None, None
        elif np.any(np.isnan(poses_train)):
            return False, "nan_without_valid_mask", None, None

    if effective_len < MIN_SEQ_LEN:
        return False, "too_short", None, None

    if not _user_quality_ok(
        user_meta,
        meta,
        effective_len,
        min_clip_seconds=min_clip_seconds,
        min_valid_frames=min_valid_frames,
        min_valid_pct=min_valid_pct,
        max_occlusion_ratio=max_occlusion_ratio,
    ):
        return False, "quality_thresholds", None, None

    sanity_path, sanity_kind = _sanity_input_path(user_dir)
    if sanity_path is None:
        return True, "ok", None, "no_poses_for_sanity"

    try:
        poses_sanity = np.load(sanity_path)
    except Exception:
        return True, "ok", False, "sanity_load_error"

    ok, smeta = evaluate_sanity_pose(poses_sanity, config=sanity_config)
    fr = smeta.get("fail_reason")
    return True, "ok", bool(ok), (None if ok else str(fr or "unknown"))


def run_scan(args: argparse.Namespace) -> RunStats:
    sanity_mod = _load_sanity_module()
    evaluate_sanity_pose = sanity_mod.evaluate_sanity_pose
    SanityPoseConfig = sanity_mod.SanityPoseConfig
    sanity_cfg = SanityPoseConfig()

    data_root = Path(args.data_root).resolve()
    all_clips_full = _collect_clip_dirs(data_root)
    inventory = _inventory_by_category(all_clips_full)
    clips_to_process = all_clips_full
    if args.debug and args.debug > 0:
        clips_to_process = all_clips_full[: int(args.debug)]

    stats = RunStats(
        clip_dirs_total=len(all_clips_full),
        clip_dirs_evaluated=len(clips_to_process),
    )
    stats.by_category_clip_dirs = Counter(inventory)

    total = len(clips_to_process)
    t0 = time.monotonic()
    print(f"[inicio] data_root={data_root}", flush=True)
    print(f"[inventario] clip_dirs en corpus: {len(all_clips_full)}", flush=True)
    for cat in sorted(inventory.keys()):
        print(f"[inventario]   cat {cat:>3}: {inventory[cat]:6d}", flush=True)
    if args.debug and args.debug > 0:
        print(f"[inicio] modo debug: evaluando solo {total} clip_dirs", flush=True)
    else:
        print(f"[inicio] clip_dirs a evaluar: {total}", flush=True)
    print(
        f"[filtros] single_user_only={args.single_user_only} pose_source={args.pose_source} "
        f"min_clip_s={args.min_clip_seconds} min_valid_frames={args.min_valid_frames} "
        f"min_valid_pct={args.min_valid_pct} max_occlusion={args.max_occlusion_ratio}",
        flush=True,
    )
    print(f"[sanity] SanityPoseConfig pilot defaults (ver SANITY_POSE_FILTER.md)", flush=True)
    print("-" * 72, flush=True)

    for idx, (folder_cat, cat_str, clip_dir) in enumerate(clips_to_process, start=1):
        clip_name = clip_dir.name
        meta_path = clip_dir / "meta.json"
        elapsed = time.monotonic() - t0
        rate = idx / max(elapsed, 1e-6)
        remaining = (total - idx) / max(rate, 1e-6)
        eta = _fmt_eta(remaining)

        if not meta_path.is_file():
            stats.quality_fail["no_meta_json"] += 1
            stats.quality_fail_by_cat[folder_cat]["no_meta_json"] += 1
            stats.rows.append(
                ClipEval(folder_cat, cat_str, clip_name, None, "skip", "no_meta_json")
            )
            print(
                f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | {clip_name[:48]:48} | "
                f"SKIP no meta.json",
                flush=True,
            )
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            stats.quality_fail["bad_meta_json"] += 1
            stats.quality_fail_by_cat[folder_cat]["bad_meta_json"] += 1
            print(
                f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | {clip_name[:48]:48} | "
                f"SKIP bad meta.json",
                flush=True,
            )
            continue

        users = meta.get("users") or []
        if not users:
            stats.quality_fail["no_users"] += 1
            stats.quality_fail_by_cat[folder_cat]["no_users"] += 1
            print(
                f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | {clip_name[:48]:48} | "
                f"SKIP no users",
                flush=True,
            )
            continue

        if args.single_user_only and len(users) != 1:
            stats.quality_fail["multi_user"] += 1
            stats.quality_fail_by_cat[folder_cat]["multi_user"] += 1
            print(
                f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | {clip_name[:48]:48} | "
                f"QUALITY FAIL multi_user (n={len(users)})",
                flush=True,
            )
            continue

        for user in users:
            track_id = _to_int(user.get("track_id"), default=-1)
            if track_id < 0:
                stats.quality_fail["missing_track_id"] += 1
                stats.quality_fail_by_cat[folder_cat]["missing_track_id"] += 1
                continue
            user_dir = clip_dir / f"user_{track_id}"
            q_ok, q_reason, s_ok, s_reason = _evaluate_user(
                user_dir=user_dir,
                user_meta=user,
                meta=meta,
                pose_source=args.pose_source,
                min_clip_seconds=args.min_clip_seconds,
                min_valid_frames=args.min_valid_frames,
                min_valid_pct=args.min_valid_pct,
                max_occlusion_ratio=args.max_occlusion_ratio,
                evaluate_sanity_pose=evaluate_sanity_pose,
                sanity_config=sanity_cfg,
            )

            if not q_ok:
                stats.quality_fail[q_reason] += 1
                stats.quality_fail_by_cat[folder_cat][q_reason] += 1
                print(
                    f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | "
                    f"{clip_name[:40]:40} u{track_id} | QUALITY FAIL {q_reason}",
                    flush=True,
                )
                stats.rows.append(
                    ClipEval(
                        folder_cat, cat_str, clip_name, track_id, "quality_reject", q_reason
                    )
                )
                continue

            stats.quality_ok += 1
            if s_ok is True:
                stats.sanity_pass += 1
                stats.sanity_pass_by_cat[folder_cat] += 1
                print(
                    f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | "
                    f"{clip_name[:40]:40} u{track_id} | sanity OK",
                    flush=True,
                )
                stats.rows.append(ClipEval(folder_cat, cat_str, clip_name, track_id, "sanity_pass"))
            elif s_ok is False:
                stats.sanity_fail += 1
                stats.sanity_fail_by_cat[folder_cat] += 1
                reason = s_reason or "unknown"
                stats.sanity_fail_reasons[reason] += 1
                print(
                    f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | "
                    f"{clip_name[:40]:40} u{track_id} | SANITY FAIL {reason}",
                    flush=True,
                )
                stats.rows.append(
                    ClipEval(
                        folder_cat,
                        cat_str,
                        clip_name,
                        track_id,
                        "sanity_fail",
                        sanity_fail_reason=reason,
                    )
                )
            else:
                stats.quality_fail["sanity_skipped"] += 1
                print(
                    f"[{idx:6d}/{total}] ETA {eta} | cat {cat_str:>4} | "
                    f"{clip_name[:40]:40} u{track_id} | sanity SKIP ({s_reason})",
                    flush=True,
                )

    return stats


def _print_summary(stats: RunStats, data_root: Path) -> None:
    elapsed = time.monotonic() - stats.started
    candidates = stats.quality_ok
    print("\n" + "=" * 72)
    print("RESUMEN PREFLIGHT SANITY — data_result")
    print("=" * 72)
    print(f"  data_root:              {data_root}")
    print(f"  tiempo total:           {_fmt_eta(elapsed)} ({elapsed:.1f} s)")
    print(f"  clip_dirs en corpus:    {stats.clip_dirs_total}")
    if stats.clip_dirs_evaluated != stats.clip_dirs_total:
        print(f"  clip_dirs evaluados:    {stats.clip_dirs_evaluated}  (modo debug)")
    print()
    print("  Clips por categoría (directorios bajo data_result/{cat}/):")
    for cat in sorted(stats.by_category_clip_dirs.keys()):
        print(f"    cat {cat:>3}: {stats.by_category_clip_dirs[cat]:6d} clip_dirs")
    print()
    print(f"  Candidatos train (calidad OK):     {candidates}")
    print(f"  Sanity PASS:                       {stats.sanity_pass}")
    print(f"  Sanity FAIL (sobre candidatos):    {stats.sanity_fail}")
    if candidates > 0:
        pct = 100.0 * stats.sanity_fail / candidates
        print(f"  Tasa fallo sanity:                 {pct:.2f}%")
    print()
    if stats.sanity_fail_reasons:
        print("  Motivos sanity FAIL (global):")
        for reason, n in stats.sanity_fail_reasons.most_common():
            print(f"    {reason:40s} {n:6d}")
    print()
    if stats.sanity_fail_by_cat:
        print("  Sanity FAIL por categoría (solo candidatos calidad OK):")
        for cat in sorted(stats.sanity_fail_by_cat.keys()):
            fail_n = stats.sanity_fail_by_cat[cat]
            pass_n = stats.sanity_pass_by_cat.get(cat, 0)
            tot = fail_n + pass_n
            pct = 100.0 * fail_n / tot if tot else 0.0
            print(
                f"    cat {cat:>3}: fail {fail_n:5d} | pass {pass_n:5d} | "
                f"{pct:.1f}% fail sobre evaluados"
            )
    print()
    if stats.quality_fail:
        print("  Rechazos calidad (antes de sanity) — global:")
        for reason, n in stats.quality_fail.most_common(15):
            print(f"    {reason:40s} {n:6d}")
    print("=" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Inventario data_result + calidad collect + sanity_pose"
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Ruta a data_result (p. ej. .../datos_limpios_triton/data_result)",
    )
    ap.add_argument(
        "--debug",
        type=int,
        default=0,
        metavar="N",
        help="Procesar solo los primeros N clip_dirs (prueba rápida)",
    )
    ap.add_argument(
        "--pose-source",
        choices=("filtered", "full"),
        default="filtered",
        help="Misma política que collect_examples (default: filtered / poses.npy)",
    )
    ap.add_argument(
        "--single-user-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rechazar clips con más de un user en meta (default: true)",
    )
    ap.add_argument("--min-clip-seconds", type=float, default=MIN_CLIP_SECONDS)
    ap.add_argument("--min-valid-frames", type=int, default=MIN_VALID_FRAMES)
    ap.add_argument("--min-valid-pct", type=float, default=MIN_VALID_PCT)
    ap.add_argument("--max-occlusion-ratio", type=float, default=MAX_OCCLUSION_RATIO)
    ap.add_argument("--json-out", type=Path, default=None, help="Volcar resumen y filas detalle")
    args = ap.parse_args()

    stats = run_scan(args)
    _print_summary(stats, Path(args.data_root).resolve())

    if args.json_out:
        payload = {
            "data_root": str(Path(args.data_root).resolve()),
            "clip_dirs_total": stats.clip_dirs_total,
            "clip_dirs_evaluated": stats.clip_dirs_evaluated,
            "by_category_clip_dirs": dict(stats.by_category_clip_dirs),
            "quality_ok": stats.quality_ok,
            "sanity_pass": stats.sanity_pass,
            "sanity_fail": stats.sanity_fail,
            "sanity_fail_reasons": dict(stats.sanity_fail_reasons),
            "sanity_fail_by_cat": {str(k): v for k, v in stats.sanity_fail_by_cat.items()},
            "sanity_pass_by_cat": {str(k): v for k, v in stats.sanity_pass_by_cat.items()},
            "quality_fail": dict(stats.quality_fail),
            "elapsed_s": round(time.monotonic() - stats.started, 3),
            "rows": [
                {
                    "folder_cat": r.folder_cat,
                    "cat_str": r.cat_str,
                    "clip_name": r.clip_name,
                    "track_id": r.track_id,
                    "stage": r.stage,
                    "detail": r.detail,
                    "sanity_fail_reason": r.sanity_fail_reason,
                }
                for r in stats.rows
            ],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[json] escrito {args.json_out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())