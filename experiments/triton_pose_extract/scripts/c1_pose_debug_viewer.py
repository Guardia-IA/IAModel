#!/usr/bin/env python3
"""
Visor frame a frame: vídeo + poses extraídas con Triton (misma ruta que producción / run_extract.sh).

Uso (GUI — requiere DISPLAY o SSH X11):
  cd IAModel/experiments/triton_pose_extract
  python3 -u scripts/c1_pose_debug_viewer.py --video /ruta/clip.mp4

  ssh -Y user@host   # luego en el servidor:
  export DISPLAY=:0   # o el que use tu X11 forwarding
  python3 -u scripts/c1_pose_debug_viewer.py --video ...

Sin GUI (SSH sin X11): exporta frames con overlay a una carpeta:
  python3 scripts/c1_pose_debug_viewer.py --video clip.mp4 --export-dir /tmp/frames_debug

Re-extracción previa (no llama a Triton):
  python3 scripts/c1_pose_debug_viewer.py --video clip.mp4 --poses-dir out/user_0

Lista FAIL (CSV de export_sanity_fail_sample_csv.py):
  python3 -u scripts/c1_pose_debug_viewer.py \\
    --playlist-csv ../../sanity/sanity_fail_sample_100.csv --skip-extract
  # Atajos: Espacio = play/pausa · P/N = clip · F = FAIL · Q = salir
  # Barra superior: ruta vídeo editable · Copiar vídeo/clip/poses.npy · Ctrl+A en el campo vídeo
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PKG = Path(__file__).resolve().parents[1]
IAMODEL_SANITY = PKG.parents[1] / "sanity"
REPO_ROOT = PKG.parents[2]

# Umbrales por defecto (sanity_pose.SanityPoseConfig).
CFG_TELEPORT_TORSO = 0.45
CFG_KP_STEP = 0.38
CFG_SWR_STEP = 0.25
CFG_SH_ANGLE = 40.0
CFG_WARMUP_MIN = 4

FLAG_LABELS_ES = {
    "track_teleport_step": "salto cadera/hombro (track teleport)",
    "keypoint_teleport_step": "teleport articulación",
    "torso_orientation_step": "giro torso / hombros",
    "limb_identity_swap": "brazos intercambiados",
    "incomplete_skeleton": "esqueleto incompleto",
    "vm_false": "valid_mask=false",
    "low_joints": "pocos joints visibles",
    "shoulder_collapse_expand": "hombros colapsan y expanden",
    "shoulder_width_step": "salto ancho hombros",
    "shoulder_angle_step": "salto ángulo hombros",
    "limb_swap_frame": "swap L/R (muñeca al hombro contrario)",
}

JOINT_NAMES = (
    "L_shoulder",
    "R_shoulder",
    "L_elbow",
    "R_elbow",
    "L_wrist",
    "R_wrist",
    "L_hip",
    "R_hip",
)
CONNECTIONS = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7))
DISPLAY_W, DISPLAY_H = 960, 540


def _log(msg: str) -> None:
    print(msg, flush=True)


def _load_sanity_evaluator() -> Any | None:
    """Carga evaluate_sanity_pose (mismo stub que preflight)."""
    try:
        pilot_path = IAMODEL_SANITY / "pilot_p1_stems.py"
        sanity_path = IAMODEL_SANITY / "sanity_pose.py"
        if not pilot_path.is_file() or not sanity_path.is_file():
            return None
        app = types.ModuleType("app")
        app.application = types.ModuleType("app.application")
        sys.modules.setdefault("app", app)
        sys.modules.setdefault("app.application", app.application)
        spec_p = importlib.util.spec_from_file_location(
            "app.application.pilot_p1_stems", pilot_path
        )
        pilot_mod = importlib.util.module_from_spec(spec_p)
        sys.modules["app.application.pilot_p1_stems"] = pilot_mod
        assert spec_p.loader is not None
        spec_p.loader.exec_module(pilot_mod)
        spec_s = importlib.util.spec_from_file_location("sanity_pose", sanity_path)
        sanity_mod = importlib.util.module_from_spec(spec_s)
        sys.modules["sanity_pose"] = sanity_mod
        assert spec_s.loader is not None
        spec_s.loader.exec_module(sanity_mod)
        return sanity_mod.evaluate_sanity_pose
    except Exception as exc:
        _log(f"[sanity] no se pudo cargar evaluate_sanity_pose: {exc}")
        return None


def _evaluate_clip_sanity(poses: np.ndarray) -> tuple[bool | None, dict[str, Any]]:
    fn = _load_sanity_evaluator()
    if fn is None:
        return None, {}
    try:
        return fn(poses)
    except Exception as exc:
        _log(f"[sanity] evaluate error: {exc}")
        return None, {}


def _culprit_frames_from_meta(smeta: dict[str, Any]) -> dict[int, list[str]]:
    """Frame → motivos según metadatos de sanity_pose (frame del pico / primer fallo)."""
    out: dict[int, list[str]] = {}
    if not smeta:
        return out

    def add(frame: Any, label: str) -> None:
        try:
            fi = int(frame)
        except (TypeError, ValueError):
            return
        if fi < 0:
            return
        out.setdefault(fi, [])
        if label not in out[fi]:
            out[fi].append(label)

    fr = smeta.get("fail_reason")
    if fr:
        mapping: list[tuple[str, str]] = [
            ("max_anchor_step_frame", "track_teleport_step"),
            ("max_keypoint_step_frame", "keypoint_teleport_step"),
            ("max_shoulder_width_ratio_step_frame", "shoulder_width_step"),
            ("shoulder_width_ratio_step_frame", "shoulder_collapse_expand"),
            ("max_shoulder_angle_step_frame", "shoulder_angle_step"),
        ]
        for key, label in mapping:
            if key in smeta:
                add(smeta.get(key), label)
        kind = smeta.get("orientation_fail_kind")
        if kind == "shoulder_width_collapse_expand":
            add(smeta.get("shoulder_width_ratio_step_frame"), "shoulder_collapse_expand")
        elif kind == "shoulder_width_ratio_step":
            add(smeta.get("max_shoulder_width_ratio_step_frame"), "shoulder_width_step")
        elif kind == "shoulder_line_angle_step":
            add(smeta.get("max_shoulder_angle_step_frame"), "shoulder_angle_step")
        if fr == "keypoint_teleport_step":
            add(smeta.get("max_keypoint_step_frame"), "keypoint_teleport_step")
        elif fr == "track_teleport_step":
            add(smeta.get("max_anchor_step_frame"), "track_teleport_step")

    return out


def _primary_fail_frame(smeta: dict[str, Any], playlist_reason: str | None) -> int | None:
    reason = (playlist_reason or smeta.get("fail_reason") or "").strip()
    keys_by_reason: dict[str, list[str]] = {
        "keypoint_teleport_step": ["max_keypoint_step_frame"],
        "track_teleport_step": ["max_anchor_step_frame"],
        "torso_orientation_step": [
            "shoulder_width_ratio_step_frame",
            "max_shoulder_width_ratio_step_frame",
            "max_shoulder_angle_step_frame",
        ],
    }
    for key in keys_by_reason.get(reason, []):
        if key in smeta:
            try:
                fi = int(smeta[key])
                if fi >= 0:
                    return fi
            except (TypeError, ValueError):
                pass
    culprits = _culprit_frames_from_meta(smeta)
    if culprits:
        return min(culprits.keys())
    return None


def _run_triton_extract(video: Path, out_dir: Path, *, triton_url: str, parallel: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PKG / "extract_clips.py"),
        "extract",
        "--video",
        str(video.resolve()),
        "--out",
        str(out_dir.resolve()),
        "--validate",
        "--parallel",
        str(max(1, parallel)),
    ]
    if triton_url:
        cmd.extend(["--triton-url", triton_url])
    _log("[extract] " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(PKG), check=True)
    users = sorted(out_dir.glob("user_*"))
    if not users:
        raise SystemExit(f"No hay user_* en {out_dir}")
    if len(users) > 1:
        _log(f"[extract] AVISO: {len(users)} usuarios; usando {users[0].name}")
    return users[0]


def _resolve_user_dir(video: Path, poses_dir: Path | None, out_dir: Path | None) -> Path:
    if poses_dir is not None:
        p = poses_dir.expanduser().resolve()
        if not p.is_dir():
            raise SystemExit(f"--poses-dir no existe: {p}")
        return p
    if out_dir is None:
        out_dir = Path("/tmp") / f"c1_pose_debug_{video.stem}"
    return out_dir / "user_0"


def _load_pose_bundle(user_dir: Path) -> dict:
    full_p = user_dir / "poses_full.npy"
    if not full_p.is_file():
        raise SystemExit(f"Falta {full_p}")
    poses_full = np.load(full_p)
    vm = None
    vm_p = user_dir / "valid_mask.npy"
    if vm_p.is_file():
        vm = np.load(vm_p).astype(bool)
    km = None
    km_p = user_dir / "keypoint_mask.npy"
    if km_p.is_file():
        km = np.load(km_p).astype(bool)
    meta = {}
    meta_p = user_dir.parent / "meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {
        "poses_full": poses_full,
        "valid_mask": vm,
        "keypoint_mask": km,
        "meta": meta,
        "user_dir": user_dir,
    }


def _visible_joint_mask(frame: np.ndarray) -> np.ndarray:
    fin = np.isfinite(frame).all(axis=-1)
    nonzero = np.abs(frame).sum(axis=-1) > 1e-7
    return fin & nonzero


def _torso_metrics(frame: np.ndarray) -> tuple[float, float, float] | None:
    """hip_mid_x, hip_mid_y, torso_len (coords normalizadas 0-1)."""
    sl, sr, hl, hr = frame[0], frame[1], frame[6], frame[7]
    if not (_visible_joint_mask(frame)[[0, 1, 6, 7]].all()):
        return None
    sm = (sl + sr) * 0.5
    hm = (hl + hr) * 0.5
    tl = float(np.linalg.norm(hm - sm))
    if tl < 1e-6:
        return None
    return float(hm[0]), float(hm[1]), tl


def _shoulder_width_ratio(frame: np.ndarray) -> float | None:
    tm = _torso_metrics(frame)
    if tm is None:
        return None
    sl, sr = frame[0], frame[1]
    sw = float(np.linalg.norm(sr - sl))
    return sw / tm[2]


def _shoulder_line_angle_deg(frame: np.ndarray) -> float | None:
    sl, sr = frame[0], frame[1]
    vis = _visible_joint_mask(frame)
    if not (vis[0] and vis[1]):
        return None
    v = sr - sl
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return None
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _angle_delta_deg(a: float, b: float) -> float:
    d = abs(b - a) % 360.0
    return min(d, 360.0 - d)


def _limb_swap_frame(frame: np.ndarray) -> bool:
    sl, sr, wl, wr = frame[0], frame[1], frame[4], frame[5]
    vis = _visible_joint_mask(frame)
    if not (vis[0] and vis[1] and vis[4] and vis[5]):
        return False
    d_l = float(np.linalg.norm(wl - sl))
    d_r = float(np.linalg.norm(wl - sr))
    e_l = float(np.linalg.norm(wr - sr))
    e_r = float(np.linalg.norm(wr - sl))
    return d_r < d_l * 0.85 and e_r < e_l * 0.85


def _frame_diagnostics(
    poses: np.ndarray,
    idx: int,
    valid_mask: np.ndarray | None,
    *,
    warmup_end: int = CFG_WARMUP_MIN,
    extra_issues: list[str] | None = None,
) -> dict:
    t = poses.shape[0]
    frame = poses[idx]
    vis = _visible_joint_mask(frame)
    nvis = int(vis.sum())
    diag: dict = {
        "frame": idx,
        "visible_joints": nvis,
        "valid_mask": bool(valid_mask[idx]) if valid_mask is not None and idx < len(valid_mask) else None,
        "finite_8": bool(nvis >= 8),
    }
    tm = _torso_metrics(frame)
    if tm:
        diag["torso_len"] = round(tm[2], 5)
        diag["shoulder_width_ratio"] = round(_shoulder_width_ratio(frame) or 0.0, 5)
    kp_i = -1
    prev = poses[idx - 1] if idx > 0 else frame
    if idx > 0:
        tm0 = _torso_metrics(prev)
        tm1 = _torso_metrics(frame)
        if tm0 and tm1:
            step = float(np.hypot(tm1[0] - tm0[0], tm1[1] - tm0[1]))
            diag["hip_mid_step"] = round(step, 5)
            diag["hip_mid_step_over_torso"] = round(step / max(tm1[2], 1e-6), 3)
        sw0 = _shoulder_width_ratio(prev)
        sw1 = _shoulder_width_ratio(frame)
        if sw0 is not None and sw1 is not None:
            diag["shoulder_width_delta"] = round(abs(sw1 - sw0), 4)
        max_kp = 0.0
        kp_i = -1
        if tm1:
            tl = tm1[2]
            for k in range(8):
                if not (vis[k] and _visible_joint_mask(prev)[k]):
                    continue
                d = float(np.linalg.norm(frame[k] - prev[k]))
                r = d / tl
                if r > max_kp:
                    max_kp, kp_i = r, k
            diag["max_kp_step_torso"] = round(max_kp, 3)
            if kp_i >= 0:
                diag["max_kp_joint"] = JOINT_NAMES[kp_i]
    missing = [JOINT_NAMES[k] for k in range(8) if not vis[k]]
    diag["missing_joints"] = missing
    highlight_joint = -1
    if idx > warmup_end:
        if diag.get("hip_mid_step_over_torso", 0) > CFG_TELEPORT_TORSO:
            diag["anchor_teleport"] = True
        ang0 = _shoulder_line_angle_deg(prev) if idx > 0 else None
        ang1 = _shoulder_line_angle_deg(frame)
        if ang0 is not None and ang1 is not None:
            dang = _angle_delta_deg(ang0, ang1)
            diag["shoulder_angle_delta_deg"] = round(dang, 2)
    flags: list[str] = []
    issues_es: list[str] = []
    if extra_issues:
        for it in extra_issues:
            flags.append(it)
            issues_es.append(FLAG_LABELS_ES.get(it, it))

    if idx > warmup_end:
        if diag.get("hip_mid_step_over_torso", 0) > CFG_TELEPORT_TORSO:
            flags.append("track_teleport_step")
            issues_es.append(FLAG_LABELS_ES["track_teleport_step"])
        if diag.get("max_kp_step_torso", 0) > CFG_KP_STEP:
            flags.append("keypoint_teleport_step")
            issues_es.append(FLAG_LABELS_ES["keypoint_teleport_step"])
            if kp_i >= 0:
                highlight_joint = kp_i
        if diag.get("shoulder_width_delta", 0) > CFG_SWR_STEP:
            flags.append("shoulder_width_step")
            issues_es.append(FLAG_LABELS_ES["shoulder_width_step"])
        if diag.get("shoulder_angle_delta_deg", 0) > CFG_SH_ANGLE:
            flags.append("shoulder_angle_step")
            issues_es.append(FLAG_LABELS_ES["shoulder_angle_step"])
    if _limb_swap_frame(frame):
        flags.append("limb_swap_frame")
        issues_es.append(FLAG_LABELS_ES["limb_swap_frame"])
    if nvis < 8:
        flags.append("incomplete_skeleton" if nvis < 5 else "low_joints")
        issues_es.append(
            FLAG_LABELS_ES["incomplete_skeleton"]
            if nvis < 5
            else FLAG_LABELS_ES["low_joints"]
        )
    if valid_mask is not None and idx < len(valid_mask) and not valid_mask[idx]:
        flags.append("vm_false")
        issues_es.append(FLAG_LABELS_ES["vm_false"])
    diag["flags"] = list(dict.fromkeys(flags))
    diag["issues_es"] = list(dict.fromkeys(issues_es))
    diag["highlight_joint"] = highlight_joint
    return diag


def _norm_to_px(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.zeros((8, 2), dtype=float)
    vis = _visible_joint_mask(frame)
    for k in range(8):
        if vis[k]:
            out[k, 0] = float(frame[k, 0]) * w
            out[k, 1] = float(frame[k, 1]) * h
        else:
            out[k] = np.nan
    return out


def _draw_frame(
    bgr: np.ndarray,
    pose_frame: np.ndarray,
    *,
    show_video: bool,
    diag: dict | None = None,
) -> Image.Image:
    h, w = bgr.shape[:2]
    if show_video:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
    else:
        img = Image.new("RGB", (w, h), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    pts = _norm_to_px(pose_frame, w, h)
    vis = _visible_joint_mask(pose_frame)
    highlight = int(diag.get("highlight_joint", -1)) if diag else -1
    bad_frame = bool(diag and diag.get("issues_es"))
    for a, b in CONNECTIONS:
        if vis[a] and vis[b] and np.isfinite(pts[a]).all() and np.isfinite(pts[b]).all():
            col = (255, 60, 200) if (a == highlight or b == highlight) else (0, 255, 120)
            draw.line([tuple(pts[a]), tuple(pts[b])], fill=col, width=3)
        elif not (vis[a] and vis[b]):
            mid_x, mid_y = w // 2, h // 2
            if vis[a] and np.isfinite(pts[a]).all():
                draw.line([tuple(pts[a]), (mid_x, mid_y)], fill=(120, 60, 60), width=2)
            if vis[b] and np.isfinite(pts[b]).all():
                draw.line([tuple(pts[b]), (mid_x, mid_y)], fill=(120, 60, 60), width=2)
    for k in range(8):
        label = f"{k}:{JOINT_NAMES[k].split('_')[-1][:1]}"
        if not vis[k] or not np.isfinite(pts[k]).all():
            y0 = 28 + k * 22
            draw.rectangle([8, y0, 210, y0 + 18], fill=(40, 0, 0))
            draw.text((12, y0 + 2), f"— {label} ausente", fill=(255, 140, 140))
            continue
        if k == highlight:
            color = (255, 0, 255)
            r = 9
        else:
            color = (255, 220, 0)
            r = 6
        x, y = int(pts[k][0]), int(pts[k][1])
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255))
        draw.text((x + 8, y - 8), label, fill=(255, 255, 255))
    banner_h = 78 if diag and (diag.get("issues_es") or bad_frame) else 0
    if banner_h:
        draw.rectangle([0, 0, w, banner_h], fill=(90, 0, 0) if bad_frame else (40, 40, 0))
        y_txt = 6
        if diag and diag.get("issues_es"):
            draw.text((10, y_txt), " | ".join(diag["issues_es"][:3]), fill=(255, 230, 200))
            y_txt += 22
        if diag and diag.get("missing_joints"):
            miss = ", ".join(j.split("_")[-1] for j in diag["missing_joints"][:6])
            draw.text((10, y_txt), f"Faltan: {miss}", fill=(255, 180, 180))
            y_txt += 20
        if diag:
            parts = []
            if "max_kp_joint" in diag:
                parts.append(f"salto max en {diag['max_kp_joint']}")
            if "hip_mid_step_over_torso" in diag:
                parts.append(f"torso step {diag['hip_mid_step_over_torso']}")
            if parts:
                draw.text((10, y_txt), " · ".join(parts), fill=(255, 255, 160))
    return img


def _format_diag(d: dict) -> str:
    lines = [
        f"Frame {d['frame']}",
        f"  joints visibles: {d['visible_joints']}/8",
        f"  valid_mask: {d.get('valid_mask')}",
    ]
    if d.get("missing_joints"):
        lines.append("  ausentes: " + ", ".join(d["missing_joints"]))
    for k in (
        "torso_len",
        "shoulder_width_ratio",
        "hip_mid_step_over_torso",
        "max_kp_step_torso",
        "max_kp_joint",
        "shoulder_width_delta",
        "shoulder_angle_delta_deg",
    ):
        if k in d:
            lines.append(f"  {k}: {d[k]}")
    if d.get("issues_es"):
        lines.append("  PROBLEMAS:")
        for issue in d["issues_es"]:
            lines.append(f"    · {issue}")
    elif d.get("flags"):
        lines.append("  flags: " + ", ".join(d["flags"]))
    lines.append("")
    lines.append("Joints: " + ", ".join(f"{i}={JOINT_NAMES[i][:1]}" for i in range(8)))
    return "\n".join(lines)


def _format_clip_sanity_summary(
    smeta: dict[str, Any],
    playlist_reason: str | None,
    culprit: dict[int, list[str]],
) -> str:
    lines: list[str] = ["=== CLIP (sanity_pose) ==="]
    ok_reason = smeta.get("fail_reason")
    pr = playlist_reason or ok_reason
    if pr:
        lines.append(f"FAIL clip: {pr}")
        lines.append(f"  → {FLAG_LABELS_ES.get(str(pr), str(pr))}")
    elif smeta:
        lines.append("sanity clip: OK")
    pf = _primary_fail_frame(smeta, playlist_reason)
    if pf is not None:
        lines.append(f"Ir con [F]: frame ~{pf}")
    for key, label in (
        ("max_keypoint_step_torso_l", "pico kp/torso"),
        ("max_anchor_step_ratio", "pico cadera-hombro/torso"),
        ("max_shoulder_width_ratio_step", "pico ancho hombros"),
        ("max_shoulder_angle_step_deg", "pico ángulo hombros (°)"),
        ("teleport_warmup_end_frame", "fin warmup"),
    ):
        if key in smeta:
            lines.append(f"  {label}: {smeta[key]}")
    if culprit:
        fr_sorted = sorted(culprit.keys())
        preview = ", ".join(str(x) for x in fr_sorted[:24])
        if len(fr_sorted) > 24:
            preview += f", … (+{len(fr_sorted) - 24})"
        lines.append(f"Frames señalados: {preview}")
    lines.append("")
    return "\n".join(lines)


def _scan_bad_frames(
    poses: np.ndarray,
    valid_mask: np.ndarray | None,
    culprit: dict[int, list[str]] | None = None,
) -> list[int]:
    bad: list[int] = []
    seen: set[int] = set()
    if culprit:
        for fi in culprit:
            if fi not in seen:
                seen.add(fi)
                bad.append(fi)
    for i in range(poses.shape[0]):
        extra = (culprit or {}).get(i)
        d = _frame_diagnostics(poses, i, valid_mask, extra_issues=extra)
        if d.get("flags") and i not in seen:
            seen.add(i)
            bad.append(i)
    bad.sort()
    return bad


def _export_frames(
    video: Path,
    poses: np.ndarray,
    valid_mask: np.ndarray | None,
    export_dir: Path,
    *,
    every: int = 1,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No abre vídeo: {video}")
    t_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    t_pose = poses.shape[0]
    n = min(t_video, t_pose) if t_video else t_pose
    _log(f"[export] {n} frames → {export_dir}")
    i = 0
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every != 0:
            i += 1
            continue
        diag = _frame_diagnostics(poses, i, valid_mask)
        img = _draw_frame(frame, poses[i], show_video=True, diag=diag)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 480, 120], fill=(0, 0, 0, 180))
        draw.text((8, 8), _format_diag(diag), fill=(255, 255, 200))
        img.save(export_dir / f"frame_{i:05d}.jpg", quality=92)
        i += 1
    cap.release()
    bad = _scan_bad_frames(poses, valid_mask)
    (export_dir / "bad_frames.txt").write_text("\n".join(map(str, bad)), encoding="utf-8")
    _log(f"[export] frames sospechosos: {len(bad)} → bad_frames.txt")


def _clip_paths_for_bundle(video: Path, bundle: dict) -> dict[str, str]:
    user_dir = Path(bundle["user_dir"]).resolve()
    clip_dir = user_dir.parent
    out = {
        "video": str(video.resolve()),
        "clip_dir": str(clip_dir),
        "user_dir": str(user_dir),
        "poses_npy": str(user_dir / "poses.npy"),
        "poses_full": str(user_dir / "poses_full.npy"),
        "valid_mask": str(user_dir / "valid_mask.npy"),
    }
    meta_p = clip_dir / "meta.json"
    if meta_p.is_file():
        out["meta_json"] = str(meta_p)
    return out


def _load_playlist_csv(path: Path) -> list[dict[str, str]]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"No existe playlist CSV: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"CSV vacío: {path}")
    return rows


def run_tk(
    video: Path,
    bundle: dict,
    *,
    playlist_meta: dict[str, str] | None = None,
    play_fps: float = 0.0,
) -> str:
    try:
        import tkinter as tk
        from PIL import ImageTk
    except Exception as e:
        raise SystemExit(
            f"No hay GUI ({e}). Usa --export-dir o SSH con -Y/-X y DISPLAY.\n"
            "Ej.: python3 scripts/c1_pose_debug_viewer.py --video ... --export-dir /tmp/dbg"
        ) from e

    poses = bundle["poses_full"]
    valid_mask = bundle["valid_mask"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No abre vídeo: {video}")
    t_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    t_pose = poses.shape[0]
    n = min(t_video, t_pose) if t_video > 0 else t_pose
    if t_video and abs(t_video - t_pose) > 2:
        _log(f"[sync] AVISO video_T={t_video} pose_T={t_pose} — usando n={n}")

    warmup_end = int(
        bundle.get("sanity_meta", {}).get("teleport_warmup_end_frame") or CFG_WARMUP_MIN
    )
    playlist_reason = (playlist_meta or {}).get("sanity_fail_reason") if playlist_meta else None
    smeta = bundle.get("sanity_meta") or {}
    culprit = _culprit_frames_from_meta(smeta)
    bad_frames = _scan_bad_frames(poses, valid_mask, culprit)
    fail_frame = _primary_fail_frame(smeta, playlist_reason)
    clip_summary = _format_clip_sanity_summary(smeta, playlist_reason, culprit)

    idx = {"i": fail_frame if fail_frame is not None else 0}

    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if play_fps and play_fps > 0:
        delay_ms = max(20, int(1000.0 / play_fps))
    elif vfps > 1:
        delay_ms = max(20, int(1000.0 / min(vfps, 30.0)))
    else:
        delay_ms = 80

    play = {"on": False, "after": None}

    action = {"v": "quit"}

    root = tk.Tk()
    title = f"C1 pose debug — {video.name}"
    if playlist_meta:
        title = (
            f"[{playlist_meta.get('idx', '?')}/{playlist_meta.get('total', '?')}] "
            f"cat={playlist_meta.get('category', '')} — {video.name}"
        )
    root.title(title)
    root.geometry("1200x720")

    clip_paths = _clip_paths_for_bundle(video, bundle)

    frm_top = tk.Frame(root)
    frm_top.pack(fill=tk.X, padx=8, pady=4)
    top_line = clip_paths["user_dir"]
    if playlist_meta and playlist_meta.get("sanity_fail_reason"):
        top_line += f"  |  FAIL: {playlist_meta['sanity_fail_reason']}"
    tk.Label(frm_top, text=top_line, anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)

    frm_video = tk.Frame(root)
    frm_video.pack(fill=tk.X, padx=8, pady=(0, 4))
    tk.Label(frm_video, text="Vídeo:", width=6, anchor="w").pack(side=tk.LEFT)
    var_video = tk.StringVar(value=clip_paths["video"])
    ent_video = tk.Entry(frm_video, textvariable=var_video, font=("DejaVu Sans Mono", 9))
    ent_video.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
    lbl_copy_ok = tk.Label(frm_video, text="", fg="#2a7", width=18, anchor="w")

    def _copy_to_clipboard(text: str, label: str) -> None:
        if not text:
            lbl_copy_ok.config(text="(vacío)", fg="#a52")
            return
        try:
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update_idletasks()
            lbl_copy_ok.config(text=f"Copiado: {label}", fg="#2a7")
            _log(f"[clipboard] {label}: {text}")
        except tk.TclError as exc:
            lbl_copy_ok.config(text="clipboard falló", fg="#a52")
            _log(f"[clipboard] error: {exc}")

    def _select_all_video(_event=None):
        ent_video.select_range(0, tk.END)
        ent_video.icursor(tk.END)
        return "break"

    ent_video.bind("<Control-a>", _select_all_video)
    ent_video.bind("<Control-A>", _select_all_video)

    tk.Button(
        frm_video,
        text="Copiar vídeo",
        command=lambda: _copy_to_clipboard(clip_paths["video"], "vídeo"),
    ).pack(side=tk.LEFT, padx=2)
    tk.Button(
        frm_video,
        text="Copiar clip",
        command=lambda: _copy_to_clipboard(clip_paths["clip_dir"], "clip_dir"),
    ).pack(side=tk.LEFT, padx=2)
    tk.Button(
        frm_video,
        text="Copiar poses.npy",
        command=lambda: _copy_to_clipboard(clip_paths["poses_npy"], "poses.npy"),
    ).pack(side=tk.LEFT, padx=2)
    tk.Button(
        frm_video,
        text="Copiar poses_full",
        command=lambda: _copy_to_clipboard(clip_paths["poses_full"], "poses_full.npy"),
    ).pack(side=tk.LEFT, padx=2)
    lbl_copy_ok.pack(side=tk.LEFT, padx=6)

    frm_mid = tk.Frame(root)
    frm_mid.pack(fill=tk.BOTH, expand=True)
    canvas = tk.Label(frm_mid)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    txt = tk.Text(frm_mid, width=42, font=("DejaVu Sans Mono", 10))
    txt.pack(side=tk.RIGHT, fill=tk.Y)

    show_video = tk.BooleanVar(value=True)
    btn_play = None

    def _fill_info_panel(diag: dict, frame_i: int) -> None:
        txt.delete("1.0", tk.END)
        txt.insert(tk.END, "=== Rutas (seleccionar + Ctrl+C) ===\n")
        for key in ("video", "clip_dir", "user_dir", "poses_npy", "poses_full", "valid_mask"):
            if key in clip_paths:
                txt.insert(tk.END, f"{key}:\n  {clip_paths[key]}\n")
        txt.insert(tk.END, clip_summary)
        txt.insert(tk.END, _format_diag(diag))
        if frame_i in bad_frames:
            txt.insert(tk.END, "\n*** frame marcado (heurística / sanity) ***\n")
        if fail_frame is not None and frame_i == fail_frame:
            txt.insert(tk.END, "\n>>> FRAME CULPABLE sanity <<<\n")

    def stop_play() -> None:
        play["on"] = False
        if play["after"] is not None:
            root.after_cancel(play["after"])
            play["after"] = None
        if btn_play is not None:
            btn_play.config(text="▶ Play")

    def render():
        stop_play()
        i = max(0, min(idx["i"], n - 1))
        idx["i"] = i
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        extra = culprit.get(i)
        diag = _frame_diagnostics(
            poses, i, valid_mask, warmup_end=warmup_end, extra_issues=extra
        )
        if fail_frame is not None and i == fail_frame:
            diag.setdefault("issues_es", [])
            if "FAIL principal (sanity)" not in diag["issues_es"]:
                diag["issues_es"].insert(0, "FAIL principal (sanity)")
        img = _draw_frame(frame, poses[i], show_video=show_video.get(), diag=diag)
        if img.width != DISPLAY_W or img.height != DISPLAY_H:
            img = img.resize((DISPLAY_W, DISPLAY_H), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        canvas.configure(image=photo)
        canvas.image = photo
        _fill_info_panel(diag, i)
        scale.set(i)

    scale = tk.Scale(root, from_=0, to=max(0, n - 1), orient=tk.HORIZONTAL, length=900, command=lambda _v: None)
    scale.pack(padx=8, pady=4)

    def on_scale(v):
        idx["i"] = int(float(v))
        render()

    scale.config(command=on_scale)

    frm_btn = tk.Frame(root)
    frm_btn.pack(fill=tk.X, padx=8, pady=4)

    def step(d: int):
        stop_play()
        idx["i"] = max(0, min(n - 1, idx["i"] + d))
        render()

    def tick_play() -> None:
        if not play["on"]:
            return
        if idx["i"] >= n - 1:
            stop_play()
            return
        idx["i"] += 1
        i = idx["i"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            stop_play()
            return
        extra = culprit.get(i)
        diag = _frame_diagnostics(
            poses, i, valid_mask, warmup_end=warmup_end, extra_issues=extra
        )
        img = _draw_frame(frame, poses[i], show_video=show_video.get(), diag=diag)
        if img.width != DISPLAY_W or img.height != DISPLAY_H:
            img = img.resize((DISPLAY_W, DISPLAY_H), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        canvas.configure(image=photo)
        canvas.image = photo
        _fill_info_panel(diag, i)
        scale.set(i)
        play["after"] = root.after(delay_ms, tick_play)

    def toggle_play() -> None:
        if play["on"]:
            stop_play()
            return
        play["on"] = True
        if btn_play is not None:
            btn_play.config(text="⏸ Pausa")
        tick_play()

    def jump_fail() -> None:
        if fail_frame is None:
            jump_bad(1 if bad_frames else 0)
            return
        stop_play()
        idx["i"] = max(0, min(n - 1, fail_frame))
        render()

    tk.Button(frm_btn, text="◀ -1", command=lambda: step(-1)).pack(side=tk.LEFT)
    tk.Button(frm_btn, text="+1 ▶", command=lambda: step(1)).pack(side=tk.LEFT, padx=4)
    btn_play = tk.Button(frm_btn, text="▶ Play", command=toggle_play)
    btn_play.pack(side=tk.LEFT, padx=8)
    tk.Button(frm_btn, text="⏭ FAIL (F)", command=jump_fail).pack(side=tk.LEFT, padx=4)
    tk.Checkbutton(frm_btn, text="Vídeo de fondo", variable=show_video, command=render).pack(side=tk.LEFT, padx=8)

    def jump_bad(delta: int):
        stop_play()
        if not bad_frames:
            return
        i = idx["i"]
        if delta < 0:
            prev = [b for b in bad_frames if b < i]
            idx["i"] = prev[-1] if prev else bad_frames[0]
        else:
            nxt = [b for b in bad_frames if b > i]
            idx["i"] = nxt[0] if nxt else bad_frames[-1]
        render()

    tk.Button(frm_btn, text="◀ bad", command=lambda: jump_bad(-1)).pack(side=tk.LEFT, padx=12)
    tk.Button(frm_btn, text="bad ▶", command=lambda: jump_bad(1)).pack(side=tk.LEFT)
    tk.Label(frm_btn, text=f"  sospechosos: {len(bad_frames)}").pack(side=tk.LEFT)

    if playlist_meta:

        def go_prev_clip():
            action["v"] = "prev"
            root.destroy()

        def go_next_clip():
            action["v"] = "next"
            root.destroy()

        tk.Button(frm_btn, text="◀ clip (P)", command=go_prev_clip).pack(side=tk.RIGHT, padx=4)
        tk.Button(frm_btn, text="clip ▶ (N)", command=go_next_clip).pack(side=tk.RIGHT)

    def quit_all():
        action["v"] = "quit"
        root.destroy()

    root.bind("<Left>", lambda _e: step(-1))
    root.bind("<Right>", lambda _e: step(1))
    root.bind("<space>", lambda _e: toggle_play())
    root.bind("<f>", lambda _e: jump_fail())
    root.bind("<F>", lambda _e: jump_fail())
    root.bind("<p>", lambda _e: go_prev_clip() if playlist_meta else None)
    root.bind("<P>", lambda _e: go_prev_clip() if playlist_meta else None)
    root.bind("<n>", lambda _e: go_next_clip() if playlist_meta else None)
    root.bind("<N>", lambda _e: go_next_clip() if playlist_meta else None)
    root.bind("<q>", lambda _e: quit_all())
    render()
    root.mainloop()
    cap.release()
    return action["v"]


def _run_playlist(args: argparse.Namespace) -> int:
    rows = _load_playlist_csv(args.playlist_csv)
    start = max(0, int(args.playlist_start) - 1)
    pos = min(start, len(rows) - 1)
    while 0 <= pos < len(rows):
        row = rows[pos]
        video_s = (row.get("video_path") or "").strip()
        if not video_s:
            _log(f"[skip] idx={row.get('idx')} sin video_path — cat {row.get('category')}")
            pos += 1
            continue
        video = Path(video_s).expanduser()
        if not video.is_file():
            _log(f"[skip] vídeo no existe: {video}")
            pos += 1
            continue
        user_dir_s = (row.get("user_dir") or "").strip()
        if not user_dir_s:
            clip_dir = Path((row.get("clip_dir") or "").strip() or ".")
            users = sorted(clip_dir.glob("user_*")) if clip_dir.is_dir() else []
            if not users:
                _log(f"[skip] idx={row.get('idx')} sin user_dir")
                pos += 1
                continue
            user_dir = users[0]
        else:
            user_dir = Path(user_dir_s).expanduser()
        if not user_dir.is_dir():
            _log(f"[skip] user_dir no existe: {user_dir}")
            pos += 1
            continue
        bundle = _load_pose_bundle(user_dir.resolve())
        _ok, smeta = _evaluate_clip_sanity(bundle["poses_full"])
        bundle["sanity_meta"] = smeta
        meta = dict(row)
        meta["total"] = str(len(rows))
        _log(
            f"[playlist] {meta.get('idx')}/{len(rows)} cat={meta.get('category')} "
            f"reason={meta.get('sanity_fail_reason')} video={video.name}"
        )
        if args.export_dir:
            out_sub = args.export_dir.expanduser().resolve() / f"idx_{meta.get('idx', pos + 1):03d}"
            _export_frames(
                video,
                bundle["poses_full"],
                bundle["valid_mask"],
                out_sub,
                every=max(1, args.export_every),
            )
            pos += 1
            continue
        nav = run_tk(video, bundle, playlist_meta=meta, play_fps=float(args.play_fps))
        if nav == "next":
            pos += 1
        elif nav == "prev":
            pos = max(0, pos - 1)
        else:
            break
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Visor vídeo + extracción Triton C1-like")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument(
        "--playlist-csv",
        type=Path,
        default=None,
        help="CSV de export_sanity_fail_sample_csv.py (modo lista de clips FAIL)",
    )
    ap.add_argument(
        "--playlist-start",
        type=int,
        default=1,
        metavar="N",
        help="Fila idx del CSV por la que empezar (default 1)",
    )
    ap.add_argument(
        "--poses-dir",
        type=Path,
        default=None,
        help="user_X con poses_full.npy (omite extracción Triton)",
    )
    ap.add_argument("--out", type=Path, default=None, help="Salida extract (default /tmp/c1_pose_debug_<stem>)")
    ap.add_argument("--skip-extract", action="store_true", help="Requiere --poses-dir o --out/user_0 ya extraído")
    ap.add_argument("--triton-url", type=str, default=os.environ.get("KANVIS_TRITON_URL", ""))
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Sin tkinter: escribe JPG por frame + bad_frames.txt",
    )
    ap.add_argument("--export-every", type=int, default=1, help="Cada N frames al exportar")
    ap.add_argument(
        "--play-fps",
        type=float,
        default=0.0,
        help="Velocidad Play (0 = FPS del vídeo o ~12)",
    )
    args = ap.parse_args()

    if args.playlist_csv:
        return _run_playlist(args)

    if args.video is None:
        raise SystemExit("Indica --video o --playlist-csv")

    video = args.video.expanduser().resolve()
    if not video.is_file():
        raise SystemExit(f"No existe vídeo: {video}")

    user_dir: Path | None = None
    if args.poses_dir:
        user_dir = args.poses_dir.expanduser().resolve()
    elif args.skip_extract:
        out = (args.out or Path("/tmp") / f"c1_pose_debug_{video.stem}").resolve()
        user_dir = out / "user_0"
    elif args.out and (args.out / "user_0" / "poses_full.npy").is_file():
        user_dir = args.out / "user_0"
        _log(f"[skip] usando extract existente {user_dir}")
    else:
        out = (args.out or Path("/tmp") / f"c1_pose_debug_{video.stem}").resolve()
        user_dir = _run_triton_extract(video, out, triton_url=args.triton_url, parallel=args.parallel)

    bundle = _load_pose_bundle(user_dir)
    _ok, smeta = _evaluate_clip_sanity(bundle["poses_full"])
    bundle["sanity_meta"] = smeta
    _log(
        f"[poses] T={bundle['poses_full'].shape[0]} "
        f"vm={'sí' if bundle['valid_mask'] is not None else 'no'} "
        f"dir={bundle['user_dir']}"
    )
    if smeta.get("fail_reason"):
        _log(f"[sanity] FAIL={smeta.get('fail_reason')}")

    if args.export_dir:
        _export_frames(
            video,
            bundle["poses_full"],
            bundle["valid_mask"],
            args.export_dir.expanduser().resolve(),
            every=max(1, args.export_every),
        )
        return 0

    run_tk(video, bundle, play_fps=float(args.play_fps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())