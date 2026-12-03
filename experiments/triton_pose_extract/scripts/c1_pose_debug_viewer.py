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
  # Atajos: P / N = clip anterior / siguiente · Q = salir
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PKG = Path(__file__).resolve().parents[1]
IAMODEL_SANITY = PKG.parents[1] / "sanity"
REPO_ROOT = PKG.parents[2]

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


def _frame_diagnostics(poses: np.ndarray, idx: int, valid_mask: np.ndarray | None) -> dict:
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
    if idx > 0:
        prev = poses[idx - 1]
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
    flags = []
    if diag.get("hip_mid_step_over_torso", 0) > 0.45:
        flags.append("teleport_torso?")
    if diag.get("max_kp_step_torso", 0) > 0.38:
        flags.append("teleport_kp?")
    if diag.get("shoulder_width_delta", 0) > 0.25:
        flags.append("shoulder_jump?")
    if nvis < 5:
        flags.append("low_joints")
    if valid_mask is not None and idx < len(valid_mask) and not valid_mask[idx]:
        flags.append("vm_false")
    diag["flags"] = flags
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
    for a, b in CONNECTIONS:
        if vis[a] and vis[b] and np.isfinite(pts[a]).all() and np.isfinite(pts[b]).all():
            draw.line(
                [tuple(pts[a]), tuple(pts[b])],
                fill=(0, 255, 120),
                width=3,
            )
    for k in range(8):
        if not vis[k] or not np.isfinite(pts[k]).all():
            continue
        color = (255, 80, 80) if not vis[k] else (255, 220, 0)
        x, y = int(pts[k][0]), int(pts[k][1])
        r = 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255))
        draw.text((x + 8, y - 8), str(k), fill=(255, 255, 255))
    return img


def _format_diag(d: dict) -> str:
    lines = [
        f"Frame {d['frame']}",
        f"  joints visibles: {d['visible_joints']}/8",
        f"  valid_mask: {d.get('valid_mask')}",
    ]
    for k in ("torso_len", "shoulder_width_ratio", "hip_mid_step_over_torso", "max_kp_step_torso", "max_kp_joint", "shoulder_width_delta"):
        if k in d:
            lines.append(f"  {k}: {d[k]}")
    if d.get("flags"):
        lines.append("  FLAGS: " + ", ".join(d["flags"]))
    lines.append("")
    lines.append("Joints: " + ", ".join(f"{i}={JOINT_NAMES[i][:1]}" for i in range(8)))
    return "\n".join(lines)


def _scan_bad_frames(poses: np.ndarray, valid_mask: np.ndarray | None) -> list[int]:
    bad = []
    for i in range(poses.shape[0]):
        d = _frame_diagnostics(poses, i, valid_mask)
        if d.get("flags"):
            bad.append(i)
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
        img = _draw_frame(frame, poses[i], show_video=True)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 480, 120], fill=(0, 0, 0, 180))
        draw.text((8, 8), _format_diag(diag), fill=(255, 255, 200))
        img.save(export_dir / f"frame_{i:05d}.jpg", quality=92)
        i += 1
    cap.release()
    bad = _scan_bad_frames(poses, valid_mask)
    (export_dir / "bad_frames.txt").write_text("\n".join(map(str, bad)), encoding="utf-8")
    _log(f"[export] frames sospechosos: {len(bad)} → bad_frames.txt")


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

    bad_frames = _scan_bad_frames(poses, valid_mask)
    idx = {"i": 0}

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

    frm_top = tk.Frame(root)
    frm_top.pack(fill=tk.X, padx=8, pady=4)
    top_line = str(bundle["user_dir"])
    if playlist_meta and playlist_meta.get("sanity_fail_reason"):
        top_line += f"  |  FAIL: {playlist_meta['sanity_fail_reason']}"
    tk.Label(frm_top, text=top_line, anchor="w").pack(side=tk.LEFT)

    frm_mid = tk.Frame(root)
    frm_mid.pack(fill=tk.BOTH, expand=True)
    canvas = tk.Label(frm_mid)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    txt = tk.Text(frm_mid, width=42, font=("DejaVu Sans Mono", 10))
    txt.pack(side=tk.RIGHT, fill=tk.Y)

    show_video = tk.BooleanVar(value=True)

    def render():
        i = max(0, min(idx["i"], n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        diag = _frame_diagnostics(poses, i, valid_mask)
        img = _draw_frame(frame, poses[i], show_video=show_video.get())
        if img.width != DISPLAY_W or img.height != DISPLAY_H:
            img = img.resize((DISPLAY_W, DISPLAY_H), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        canvas.configure(image=photo)
        canvas.image = photo
        txt.delete("1.0", tk.END)
        txt.insert(tk.END, _format_diag(diag))
        if i in bad_frames:
            txt.insert(tk.END, "\n*** frame en lista sospechosa (sanity-like) ***\n")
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
        idx["i"] = max(0, min(n - 1, idx["i"] + d))
        render()

    tk.Button(frm_btn, text="◀ -1", command=lambda: step(-1)).pack(side=tk.LEFT)
    tk.Button(frm_btn, text="+1 ▶", command=lambda: step(1)).pack(side=tk.LEFT, padx=4)
    tk.Checkbutton(frm_btn, text="Vídeo de fondo", variable=show_video, command=render).pack(side=tk.LEFT, padx=8)

    def jump_bad(delta: int):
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
        nav = run_tk(video, bundle, playlist_meta=meta)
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
    _log(
        f"[poses] T={bundle['poses_full'].shape[0]} "
        f"vm={'sí' if bundle['valid_mask'] is not None else 'no'} "
        f"dir={bundle['user_dir']}"
    )

    if args.export_dir:
        _export_frames(
            video,
            bundle["poses_full"],
            bundle["valid_mask"],
            args.export_dir.expanduser().resolve(),
            every=max(1, args.export_every),
        )
        return 0

    run_tk(video, bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())