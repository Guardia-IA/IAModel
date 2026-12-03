"""Comprueba si la secuencia de poses es estable (sin saltos / extremidades anómalas)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.application.pilot_p1_stems import parse_overlap_stem

SHOULDER_L, SHOULDER_R = 0, 1
ELBOW_L, ELBOW_R = 2, 3
WRIST_L, WRIST_R = 4, 5
HIP_L, HIP_R = 6, 7

_BONES_ARM_L = ((SHOULDER_L, ELBOW_L), (ELBOW_L, WRIST_L))
_BONES_ARM_R = ((SHOULDER_R, ELBOW_R), (ELBOW_R, WRIST_R))


@dataclass(frozen=True)
class SanityPoseConfig:
    min_valid_torso_ratio: float = 0.0
    hip_jump_torso_l: float = 0.75
    scale_jump_ratio: float = 0.40
    max_identity_break_frac: float = 0.08
    max_wrist_torso_dist: float = 2.75
    warmup_head_frac: float = 0.20
    warmup_min_frames: int = 4
    # Un frame suelto con el brazo cruzando el cuerpo no tira el clip.
    # Solo cuenta un swap si los hombros están separados (frente) y las DOS muñecas
    # quedan en el lado contrario. Perfil / espaldas (hombros juntos) no cuenta.
    max_limb_swap_frames: int = 3
    min_shoulder_width_for_limb_swap: float = 0.40
    min_frames: int = 8
    # Brazo plegado / giro: codo-muñeca corto vs torso (perspectiva) sin ser glitch.
    min_bone_length_torso_ratio: float = 0.008
    max_bone_length_torso_ratio: float = 3.5
    max_bad_bone_frame_frac: float = 0.10
    min_bad_bone_frames_floor: int = 3
    # Solape N+N+1: salto cadera último torso válido prev → primero válido next.
    stitch_overlap_enabled: bool = True
    stitch_max_hip_jump_torso_l: float = 0.75
    # Fracción mínima 8/8 (0 = desactivado; oclusión/muñecas → usar wrists_visible + HAR).
    min_full_skeleton_frame_ratio: float = 0.0
    # Un salto frame-a-frame de hombro o cadera por encima de esto → teleport / switch track.
    max_single_step_teleport_torso_l: float = 0.45
    # Giro de torso / hombros entre frames (glitch de track, no oclusión lenta).
    max_shoulder_width_ratio_step: float = 0.25
    max_shoulder_angle_step_deg: float = 40.0
    min_shoulder_width_for_angle_check: float = 0.12
    min_collapsed_shoulder_width_torso_ratio: float = 0.06
    collapsed_shoulder_expand_min_step: float = 0.08
    max_keypoint_step_torso_l: float = 0.38
    # Giro natural (frente → perfil → frente): ancho de hombros colapsa sin salto de cadera.
    profile_turn_grace_enabled: bool = True
    profile_turn_recover_frames: int = 16
    profile_turn_recover_swr_frac: float = 0.55
    # Si el ancla (cadera/hombro) se mueve tanto en un frame, no es solo perfil.
    profile_turn_max_anchor_step: float = 0.32


def _finite_point(p: np.ndarray) -> bool:
    return bool(p.shape == (2,) and np.isfinite(p).all())


def _count_full_skeleton_keypoints(frame: np.ndarray) -> int:
    n = min(8, int(frame.shape[0]))
    return sum(1 for k in range(n) if _finite_point(frame[k]))


def _first_full_skeleton_frame_index(xy: np.ndarray) -> int | None:
    for i in range(int(xy.shape[0])):
        if _count_full_skeleton_keypoints(xy[i]) >= 8:
            return i
    return None


def _last_full_skeleton_frame_index(xy: np.ndarray) -> int | None:
    for i in range(int(xy.shape[0]) - 1, -1, -1):
        if _count_full_skeleton_keypoints(xy[i]) >= 8:
            return i
    return None


def _first_track_frame_index(xy: np.ndarray) -> int | None:
    for i in range(int(xy.shape[0])):
        if _torso_metrics(xy[i]) is not None:
            return i
    return None


def _last_track_frame_index(xy: np.ndarray) -> int | None:
    for i in range(int(xy.shape[0]) - 1, -1, -1):
        if _torso_metrics(xy[i]) is not None:
            return i
    return None


def _frame_has_skeleton_signal(frame: np.ndarray) -> bool:
    if _count_full_skeleton_keypoints(frame) > 0:
        return True
    return _torso_metrics(frame) is not None


def _shoulder_mid(frame: np.ndarray) -> np.ndarray | None:
    sl, sr = frame[SHOULDER_L], frame[SHOULDER_R]
    if not all(_finite_point(x) for x in (sl, sr)):
        return None
    return (sl + sr) * 0.5


def _shoulder_width_torso_ratio(frame: np.ndarray) -> float | None:
    tm = _torso_metrics(frame)
    if tm is None:
        return None
    sl, sr = frame[SHOULDER_L], frame[SHOULDER_R]
    if not all(_finite_point(x) for x in (sl, sr)):
        return None
    _, tl = tm
    sw = float(np.linalg.norm(sr - sl))
    return sw / tl


def _shoulder_line_angle_deg(frame: np.ndarray) -> float | None:
    sl, sr = frame[SHOULDER_L], frame[SHOULDER_R]
    if not all(_finite_point(x) for x in (sl, sr)):
        return None
    v = sr - sl
    if float(np.linalg.norm(v)) < 1e-6:
        return None
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _angle_delta_deg(a: float, b: float) -> float:
    d = abs(b - a) % 360.0
    return min(d, 360.0 - d)


def _anchor_step_torso_ratio_at(
    i: int,
    hip_centers: list[np.ndarray | None],
    shoulder_mids: list[np.ndarray | None],
    torso_lens: np.ndarray,
) -> float:
    if i <= 0:
        return 0.0
    tl = float(torso_lens[i]) if np.isfinite(torso_lens[i]) else 0.0
    if tl < 1e-6:
        return 0.0
    step_ratios: list[float] = []
    if hip_centers[i] is not None and hip_centers[i - 1] is not None:
        hip_step = float(np.linalg.norm(hip_centers[i] - hip_centers[i - 1]))  # type: ignore[arg-type]
        step_ratios.append(hip_step / tl)
    if shoulder_mids[i] is not None and shoulder_mids[i - 1] is not None:
        sh_step = float(np.linalg.norm(shoulder_mids[i] - shoulder_mids[i - 1]))  # type: ignore[arg-type]
        step_ratios.append(sh_step / tl)
    return max(step_ratios) if step_ratios else 0.0


def _reference_shoulder_width_ratio(xy: np.ndarray, i: int, *, lookback: int = 12) -> float | None:
    lo = max(0, i - lookback)
    vals: list[float] = []
    for j in range(lo, i):
        swr = _shoulder_width_torso_ratio(xy[j])
        if swr is not None:
            vals.append(swr)
    if vals:
        return max(vals)
    if i > 0:
        return _shoulder_width_torso_ratio(xy[i - 1])
    return None


def _shoulder_width_recovers(
    xy: np.ndarray,
    i: int,
    track_end_excl: int,
    cfg: SanityPoseConfig,
) -> bool:
    ref = _reference_shoulder_width_ratio(xy, i)
    if ref is None or ref < 1e-6:
        return False
    target = ref * float(cfg.profile_turn_recover_swr_frac)
    hi = min(track_end_excl, i + 1 + int(cfg.profile_turn_recover_frames))
    for j in range(i + 1, hi):
        swr = _shoulder_width_torso_ratio(xy[j])
        if swr is not None and swr >= target:
            return True
    return False


def _is_recoverable_profile_turn(
    xy: np.ndarray,
    i: int,
    track_end_excl: int,
    cfg: SanityPoseConfig,
    *,
    anchor_step: float,
) -> bool:
    if not cfg.profile_turn_grace_enabled:
        return False
    if anchor_step > float(cfg.profile_turn_max_anchor_step):
        return False
    return _shoulder_width_recovers(xy, i, track_end_excl, cfg)


def _torso_metrics(frame: np.ndarray) -> tuple[np.ndarray, float] | None:
    sl, sr, hl, hr = frame[SHOULDER_L], frame[SHOULDER_R], frame[HIP_L], frame[HIP_R]
    if not all(_finite_point(x) for x in (sl, sr, hl, hr)):
        return None
    shoulder_mid = (sl + sr) * 0.5
    hip_mid = (hl + hr) * 0.5
    torso_len = float(np.linalg.norm(hip_mid - shoulder_mid))
    if torso_len < 1e-4:
        return None
    return hip_mid, torso_len


def _wrist_torso_dist(frame: np.ndarray, wrist_ix: int, torso_len: float) -> float | None:
    tm = _torso_metrics(frame)
    if tm is None:
        return None
    hip_mid, tl = tm
    w = frame[wrist_ix]
    if not _finite_point(w):
        return None
    return float(np.linalg.norm(w - hip_mid) / tl)


def _limb_swap_frame(frame: np.ndarray, *, min_shoulder_width_ratio: float = 0.40) -> bool:
    """Swap evidente: de frente, las dos muñecas en el hombro contrario.

    Perfil o espaldas (hombros juntos en imagen) y un solo brazo cruzando el torso
    no cuentan: es un alcance normal, no un esqueleto intercambiado.
    """
    swr = _shoulder_width_torso_ratio(frame)
    if swr is None or swr < float(min_shoulder_width_ratio):
        return False
    sl, sr = frame[SHOULDER_L], frame[SHOULDER_R]
    wl, wr = frame[WRIST_L], frame[WRIST_R]
    if not all(_finite_point(x) for x in (sl, sr, wl, wr)):
        return False
    left_crossed = float(np.linalg.norm(wl - sr)) < float(np.linalg.norm(wl - sl)) * 0.65
    right_crossed = float(np.linalg.norm(wr - sl)) < float(np.linalg.norm(wr - sr)) * 0.65
    return left_crossed and right_crossed


def _bone_lengths(frame: np.ndarray, torso_len: float) -> list[float]:
    out: list[float] = []
    for a, b in _BONES_ARM_L + _BONES_ARM_R:
        pa, pb = frame[a], frame[b]
        if not _finite_point(pa) or not _finite_point(pb):
            continue
        out.append(float(np.linalg.norm(pb - pa) / torso_len))
    return out


def evaluate_overlap_stitch(
    poses: np.ndarray,
    *,
    split_index: int,
    config: SanityPoseConfig | None = None,
) -> tuple[bool, dict[str, Any]]:
    """
    Compara el último torso válido del tramo previo con el primero del tramo siguiente
    en ventanas de solape (evita teletransportación entre chunks C1).
    """
    cfg = config or SanityPoseConfig()
    meta: dict[str, Any] = {"stitch_split_index": int(split_index)}
    t = int(poses.shape[0])
    split = int(split_index)
    if split <= 0 or split >= t:
        meta["stitch_skip"] = "invalid_split"
        return True, meta

    prev_idx: int | None = None
    prev_hip: np.ndarray | None = None
    prev_tl: float | None = None
    for i in range(split - 1, -1, -1):
        tm = _torso_metrics(poses[i])
        if tm is None:
            continue
        prev_hip, prev_tl = tm
        prev_idx = i
        break

    next_idx: int | None = None
    next_hip: np.ndarray | None = None
    next_tl: float | None = None
    for i in range(split, t):
        tm = _torso_metrics(poses[i])
        if tm is None:
            continue
        next_hip, next_tl = tm
        next_idx = i
        break

    if prev_idx is None or next_idx is None:
        meta["stitch_skip"] = "missing_torso_on_side"
        return True, meta

    jump = float(np.linalg.norm(next_hip - prev_hip))  # type: ignore[operator]
    tl = max(float(prev_tl or 0.0), float(next_tl or 0.0), 1e-6)
    ratio = jump / tl
    meta["stitch_prev_frame"] = prev_idx
    meta["stitch_next_frame"] = next_idx
    meta["stitch_gap_frames"] = next_idx - prev_idx - 1
    meta["stitch_hip_jump_ratio"] = round(ratio, 4)
    meta["stitch_max_ratio"] = cfg.stitch_max_hip_jump_torso_l
    if ratio > cfg.stitch_max_hip_jump_torso_l:
        meta["stitch_fail_reason"] = "overlap_stitch_teleport"
        return False, meta
    meta["stitch_fail_reason"] = None
    return True, meta


def evaluate_sanity_pose(
    poses: np.ndarray,
    *,
    conf: np.ndarray | None = None,
    config: SanityPoseConfig | None = None,
    overlap_split: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    """
    Devuelve (ok, meta_interna). En p1 solo se persiste el booleano ``sanity_pose``.
    """
    cfg = config or SanityPoseConfig()
    meta: dict[str, Any] = {"schema_version": "c3_sanity_pose_v1"}
    if poses.ndim != 3 or poses.shape[1] < 8 or poses.shape[2] < 2:
        meta["fail_reason"] = "bad_shape"
        return False, meta
    t = int(poses.shape[0])
    if t < cfg.min_frames:
        meta["fail_reason"] = "too_few_frames"
        return False, meta

    xy = poses[:, :8, :2].astype(np.float64, copy=False)
    if conf is not None and conf.shape[:2] == (t, 8):
        for i in range(t):
            for k in range(8):
                if not np.isfinite(conf[i, k]) or conf[i, k] < 0.5:
                    xy[i, k] = np.nan

    track_start = _first_track_frame_index(xy)
    track_end = _last_track_frame_index(xy)
    meta["track_start_frame"] = track_start
    meta["track_end_frame"] = track_end
    if track_start is None or track_end is None or track_end < track_start:
        meta["fail_reason"] = "no_skeleton"
        meta["full_skeleton_frames"] = 0
        meta["full_skeleton_frame_ratio"] = 0.0
        return False, meta

    track_end_excl = track_end + 1
    track_len = track_end_excl - track_start
    meta["track_frame_count"] = track_len

    full_skeleton_frames_all = sum(
        1 for i in range(t) if _count_full_skeleton_keypoints(xy[i]) >= 8
    )
    active_start = _first_full_skeleton_frame_index(xy)
    last_full = _last_full_skeleton_frame_index(xy)
    if active_start is not None and last_full is not None and last_full >= active_start:
        active_end = last_full + 1
        active_len = active_end - active_start
        full_skeleton_frames = sum(
            1
            for i in range(active_start, active_end)
            if _count_full_skeleton_keypoints(xy[i]) >= 8
        )
        partial_in_active = sum(
            1
            for i in range(active_start, active_end)
            if 0 < _count_full_skeleton_keypoints(xy[i]) < 8
        )
        full_skeleton_ratio = full_skeleton_frames / max(active_len, 1)
        meta["full_skeleton_active_start"] = active_start
        meta["full_skeleton_active_end_exclusive"] = active_end
        meta["full_skeleton_leading_ignored_frames"] = active_start
        meta["full_skeleton_trailing_ignored_frames"] = max(0, t - active_end)
        meta["active_skeleton_frames"] = active_len
        meta["partial_skeleton_frames_in_active"] = partial_in_active
        meta["full_skeleton_frame_ratio"] = round(full_skeleton_ratio, 4)
        meta["full_skeleton_frames"] = full_skeleton_frames
    else:
        meta["never_reached_full_8kp"] = True
        meta["full_skeleton_frame_ratio"] = round(full_skeleton_frames_all / max(t, 1), 4)
        meta["full_skeleton_frames"] = full_skeleton_frames_all

    meta["full_skeleton_frame_ratio_all"] = round(full_skeleton_frames_all / max(t, 1), 4)
    if cfg.min_full_skeleton_frame_ratio > 0:
        if active_start is None:
            meta["fail_reason"] = "incomplete_skeleton"
            return False, meta
        if meta.get("full_skeleton_frame_ratio", 0.0) < cfg.min_full_skeleton_frame_ratio:
            meta["fail_reason"] = "incomplete_skeleton"
            return False, meta

    valid_torso = 0
    hip_centers: list[np.ndarray | None] = [None] * t
    shoulder_mids: list[np.ndarray | None] = [None] * t
    torso_lens = np.full(t, np.nan)
    identity_breaks = 0
    limb_swaps = 0
    bad_bone_frames = 0

    period = 1.0 / 12.5
    for i in range(t):
        tm = _torso_metrics(xy[i])
        if tm is None:
            continue
        if track_start <= i < track_end_excl:
            valid_torso += 1
        hip_mid, tl = tm
        hip_centers[i] = hip_mid
        torso_lens[i] = tl
        shoulder_mids[i] = _shoulder_mid(xy[i])
        if track_start <= i < track_end_excl and _limb_swap_frame(
            xy[i], min_shoulder_width_ratio=cfg.min_shoulder_width_for_limb_swap
        ):
            limb_swaps += 1
        bones = _bone_lengths(xy[i], tl)
        if (
            track_start <= i < track_end_excl
            and bones
            and (
                max(bones) > cfg.max_bone_length_torso_ratio
                or min(bones) < cfg.min_bone_length_torso_ratio
            )
        ):
            bad_bone_frames += 1

    valid_ratio = valid_torso / max(track_len, 1)
    meta["valid_torso_ratio"] = round(valid_ratio, 4)
    meta["valid_torso_ratio_clip"] = round(
        sum(1 for i in range(t) if _torso_metrics(xy[i]) is not None) / max(t, 1),
        4,
    )
    if cfg.min_valid_torso_ratio > 0 and valid_ratio < cfg.min_valid_torso_ratio:
        meta["fail_reason"] = "low_valid_torso_ratio"
        return False, meta

    teleport_warmup_end = track_start + max(cfg.warmup_min_frames, 1)
    max_anchor_step = 0.0
    max_anchor_step_frame = -1
    teleport_step_limit = float(cfg.max_single_step_teleport_torso_l)
    if teleport_step_limit > 0:
        for i in range(track_start + 1, track_end_excl):
            if i <= teleport_warmup_end:
                continue
            if hip_centers[i] is None or hip_centers[i - 1] is None:
                continue
            tl = float(torso_lens[i]) if np.isfinite(torso_lens[i]) else 0.0
            if tl < 1e-6:
                continue
            step_ratios: list[float] = []
            hip_step = float(
                np.linalg.norm(hip_centers[i] - hip_centers[i - 1])  # type: ignore[arg-type]
            )
            step_ratios.append(hip_step / tl)
            if shoulder_mids[i] is not None and shoulder_mids[i - 1] is not None:
                sh_step = float(
                    np.linalg.norm(shoulder_mids[i] - shoulder_mids[i - 1])  # type: ignore[arg-type]
                )
                step_ratios.append(sh_step / tl)
            step = max(step_ratios)
            if step > max_anchor_step:
                max_anchor_step = step
                max_anchor_step_frame = i
        meta["max_anchor_step_ratio"] = round(max_anchor_step, 4)
        meta["max_anchor_step_frame"] = max_anchor_step_frame
        meta["teleport_warmup_end_frame"] = teleport_warmup_end
        if max_anchor_step > teleport_step_limit:
            meta["fail_reason"] = "track_teleport_step"
            return False, meta

    max_swr_step = 0.0
    max_swr_step_frame = -1
    max_sh_angle_step = 0.0
    max_sh_angle_step_frame = -1
    max_kp_step = 0.0
    max_kp_step_frame = -1
    max_kp_name = ""
    width_min = float(cfg.min_shoulder_width_for_angle_check)
    profile_grace_frames: list[int] = []
    for i in range(track_start + 1, track_end_excl):
        if i <= teleport_warmup_end:
            continue
        anchor_step_i = _anchor_step_torso_ratio_at(i, hip_centers, shoulder_mids, torso_lens)
        swr_prev = _shoulder_width_torso_ratio(xy[i - 1])
        swr_curr = _shoulder_width_torso_ratio(xy[i])
        if swr_prev is not None and swr_curr is not None:
            swr_delta = abs(swr_curr - swr_prev)
            if swr_delta > max_swr_step:
                max_swr_step = swr_delta
                max_swr_step_frame = i
            collapsed_lim = float(cfg.min_collapsed_shoulder_width_torso_ratio)
            expand_min = float(cfg.collapsed_shoulder_expand_min_step)
            if (
                collapsed_lim > 0
                and expand_min > 0
                and min(swr_prev, swr_curr) < collapsed_lim
                and swr_delta > expand_min
            ):
                if _is_recoverable_profile_turn(
                    xy, i, track_end_excl, cfg, anchor_step=anchor_step_i
                ):
                    profile_grace_frames.append(i)
                    continue
                meta["fail_reason"] = "torso_orientation_step"
                meta["orientation_fail_kind"] = "shoulder_width_collapse_expand"
                meta["shoulder_width_ratio_step"] = round(swr_delta, 4)
                meta["shoulder_width_ratio_step_frame"] = i
                return False, meta
            ang_prev = _shoulder_line_angle_deg(xy[i - 1])
            ang_curr = _shoulder_line_angle_deg(xy[i])
            if (
                ang_prev is not None
                and ang_curr is not None
                and swr_prev >= width_min
                and swr_curr >= width_min
            ):
                dang = _angle_delta_deg(ang_prev, ang_curr)
                if dang > max_sh_angle_step:
                    max_sh_angle_step = dang
                    max_sh_angle_step_frame = i
        tl = float(torso_lens[i]) if np.isfinite(torso_lens[i]) else 0.0
        if tl >= 1e-6 and track_start <= i < track_end_excl:
            for k in range(8):
                pa, pb = xy[i - 1, k], xy[i, k]
                if not _finite_point(pa) or not _finite_point(pb):
                    continue
                kp_step = float(np.linalg.norm(pb - pa) / tl)
                if kp_step > max_kp_step:
                    max_kp_step = kp_step
                    max_kp_step_frame = i
                    max_kp_name = str(k)

    meta["max_shoulder_width_ratio_step"] = round(max_swr_step, 4)
    meta["max_shoulder_width_ratio_step_frame"] = max_swr_step_frame
    meta["max_shoulder_angle_step_deg"] = round(max_sh_angle_step, 2)
    meta["max_shoulder_angle_step_frame"] = max_sh_angle_step_frame
    meta["max_keypoint_step_torso_l"] = round(max_kp_step, 4)
    meta["max_keypoint_step_frame"] = max_kp_step_frame
    meta["max_keypoint_index"] = max_kp_name
    if profile_grace_frames:
        meta["profile_turn_grace_frames"] = profile_grace_frames
    if cfg.max_shoulder_width_ratio_step > 0 and max_swr_step > cfg.max_shoulder_width_ratio_step:
        anchor_at = _anchor_step_torso_ratio_at(
            max_swr_step_frame, hip_centers, shoulder_mids, torso_lens
        )
        if not _is_recoverable_profile_turn(
            xy,
            max_swr_step_frame,
            track_end_excl,
            cfg,
            anchor_step=anchor_at,
        ):
            meta["fail_reason"] = "torso_orientation_step"
            meta["orientation_fail_kind"] = "shoulder_width_ratio_step"
            return False, meta
        meta["profile_turn_grace_max_swr_frame"] = max_swr_step_frame
    if cfg.max_shoulder_angle_step_deg > 0 and max_sh_angle_step > cfg.max_shoulder_angle_step_deg:
        anchor_at = _anchor_step_torso_ratio_at(
            max_sh_angle_step_frame, hip_centers, shoulder_mids, torso_lens
        )
        if not _is_recoverable_profile_turn(
            xy,
            max_sh_angle_step_frame,
            track_end_excl,
            cfg,
            anchor_step=anchor_at,
        ):
            meta["fail_reason"] = "torso_orientation_step"
            meta["orientation_fail_kind"] = "shoulder_line_angle_step"
            return False, meta
        meta["profile_turn_grace_max_angle_frame"] = max_sh_angle_step_frame
    if cfg.max_keypoint_step_torso_l > 0 and max_kp_step > cfg.max_keypoint_step_torso_l:
        anchor_at = _anchor_step_torso_ratio_at(
            max_kp_step_frame, hip_centers, shoulder_mids, torso_lens
        )
        if not _is_recoverable_profile_turn(
            xy,
            max_kp_step_frame,
            track_end_excl,
            cfg,
            anchor_step=anchor_at,
        ):
            meta["fail_reason"] = "keypoint_teleport_step"
            return False, meta
        meta["profile_turn_grace_max_kp_frame"] = max_kp_step_frame

    for i in range(track_start + 1, track_end_excl):
        if hip_centers[i] is None or hip_centers[i - 1] is None:
            continue
        if not np.isfinite(torso_lens[i]) or not np.isfinite(torso_lens[i - 1]):
            continue
        jump = float(np.linalg.norm(hip_centers[i] - hip_centers[i - 1]))  # type: ignore[arg-type]
        if jump > cfg.hip_jump_torso_l * float(torso_lens[i]):
            identity_breaks += 1
            continue
        prev_tl = float(torso_lens[i - 1])
        if prev_tl > 1e-6:
            scale_chg = abs(float(torso_lens[i]) - prev_tl) / prev_tl
            if scale_chg > cfg.scale_jump_ratio:
                identity_breaks += 1

    break_frac = identity_breaks / max(track_len - 1, 1)
    meta["identity_break_frac"] = round(break_frac, 4)
    if break_frac > cfg.max_identity_break_frac:
        meta["fail_reason"] = "hip_or_scale_jumps"
        return False, meta

    if limb_swaps > cfg.max_limb_swap_frames:
        meta["fail_reason"] = "limb_identity_swap"
        meta["limb_swap_frames"] = limb_swaps
        return False, meta

    bad_limit = max(cfg.min_bad_bone_frames_floor, int(cfg.max_bad_bone_frame_frac * track_len))
    meta["bad_bone_frames"] = bad_bone_frames
    meta["bad_bone_frame_limit"] = bad_limit
    if bad_bone_frames > bad_limit:
        meta["fail_reason"] = "implausible_bone_lengths"
        return False, meta

    warmup_n = max(cfg.warmup_min_frames, int(cfg.warmup_head_frac * t))
    warmup_n = min(warmup_n, t)
    rest_start = warmup_n
    if rest_start < t:
        wrist_dists_warmup: list[float] = []
        wrist_dists_rest: list[float] = []
        for i in range(t):
            for wrist_ix in (WRIST_L, WRIST_R):
                tm = _torso_metrics(xy[i])
                if tm is None:
                    continue
                _, tl = tm
                d = _wrist_torso_dist(xy[i], wrist_ix, tl)
                if d is None:
                    continue
                if i < warmup_n:
                    wrist_dists_warmup.append(d)
                else:
                    wrist_dists_rest.append(d)
        if wrist_dists_warmup and wrist_dists_rest:
            warm_max = max(wrist_dists_warmup)
            rest_med = float(np.median(wrist_dists_rest))
            meta["warmup_wrist_max"] = round(warm_max, 3)
            meta["rest_wrist_median"] = round(rest_med, 3)
            if warm_max > cfg.max_wrist_torso_dist and rest_med < 1.35:
                meta["fail_reason"] = "unstable_warmup_extremities"
                return False, meta

    if (
        overlap_split is not None
        and cfg.stitch_overlap_enabled
    ):
        stitch_ok, stitch_meta = evaluate_overlap_stitch(
            poses,
            split_index=int(overlap_split),
            config=cfg,
        )
        meta["stitch"] = stitch_meta
        if not stitch_ok:
            meta["fail_reason"] = stitch_meta.get("stitch_fail_reason") or "overlap_stitch_teleport"
            return False, meta

    meta["fail_reason"] = None
    return True, meta


def build_sanity_pose_config(
    *,
    min_full_skeleton_frame_ratio: float = 0.0,
    max_single_step_teleport_torso_l: float = 0.45,
    stitch_max_hip_jump_torso_l: float = 0.75,
) -> SanityPoseConfig:
    return SanityPoseConfig(
        min_full_skeleton_frame_ratio=min_full_skeleton_frame_ratio,
        max_single_step_teleport_torso_l=max_single_step_teleport_torso_l,
        stitch_max_hip_jump_torso_l=stitch_max_hip_jump_torso_l,
    )


def physical_chunk_stems_for_sanity(stem: str) -> list[str]:
    pair = parse_overlap_stem(stem)
    if pair:
        return [pair[0], pair[1]]
    stem_s = (stem or "").strip()
    if stem_s.startswith("chunk_") and "_" not in stem_s[len("chunk_") :]:
        return [stem_s]
    return []


def sanity_pose_failed_chunk_in_stem(
    p1_scores: dict[str, Any] | None,
    p1_stem: str,
) -> str | None:
    """Primer chunk físico del stem con ``sanity_pose: false`` (propagación a solapes)."""
    if not isinstance(p1_scores, dict):
        return None
    for cid in physical_chunk_stems_for_sanity(p1_stem):
        entry = p1_scores.get(cid)
        if isinstance(entry, dict) and entry.get("sanity_pose") is False:
            return cid
    return None


def p1_stem_sanity_pose_ok(
    p1_scores: dict[str, Any] | None,
    p1_stem: str,
    entry: dict[str, Any] | None,
    *,
    default_if_missing: bool = False,
    propagate_chunk_failures: bool = True,
) -> bool:
    if propagate_chunk_failures and sanity_pose_failed_chunk_in_stem(p1_scores, p1_stem):
        return False
    return chunk_entry_sanity_pose_ok(entry, default_if_missing=default_if_missing)


def apply_sanity_enrichment_to_p1_scores(
    p1_scores: dict[str, Any],
    *,
    p1_stem: str,
    enriched_entry: dict[str, Any],
    propagate_chunk_fail_to_overlap: bool = True,
) -> dict[str, Any]:
    """Escribe stem y propaga ``false`` a solapes si un chunk físico falla."""
    out = dict(p1_scores)
    out[p1_stem] = enriched_entry
    if (
        propagate_chunk_fail_to_overlap
        and not parse_overlap_stem(p1_stem)
        and enriched_entry.get("sanity_pose") is False
    ):
        out = propagate_sanity_pose_chunk_failure_to_overlaps(out, p1_stem)
    return out


def propagate_sanity_pose_chunk_failure_to_overlaps(
    p1_scores: dict[str, Any],
    failed_chunk_stem: str,
) -> dict[str, Any]:
    """Si un chunk físico falla sanity, marca ``false`` en solapes que lo incluyen."""
    if not isinstance(p1_scores, dict) or not failed_chunk_stem.strip():
        return p1_scores
    failed = failed_chunk_stem.strip()
    out = dict(p1_scores)
    for key in list(out.keys()):
        pair = parse_overlap_stem(str(key))
        if not pair or failed not in pair:
            continue
        entry = out.get(key)
        if not isinstance(entry, dict):
            continue
        if entry.get("sanity_pose") is not False:
            out[key] = attach_sanity_pose_to_chunk_entry(entry, ok=False)
    return out


def attach_sanity_pose_to_chunk_entry(chunk_entry: dict[str, Any], *, ok: bool) -> dict[str, Any]:
    out = dict(chunk_entry)
    out["sanity_pose"] = bool(ok)
    return out


def chunk_entry_sanity_pose_ok(entry: dict[str, Any] | None, *, default_if_missing: bool = False) -> bool:
    if not isinstance(entry, dict):
        return default_if_missing
    val = entry.get("sanity_pose")
    if val is None:
        return default_if_missing
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return bool(val)


def chunk_entry_needs_sanity_pose(entry: dict[str, Any] | None) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("motion_inference_skipped") is True:
        return False
    if "sanity_pose" in entry:
        return False
    return True