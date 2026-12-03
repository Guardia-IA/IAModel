# Pose sanity filter (`sanity_pose`)

Portable specification for Kanvis C3 **Filter 1** in the pilot theft pipeline. Use this document so an agent (or another repo) can reimplement or wire the same behaviour without reading the full orchestrator.

## Purpose

The sanity filter answers one question: **is this pose sequence geometrically stable enough to run motion models and HAR on?**

It is **not** an occlusion detector. Missing wrists or sparse 8/8 frames are handled separately by **`wrists_visible` (Filter 0)**. Sanity focuses on **instability**: track switches, teleports, identity swaps, implausible arm lengths, and bad overlap stitches between chunks.

Output per `p1.json` stem:

| Field | Type | Meaning |
|-------|------|---------|
| `sanity_pose` | `bool` | `true` = OK to continue pipeline; `false` = block downstream motion/HAR for that stem (subject to propagation rules). |

Diagnostic detail exists only in logs (`sanity_pose_evaluated` → `fail_reason`, ratios). It is **not** persisted on `p1.json` by design.

---

## Position in the pilot filter chain

```
Filter 0: wrists_visible   → no wrists → skip C2 / HAR
Filter 1: sanity_pose      → unstable poses → skip C2 motion (pre-infer gate) + block theft chain
Filter 2: har_legacy       → benign gestures only → may skip C2
… motion (C2) → HAR v2/v3 → theft decision
```

Rules of thumb:

- If `wrists_visible === false`, sanity is **not** evaluated (enrichment returns the entry unchanged).
- If any **physical** chunk in an overlap stem already has `sanity_pose === false`, the overlap stem is marked `false` without re-reading poses (chunk failure propagation).
- Theft prefilter (`pilot_theft_filter_chain`) requires `sanity_pose === true` when `require_sanity_pose` is enabled (default in pilot).

---

## Input: pose array format

Evaluator entry point: `evaluate_sanity_pose(poses, conf=None, config=..., overlap_split=None)`.

**Shape:** `poses` is `numpy.ndarray` with `ndim == 3`, `shape[1] >= 8`, `shape[2] >= 2` (typically `(T, 8, 2)` XY; extra channels are ignored).

**Keypoint order (first 8 joints):**

| Index | Joint |
|------:|-------|
| 0 | left shoulder |
| 1 | right shoulder |
| 2 | left elbow |
| 3 | right elbow |
| 4 | left wrist |
| 5 | right wrist |
| 6 | left hip |
| 7 | right hip |

**Optional confidence:** If `conf` is `(T, 8)` aligned with `poses`, keypoints with `conf < 0.5` or non-finite values are masked to NaN before evaluation.

**Minimum length:** default `min_frames = 8`; shorter clips → `fail_reason: "too_few_frames"`.

---

## Active window (what gets measured)

The clip is **not** scored on leading/trailing frames with no person track.

1. **Track window** — from first to last frame where **torso metrics** exist (all four: both shoulders + both hips, finite, non-degenerate torso length).
2. **Full-skeleton stats** (optional gate) — between first and last frame with **8/8** finite keypoints; prefix/suffix without a full skeleton are ignored for the ratio, not automatic failures when ratio threshold is `0`.
3. **Teleport / hip-jump checks** run only on the **track window**, with a short **warmup** after `track_start` (`warmup_min_frames`, default 4) where frame-to-frame teleport is ignored.

This design avoids failing profile views or clips that start mid-occlusion while still catching a single-frame skeleton jump in the middle of the track (e.g. `track_teleport_step`).

---

## Failure reasons (`fail_reason`)

Returned in evaluation metadata (`meta["fail_reason"]`). `None` means pass.

| `fail_reason` | Meaning |
|---------------|---------|
| `bad_shape` | Invalid `poses` dimensions. |
| `too_few_frames` | `T < min_frames`. |
| `no_skeleton` | No valid torso track in the clip. |
| `incomplete_skeleton` | Only when `min_full_skeleton_frame_ratio > 0` and 8/8 ratio in active window is below threshold. **Pilot default ratio is `0` (disabled).** |
| `low_valid_torso_ratio` | Only when `min_valid_torso_ratio > 0` (default `0` = disabled). |
| `track_teleport_step` | Max frame-to-frame step of hip or shoulder mid exceeds `max_single_step_teleport_torso_l × torso_length` (after warmup). Typical glitch: one frame of a different track. |
| `torso_orientation_step` | Impossible torso rotation: shoulder width / torso ratio jumps (`shoulder_width_ratio_step`), collapsed shoulders then sudden spread (`shoulder_width_collapse_expand`), or shoulder-line angle step when shoulders are visible. |
| `keypoint_teleport_step` | Any of the 8 keypoints moves more than `max_keypoint_step_torso_l × torso_length` in one frame (after warmup). Catches elbow/wrist pops when hip mid stays stable. |
| `hip_or_scale_jumps` | Too many consecutive frames with large hip jump or torso scale change (`max_identity_break_frac`). |
| `limb_identity_swap` | Left/right limb attached to wrong side (wrist closer to opposite shoulder). |
| `implausible_bone_lengths` | Too many frames with arm bone lengths outside plausible range vs torso. |
| `unstable_warmup_extremities` | Wrists wild only in warmup but stable later (legacy edge case). |
| `overlap_stitch_teleport` | Overlap window: hip jump at chunk boundary exceeds stitch threshold (see below). |

---

## Overlap stems (`chunk_NNN_MMM`)

Overlap poses are built as: **second half of chunk N** concatenated with **first half of chunk M** (50% overlap by default, configurable via `overlap_ratio`).

For sanity:

- `load_poses_for_p1_stem(...)` returns `(poses, scope, overlap_split)`.
- Pass `overlap_split` into `evaluate_sanity_pose` so `evaluate_overlap_stitch` compares the last valid torso on the left segment with the first valid torso on the right segment at the stitch index.
- Fail if hip jump at stitch `> stitch_max_hip_jump_torso_l` (default `0.75` in torso lengths).

---

## Chunk failure propagation

When a **physical** chunk `chunk_003` is evaluated `sanity_pose: false`:

1. `apply_sanity_enrichment_to_p1_scores` updates `chunk_003`.
2. If `propagate_chunk_fail_to_overlap` is true, every overlap key that includes `chunk_003` (e.g. `chunk_002_003`, `chunk_003_004`) gets `sanity_pose: false` even if its own geometry might look fine.

Overlap evaluation also **short-circuits** if `sanity_pose_failed_chunk_in_stem(p1_scores, p1_stem)` finds a failed physical chunk in that stem’s pair.

---

## Configuration (`SanityPoseConfig`)

Python dataclass in `sanity_pose.py`. Production wiring via `build_sanity_pose_config(...)` and env vars (Kanvis `KANVIS_*`).

| Parameter | Default (pilot) | Role |
|-----------|-----------------|------|
| `min_full_skeleton_frame_ratio` | `0.0` | Require 8/8 on most active frames; **`0` = off** (occlusion → use wrists filter). |
| `min_valid_torso_ratio` | `0.0` | Global torso density; **`0` = off**. |
| `max_single_step_teleport_torso_l` | `0.45` | Single-frame teleport detector. |
| `max_shoulder_width_ratio_step` | `0.25` | `abs(Δ shoulder_width/torso)` per frame (front↔profile glitch). |
| `max_shoulder_angle_step_deg` | `40.0` | Shoulder-line angle step when width ≥ `min_shoulder_width_for_angle_check`. |
| `min_collapsed_shoulder_width_torso_ratio` | `0.06` | With `collapsed_shoulder_expand_min_step`, fail collapse→spread. |
| `collapsed_shoulder_expand_min_step` | `0.08` | Min width-ratio jump from collapsed pose. |
| `max_keypoint_step_torso_l` | `0.38` | Max per-keypoint step / torso length. |
| `hip_jump_torso_l` | `0.75` | Per-step hip jump for identity-break counter. |
| `scale_jump_ratio` | `0.40` | Torso scale change threshold. |
| `max_identity_break_frac` | `0.08` | Fraction of track frames allowed to break identity. |
| `max_limb_swap_frames` | `3` | Frames with an obvious frontal double-wrist swap before fail. Profile/back (shoulder width / torso &lt; `min_shoulder_width_for_limb_swap`, default 0.40) and a single arm crossing the body do not count. |
| `min_bone_length_torso_ratio` / `max_bone_length_torso_ratio` | `0.008` / `3.5` | Arm segment length vs torso. |
| `max_bad_bone_frame_frac` | `0.10` | Bad bone frames allowed. |
| `stitch_overlap_enabled` | `true` | Overlap stitch check. |
| `stitch_max_hip_jump_torso_l` | `0.75` | Stitch threshold. |

### Environment variables (Kanvis orchestrator)

| Env | Maps to |
|-----|---------|
| `KANVIS_SANITY_POSE_ENABLED` | Run filter / write `sanity_pose`. |
| `KANVIS_SANITY_MIN_FULL_SKELETON_FRAME_RATIO` | `min_full_skeleton_frame_ratio` |
| `KANVIS_SANITY_MAX_SINGLE_STEP_TELEPORT_TORSO_L` | `max_single_step_teleport_torso_l` |
| `KANVIS_SANITY_STITCH_MAX_HIP_JUMP_TORSO_L` | `stitch_max_hip_jump_torso_l` |
| `KANVIS_SANITY_PROPAGATE_CHUNK_FAIL_TO_OVERLAP` | Propagation to overlap keys |

---

## Public API (copy these symbols)

From `app/application/sanity_pose.py`:

| Function | Use |
|----------|-----|
| `SanityPoseConfig` | Tunables. |
| `build_sanity_pose_config(...)` | Build config from env-style scalars. |
| `evaluate_sanity_pose(poses, ...)` | Core `(ok, meta)` evaluation. |
| `evaluate_overlap_stitch(poses, split_index=...)` | Stitch-only check. |
| `attach_sanity_pose_to_chunk_entry(entry, ok=...)` | Set boolean on p1 entry. |
| `chunk_entry_sanity_pose_ok(entry)` | Read boolean for gating. |
| `chunk_entry_needs_sanity_pose(entry)` | Missing `sanity_pose` and not motion-skipped. |
| `sanity_pose_failed_chunk_in_stem(p1_scores, p1_stem)` | Propagation helper. |
| `p1_stem_sanity_pose_ok(p1_scores, p1_stem, entry)` | Stem + propagated chunk failures. |
| `apply_sanity_enrichment_to_p1_scores(...)` | Merge + propagate to overlaps. |
| `propagate_sanity_pose_chunk_failure_to_overlaps(...)` | Overlap-only propagation. |
| `physical_chunk_stems_for_sanity(stem)` | `chunk_001` or `[chunk_001, chunk_002]` for overlaps. |

Depends on **`parse_overlap_stem(stem)`** from `app/application/pilot_p1_stems.py` (`chunk_001_002` → `("chunk_001", "chunk_002")`).

---

## Orchestrator integration (Kanvis C3)

### When sanity runs

1. **Before C2 motion infer** (legacy gate path): enrich stem from MinIO → if `sanity_pose === false`, skip motion (`motion_inference_skipped`, do not call C2).
2. **After C2 motion** (pocket enrichment loop): `find_p1_stems_needing_sanity_pose` fills missing booleans on all chunk/overlap stems.

### Enrichment function

`enrich_p1_stem_sanity_pose(store, source_ref, p1_stem, chunk_entry, ...)` in `p1_har_enrichment.py`:

- Loads poses via `load_poses_for_p1_stem` (same loader as HAR).
- Runs `evaluate_sanity_pose` in a thread.
- Returns entry with `sanity_pose` set.

### Theft gating

`evaluate_pilot_theft_motion_prefilter` / `stem_filter_stop_bucket` → stage `stop_sanity_pose` when boolean is false or propagated from a physical chunk.

---

## Standalone usage example

```python
import numpy as np
from app.application.sanity_pose import SanityPoseConfig, evaluate_sanity_pose

poses = np.load("poses_full.npy")  # (T, 8, 2+)
cfg = SanityPoseConfig(min_full_skeleton_frame_ratio=0.0)

ok, meta = evaluate_sanity_pose(poses, config=cfg)
print(ok, meta.get("fail_reason"), meta.get("max_anchor_step_ratio"))

# Overlap window with stitch at index `split`:
ok, meta = evaluate_sanity_pose(poses, config=cfg, overlap_split=48)
```

Operational CLI in this repo: `scripts/pilot_sanity_pose_failures.py` (scan recent sessions, list stems and `fail_reason` from logs / re-eval).

---

## Files to copy into another project

### Minimum (self-contained evaluator)

| File | Notes |
|------|--------|
| `app/application/sanity_pose.py` | **Required.** All rules + p1 helpers. |
| `app/application/pilot_p1_stems.py` | **Required** (or copy only `parse_overlap_stem` + regexes). |

**Dependencies:** `numpy` only for the core evaluator.

### Recommended (match Kanvis enrichment behaviour)

| File | Notes |
|------|--------|
| `tests/unit/test_sanity_pose.py` | Regression tests (stable clip, teleport, stitch, propagation). |
| `app/application/p1_har_enrichment.py` | Only if you need `load_poses_for_p1_stem` + `enrich_p1_stem_sanity_pose` (pulls object store, HAR slide builder, etc.). |
| `app/application/har_actions.py` | `build_slide_window_poses`, `overlap_slide_split_index` — required by `load_poses_for_p1_stem` for overlaps. |

### Optional (full pilot parity, not needed for “just sanity”)

- `app/application/wrists_visible_prefilter.py` — Filter 0.
- `app/application/pilot_theft_filter_chain.py` — theft chain gating.
- `app/application/pilot_motion_har_stage2.py` — `find_p1_stems_needing_sanity_pose`.
- `app/application/orchestrator_service.py` — pre-infer skip motion on `sanity_pose: false` (HAR legacy gate).
- `scripts/pilot_sanity_pose_failures.py` — ops report.

### Do **not** need to copy

- HAR v3, SAM3, C2 client, or motion models for **running the sanity math alone**.

---

## Design notes for agents

1. **Default pilot policy:** `min_full_skeleton_frame_ratio = 0` — sanity rejects **motion glitches**, not “person turned sideways / wrists missing”.
2. **Persist only the boolean** on p1; use logs or offline re-run with `evaluate_sanity_pose` for forensics (`fail_reason`, `max_anchor_step_frame`, stitch meta).
3. **Overlap without physical chunk:** C2 may return overlap scores (`overlap_backfilled`) before the next chunk is inferred; propagation still ties overlap sanity to physical chunk stems when those exist.
4. **Re-eval:** Changing env thresholds does not rewrite old p1 until stems are re-enriched (new session or dense re-infer).

---

## Schema reference

Internal meta `schema_version`: `c3_sanity_pose_v1` (log / debug only).

P1 entry: only `sanity_pose: boolean` is added; no nested `sanity_pose_meta` in MinIO p1 in current production.