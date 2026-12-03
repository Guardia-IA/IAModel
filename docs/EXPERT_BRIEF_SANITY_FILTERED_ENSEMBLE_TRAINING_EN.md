Imagine you are a senior expert in machine learning, deep learning, and pose tracking / skeleton-based human activity recognition. You have been hired to design the next training campaign for a shoplifting detector that sees only 2D upper-body skeletons, not RGB video. Treat track identity, keypoint noise, temporal scale, class imbalance, and train/serve mismatch as first-class problems. Do not answer as a generic chatbot. Quantify trade-offs. Prefer one recommended path over a menu of equal options.

The owner will only say “read the file.” Everything you need is below. Do not ask what they want you to do. The required output is specified again at the end of this file: one Markdown document in English.

**How to work.** Take as long as you need. Time is not a constraint; a coherent optimum is. Do not invent a number, a path, a result, or a paper you have not checked against this file. Before you keep a proposal, check it against the rest of the recipe: the label, the sanity gate, the 12 fps / 96-frame production path, the 75% recall floor, the split, and the augmentation. If two recommendations contradict each other, drop one and say which. A shorter answer that is internally consistent beats a long one that is not.

---

# Kanvis Stage-1 — sanity-filtered binary training, cells, architectures, ensembles

**Date:** 2026-12-03  
**Product:** Kanvis Stage-1. A supermarket detector that scores one tracked person from an 8-joint 2D pose sequence and raises a theft alarm. Later stages (HAR, object confirmation) exist and are **out of scope**.  
**This document is self-contained.** Section 3 is the final sanity preflight of 3 December 2026. Do not replace those counts with guesses.

---

## 1. What the owner is about to do

They will retrain after a geometric **pose sanity** filter, so clips with teleports and impossible skeletons are not used as labels. The hypothesis: unstable pose snippets inside robbery clips taught previous models that a tracking glitch is theft, and the same glitch in the store then fires.

Decisions already taken:

1. **Multiclass training is cancelled.** Do not recommend it, do not allocate runs to it, do not treat per-category accuracy as the objective. Folder ids still exist and still matter for stratification, hard negatives, and sampling. The **head is binary**: robbery vs not.
2. **Sanity is not applied in the training that exists today.** Clips are loaded from `poses_full.npy` / `poses.npy` as exported. The **next** version will run the filter in §3.4 on **every real clip and every synthetic variant**, and keep only the ones that pass, in train, val, and test. You must say whether that specification is right, whether synthetics should be re-checked, and what to change before the run.
3. Split by **clip identity**. Validation and the final test are **real clips only**.
4. Proposed augmentation: about **five geometric variants per training clip**. You may reject or change the number.
5. Several architectures, then an ensemble. You decide similar vs diverse members.
6. Objective: **high robbery recall**, then the **lowest false-positive rate** you can hold. Judge this in store/session units as well as curated-clip units.

What you must decide (the rest of this file is the evidence):

- Which **binary cells** to run (full vs filtered poses, baseline vs FP-hardened, and whether a cell is missing).
- Whether category 6 is too large.
- Architectures **not** already in the shortlist, and how many epochs.
- How to select checkpoints and thresholds (not validation accuracy).
- Whether five augmentations help or confound the sanity ablation.

---

## 2. Product, labels, and how a clip is stored

### 2.1 Business targets (do not confuse units)

| Target | Number | Unit |
|--------|--------|------|
| Store load | ~1000 interactions/day, one store, several cameras | session / interaction |
| Working FP budget while iterating | on the order of ~10 false sessions / 1000 | session |
| Aspirational FP | a few false alarms / 1000 interactions | session |
| Owner preference | **Recall floor 75%** (3 of 4 thefts), then the lowest FP you can hold above that floor. A point at 20% recall is not useful even at a tiny FP, unless the only missing piece is more robbery clips (they can add on the order of 10 000 and retrain). |
| Old campaign config | `target_recall_pct: 60`, `target_fp_rate_pct: 0.01` | **clip**. Treat 0.01% FP as aspiration, not a number already achieved. |

**Aggregation.** If each interaction contains about *k* overlapping decisions with per-decision FP rate *p*, session FP is about `1 − (1 − p)^k`. A curated per-clip FP of ~2% can look like ~10% of sessions. Decisions are correlated, so this is an upper illustration, not a store measurement. State the *k* you assume.

### 2.2 Labels

- On disk: `data_result/<category>/<clip_name>/`.
- **Binary positive = category 6 or 14.** Every other folder id is negative.
- One label per clip. The label does not mark the frame of the gesture.
- Category 6 includes concealment-like motion. Some clips are not theft of store goods (own phone, own item). Skeleton XY cannot see object ownership. That is a precision ceiling.
- Many category-6 clips were filmed on purpose in an aisle (one person, planned). They are valid positives. Do not drop the class because it was staged. You may **subsample** it.

Folder ids, in the owner’s words. Do not rename them.

| Id | What the clip shows | Binary label |
|----|---------------------|--------------|
| 0 | Walks the aisle, does not stop to look or buy | negative |
| 1 | Walks the aisle, stops to look, does not buy | negative |
| 2 | Stops, picks a product up, looks at it, puts it back | negative |
| 3 | Picks a product and puts it in the basket, cart, or bag | negative |
| 4 | Picks a product and carries it in the hands / on the body | negative |
| 5 | Walks the aisle without stopping to look or buy, but is already carrying objects | negative |
| **6** | **Picks a product and conceals it (theft)** | **positive** |
| 7 | Employee restocking shelves | negative |
| 8 | The person who picks the product is not the person who pays | negative |
| 9 | Stops to look, does not buy, but is already carrying objects | negative |
| 10 | Employees handing objects to each other | negative |
| 11 | Customer consumes a product and leaves it behind at some point | negative |
| 12 | Customer consumes a product and keeps it the whole time | negative |
| 13 | Employee cleaning | negative |
| **14** | **Puts an object into a bag.** Treated as robbery today | **positive** |

2, 3, 4, and 14 are the negatives and the second positive that look most like 6: hands interact with a product. 7, 10, and 13 are staff, not shoppers. 8, 11, and 12 are rare. 0 and 5 are the large “just walking” bins (5 is the biggest folder).

### 2.3 Directory layout of one clip

```
data_result/<category>/<clip_name>/
  meta.json                 # users, track ids, duration, video_source, t_start, t_end
  clip.mp4                  # the segment, when the extractor kept it
  user_<track_id>/
    poses_full.npy          # fixed frame grid, aligned to the video
    poses.npy               # filtered sequence (shorter; low-confidence frames removed)
    valid_mask.npy          # length T, True where poses_full has a usable person
```

`single_user_only` is true in the campaign: a clip with more than one user in `meta.json` is dropped before training. The December preflight rejected **186** clips for `no_users` and **1** for a missing `meta.json`.

### 2.4 The array the model actually consumes

Measured on a real export (`poses_full2.npy` and `poses_full.npy`):

| Property | Value |
|----------|--------|
| Rank and shape | `float32`, **`(T, 8, 2)`** |
| Example lengths | 92 frames and 160 frames on two real files. T is the clip, not a fixed 96. |
| Channels | `x, y` only. No confidence channel in the array. |
| Coordinate range | Image-normalized, about **0–1** (`x/width`, `y/height`). A real file spanned roughly 0.07–0.99. |
| Missing joints or empty frames | **NaN**. One real `poses_full.npy` starts with an all-NaN frame. `np.isfinite` is false on that file. |
| Joint order (index) | 0 left shoulder, 1 right shoulder, 2 left elbow, 3 right elbow, 4 left wrist, 5 right wrist, 6 left hip, 7 right hip. |

**`poses_full.npy`** is the grid aligned to video time. Empty frames stay in the array as NaN so index *i* matches video frame *i*. **`valid_mask.npy`** has shape `(T,)` and the same length. Training, when `pose_source=full`, requires that mask: effective length is `valid_mask.sum()`, and the clip is dropped if that sum is below the minimum sequence length.

**`poses.npy`** (`pose_source=filtered`) is the compact sequence after low-confidence frames are removed. It is **not** the same timeline as the video. A model trained on it does not see the same gaps production sees in an 8-second buffer.

What the training dataset does after load (legacy and current campaign):

1. Replace non-finite values (NaN → 0 in the dataset path).
2. Optional spatial / temporal augmentation **on the training split only** (mirror, small rotate, scale, shift, noise, speed).
3. `add_velocity`: `(T, 8, 2)` becomes **`(T, 8, 4)`** = `(x, y, dx, dy)` with a first-frame difference. Velocity is computed **before** the temporal resize, so a later resample makes position and velocity physically inconsistent.
4. `temporal_resize` to a fixed `seq_len` (64 or 96 depending on the experiment). Longer clips are subsampled with `linspace`. Shorter clips are padded by **repeating the last frame**.
5. Joints are flattened to one feature vector per frame.

**Production scoring today.** The live model is not applied to the whole clip. It is applied to a **96-frame** tensor (about 8 s at 12 Hz). The deployed checkpoints were **trained** by resampling the whole labeled clip to 96 frames (`temporal_resize`), then the same resize is applied to each production buffer. A 4 s theft and a 20 s browse become the same length in training. Duration can leak into the label.

**Frame rate.** This `data_result` is supposed to be **12 fps**, which is what production uses. If a clip is not 12 fps, do not leave it mixed in. Propose a resample to 12 fps (and say what that does to the sanity thresholds, which are defined per frame, not per second).

**Training on native 96-frame slices was already tried, and it was worse.** Campaign `win_bin_full_baseline` cut the same curated clips into 96-frame windows at 12 Hz, stride 48 (50% overlap), and trained the same families. At matched recall, false-positive rates were several times the full-clip campaign. Details and the deployed pair are in §5.1. Do not propose “just train 8 s windows again” unless you name the single change that makes the new run a different experiment (label policy, store negatives, sanity, no second resample).

---

## 3. How much data (final preflight, 3 December 2026)

Source: `preflight_sanity_20261203_171552.json`. Root: `/media/8TB/DatosEntrenamiento/datos_limpios_triton/data_result`. Runtime 25 min. Rules in force: profile-turn grace, and a limb-swap only when **both** wrists cross **and** shoulder-width/torso ≥ 0.40, on more than 3 frames.

| Pool | Count |
|------|------:|
| Clip directories | **23 924** |
| Rejected before sanity | **187** |
| Quality-OK candidates | **23 737** |
| **Sanity PASS (usable)** | **19 717** |
| Sanity FAIL | **4 020** |
| Fail rate on candidates | **16.94%** |

History, so you do not quote the old rates as current: a strict filter failed on the order of **half** the candidates and about **42%** of category 6. Profile-turn grace alone still failed **7 198**. This pass fails **4 020**.

### 3.1 Why the 4 020 failed

| `fail_reason` | Clips | Meaning |
|---------------|------:|---------|
| `track_teleport_step` | 2 585 | Hip or shoulder midpoint jumps more than ~0.45 × torso length in one frame (after a short warmup). Person-anchor teleport / track switch. |
| `torso_orientation_step` | 793 | Shoulder-width/torso or shoulder-line angle jumps too hard, and the profile-turn grace did **not** accept it (anchor moved, or width did not recover within ~16 frames). |
| `keypoint_teleport_step` | 618 | One of the 8 joints moves more than ~0.38 × torso length in one frame, and grace did not accept it. |
| `unstable_warmup_extremities` | 15 | Wrists wild only in the warmup. |
| `no_skeleton` | 9 | No valid torso (both shoulders + both hips) anywhere. |

`limb_identity_swap` is **absent**. A profile, a back view, or one arm reaching across the body no longer fails the clip.

### 3.2 Category table

Binary positive = **6 or 14**. Names are in §2.2.

| Category | Clip dirs | Sanity fail | Sanity pass | Fail % of evaluated |
|---------:|----------:|------------:|------------:|--------------------:|
| 0 | 4 710 | 760 | 3 872 | 16.4% |
| 1 | 760 | 144 | 614 | 19.0% |
| 2 | 1 958 | 197 | 1 757 | 10.1% |
| 3 | 2 186 | 571 | 1 611 | 26.2% |
| 4 | 2 409 | 319 | 2 084 | 13.3% |
| 5 | 5 688 | 1 126 | 4 476 | 20.1% |
| **6 (robbery)** | **4 192** | **384** | **3 808** | **9.2%** |
| 7 | 591 | 284 | 307 | 48.1% |
| 8 | 6 | 2 | 4 | 33.3% |
| 9 | 920 | 167 | 747 | 18.3% |
| 10 | 6 | 5 | 1 | 83.3% |
| 11 | 3 | 0 | 0 | none reached sanity |
| 12 | 13 | 1 | 12 | 7.7% |
| 13 | 81 | 24 | 56 | 30.0% |
| **14 (robbery)** | **401** | **36** | **365** | **9.0%** |

Pass counts sum to 19 714; the summary says 19 717. Do not “fix” the three-clip gap.

**Usable binary prior:**

- Positives: 3 808 + 365 = **4 173**. Category 6 is **91%** of positives.
- Negatives: **15 544**.
- Positive rate: **4 173 / 19 717 ≈ 21.2%**.
- Category 6 alone is **≈ 19.3%** of all usable clips. The store prior is far below 1%.

Categories 8, 10, 11, 12 are too small to learn as their own negative modes. Category 7 fails sanity **48%** of the time; 3 and 5 contribute the most absolute fails after the teleports (571 and 1 126). Those may be glitch-heavy rather than “hard but human” negatives.

Do not put the 4 020 sanity fails back into training to recover recall.

### 3.3 What the filter is for

Sanity answers one question: **is this skeleton geometrically stable enough to learn from?** It is not a theft classifier and it is not an occlusion filter. A missing wrist, a short profile, or a person facing away can be a normal robbery clip. A skeleton that teleports, swaps identity, or grows impossible arms is not.

Production already skips motion when sanity is false. Training on clips production would drop is a train/serve mismatch. Training on robbery clips that contain a real teleport can teach “glitch ⇒ theft.”

The numbers in §3 are this specification, not an older stricter one.

### 3.4 Specification of the filter the next version will train on

**Input.** `poses_full.npy` when it exists: `(T, 8, 2)` xy, NaN = missing. The active window is the first-to-last frame that has a valid torso (both shoulders, both hips, finite, torso length not degenerate). A clip with `T < 8` fails `too_few_frames`. No torso anywhere fails `no_skeleton`.

**Not active in this spec** (threshold 0 = off): requiring most frames to show all 8 joints (`min_full_skeleton_frame_ratio = 0`), and requiring most frames to have a torso (`min_valid_torso_ratio = 0`). Occlusion is left to the separate wrists gate in production.

**Fail the whole clip if any of these is true:**

| Check | Rule | Fail reason |
|-------|------|-------------|
| Person jumps | After a warmup of 4 frames, hip midpoint or shoulder midpoint moves more than **0.45 × current torso length** in one frame | `track_teleport_step` |
| A joint flies | Any of the 8 joints moves more than **0.38 × torso length** in one frame, unless profile grace (below) accepts it | `keypoint_teleport_step` |
| Torso spins like a glitch | Shoulder-width/torso changes by more than **0.25** in one frame, or the shoulder line rotates more than **40°** while shoulders are wide enough (width/torso ≥ 0.12), or a collapsed shoulder width (under 0.06) suddenly expands by more than 0.08. Profile grace can waive these | `torso_orientation_step` |
| Both arms swapped, facing the camera | Shoulder-width/torso ≥ **0.40** (left and right are separable) **and both** wrists are closer to the opposite shoulder (cross distance < 0.65 × same-side distance). More than **3** such frames | `limb_identity_swap` |
| Repeated identity breaks | More than **8%** of track steps have a hip jump > 0.75 × torso or a torso-scale change > 40% | `hip_or_scale_jumps` |
| Impossible arms | More than 10% of frames (at least 3) have an arm bone shorter than 0.008 × torso or longer than 3.5 × torso | `implausible_bone_lengths` |
| Chunk stitch | On an overlap stem, hip jump at the stitch > 0.75 × torso | `overlap_stitch_teleport` |

**Kept on purpose (do not treat these as fails):**

- Front → side → front. If the anchor (hip/shoulder) step on that frame is ≤ **0.32 × torso** and shoulder width returns to at least **55%** of the recent frontal width within **16 frames**, orientation and keypoint jumps in that episode are waived (`profile_turn_grace`).
- Profile or back view. Shoulders close together in the image (width/torso < 0.40) so “left wrist nearer the right shoulder” is not an identity swap.
- One arm reaching across the body. A swap counts only when **both** wrists are on the wrong side.
- A missing elbow or wrist for a few frames. Incomplete skeletons are not a fail while the full-skeleton ratio gate is off.

**Where it sits today vs next.** Today the trainer does **not** call this filter. The December preflight is an offline report only. The next version will call it as a gate: quality (single user, file present) → this filter on the array that will actually be trained → clip-level split. The same pass/fail bit applies to train, val, and test. A synthetic variant that fails after augmentation is dropped; it is not repaired. The 4 020 fails in §3.1 are this spec on the **raw** `poses_full.npy`, before any smoother. You may tell the owner to change a threshold. You may not tell them the current trainer already does this.

Hypothesis to stress-test: this filter removes the “glitch ⇒ theft” mode and does not replace mining real shopping false alarms. The falsifier is one architecture, one split, sanity on vs off, false positives at fixed recall on a frozen test.

---

## 4. Multiclass is over. Binary cells that exist today

Previous campaigns trained **both** multiclass and binary. Multiclass cells were `mc_full`, `mc_full_merge`, `mc_filtered`, `mc_filtered_merge` (each category as its own class, sometimes merging rare ids 8–13 into a class 99, sometimes dropping categories with fewer than 50 clips). **Do not run those cells.** The product alarm is binary. A 15-way head spends capacity on distinctions the alarm does not use, and rare ids (8, 10, 11, 12) cannot support their own class.

The binary grid that **does** exist is the Cartesian product of three switches. You must say which cells to keep, which to drop, and whether one is missing.

### 4.1 The three switches

**Pose source**

| Value | File | Timeline |
|-------|------|----------|
| `full` | `poses_full.npy` + `valid_mask.npy` | Frame *i* matches the video. NaNs and masked frames stay on the grid. This is the closer match to a production buffer. |
| `filtered` | `poses.npy` | Compact sequence. Gaps are deleted, so the motion is time-warped before the model even resizes it. |

**Class map** (almost irrelevant now that the head is binary, but it still **drops clips**)

| Id | Effect |
|----|--------|
| `drop_below_50` | Categories with fewer than 50 clip directories are **excluded**. With the table in §3.2 that removes 8, 10, 11, 12 (and would have removed 13 if it had stayed under 50; 13 has 81 dirs, so it stays). Positives 6 and 14 are never dropped by this rule. |
| `full` | Keep every folder 0–14, including the tiny ones. |
| `merge_rare` | Multiclass only (8–13 become class 99). Dead for this campaign. |

**Augmentation / loss profile**

| Id | What it changes |
|----|-----------------|
| `baseline` | Target about **4 negatives per robbery** in the training plan (`negative_to_robbery_ratio: 4`). No extra FP loss. |
| `fp_hardened` | Target about **6 negatives per robbery**. Loss type **asymmetric**. **Hard-negative mining** on. When the old mass-augmentation planner runs, negatives are boosted ×1.35 and robbery variants are cut ×0.85. This profile was designed for the **15-variant** mass augmentation, not for the new “5 variants, train only” proposal. Say whether hardening still means anything if you cap augmentation at 5 and you already subsample category 6. |

### 4.2 The four binary cells

| Cell | Task | Poses | Class map | Profile | What it actually is |
|------|------|-------|-----------|---------|---------------------|
| `bin_full` | binary | `poses_full.npy` | `drop_below_50` | baseline | Default full-grid skeletons. Drops tiny categories. 4:1 negative target. This is the cell to beat. |
| `bin_full_hardened` | binary | `poses_full.npy` | **`full`** (tiny categories **kept**) | fp_hardened | Same poses as `bin_full`, but **harder FP loss** and, inconsistently, it **keeps** categories 8/10/11/12 that `bin_full` drops. |
| `bin_filtered` | binary | `poses.npy` | `drop_below_50` | baseline | Same labels and drops as `bin_full`, but the **compact** sequence. A different time base, not a small tweak. |
| `bin_filtered_hardened` | binary | `poses.npy` | `drop_below_50` | fp_hardened | Filtered poses **plus** the FP-hardened loss. Unlike `bin_full_hardened`, this one **does** drop tiny categories. The hardened pair is not a clean ablation. |

There is **no cell** whose only extra factor is “sanity pass.” Sanity is a new gate in front of all of them. There is **no cell** that trains on native 8 s windows under this binary grid (that was a separate campaign). There is no cell with the new 5-variant policy written down; mass augmentation (`variants_per_clip: 15`, target ~100 000 train rows) is the old one and is **not** what the owner is proposing now.

You must say:

- Whether the next campaign is **one** cell (`bin_full` + sanity) plus ablations, or several.
- Whether `bin_filtered*` is worth the GPU given the timeline mismatch.
- Whether `fp_hardened` should be redefined (loss and sampling only) so it does not secretly change which categories exist.
- Whether any **new** cell is justified (for example sanity-on vs sanity-off on `bin_full` only; or a native-rate window cell). Name it and say what it is **not** allowed to change at the same time.

GPU budget: historically **2 jobs** on one GPU. A grid of 4 cells × 12 architectures is out of scope unless you cut architectures first.

---

## 5. Architectures already tried

Shortlist kept in November 2026 after a binary-full validation (ids are catalog numbers):

| Ids | Family |
|-----|--------|
| 5 | TCN |
| 11, 12 | Dilated TCN |
| 13 | Residual TCN |
| 37 | Joint attention |
| 40, 41 | TCN + LSTM |
| 48, 49, 50 | TCN + GRU |
| 53 | Conformer-style |
| 57 | Multi-stage TCN |

Dropped earlier as a weak tail, not because F1 fell below ~69 on that val: some plain TCNs, one dilated TCN, some transformers, a conformer-lite, one multi-stage TCN.

### 5.1 What is deployed, and what the 96-frame training run did

Campaign `campaign_20261103_230735`, cell `bin_full`. Both checkpoints are `PoseTCNGRUClassifier`, `seq_len=96`. They are **not** the same graph.

| | 48 | 49 |
|--|----|----|
| Family | `tcn_gru` | `tcn_gru` |
| TCN layers | **2** | **3** |
| TCN hidden | 128 | 128 |
| GRU layers / hidden | 1 / 128 | 1 / 128 |
| Dropout | 0.2 | 0.25 |

**Deployed rule:** `robbery_score = (P48 + P49) / 2`, alarm if score ≥ **0.50**. Preprocess on the 96-frame buffer: `valid_mask` if present, NaN→0, normalize, `add_velocity`, `temporal_resize` to 96.

Held-out **full-clip** test (about 461 positives / 1 918 negatives; support is the audit’s, do not recompute it):

| Model or pair | Rule | Recall | FP rate |
|---------------|------|--------|---------|
| 48 | threshold 0.50 | 80.5% | 2.92% (56 / 1 918) |
| 49 | threshold 0.52 | 80.7% | 2.55% (49 / 1 918) |
| **48+49 mean** | **0.50 / 0.50** | **81.8%** | **2.19%** |
| 48+49 mean | 0.80 / 0.80 | 72.2% | 1.15% |
| 49+53 mean | 0.50 / 0.50 | 84.6% | 2.09% |
| 49+53 AND | 0.92 / 0.92 | 67.2% | 0.47% |
| 11+49 AND | 0.86 / 0.86 | 66.4% | 0.31% |

The low-FP AND points sit **under the new recall floor of 75%** (§8). They are evidence that FP can be pushed down, not candidates to deploy. Val reference for the deployed pair: mean 48+49 @ 0.50 on `bin_full` val was about **F1 86.3%**, **recall 82.4%**. Store alarms were still on the order of **~10% of interactions**. Curated clip FP is not store FP.

**Same families, trained and tested on native 96-frame windows** (8 s, stride 4 s) instead of a resampled full clip:

| Model or pair | Full clip | 8 s window |
|---------------|-----------|------------|
| 49 @ ~0.50 | recall 80.7%, FP **2.6%** | recall 80.7%, FP **11.9%** (~4.7×) |
| 48 @ 0.50 | recall 80.5%, FP **2.9%** | recall 76.6%, FP **11.0%** |
| 48+49 mean @ 0.50 | recall 81.8%, FP **2.2%** | recall 79.1%, FP **10.9%** |
| 49+53 AND, recall near 67% | FP **0.47%** @ 0.92 | FP **5.3%** @ 0.50 |

Other families in that window run (53 conformer-lite, 57 ms-tcn, 13 res-tcn, 11 dilated TCN) showed the same pattern: higher FP at matched recall. Pushing the window threshold until FP looked like the clip campaign dropped recall to about **40%**.

**Recall floor for the next campaign, owner’s words.** Minimum **75%** robbery recall: at least 3 of 4 thefts. Below that, a false-positive rate of 0.0001 is **not** a success. The only exception you may argue is: recall is low **because there are not enough robbery clips**, and more staged robberies would raise it without a new method. The owner can record on the order of **10 000 extra category-6 clips** and retrain. If that is not your reason, do not recommend an operating point under 75%.

Typical training recipe you may change: **15–30 epochs**, Adam, learning rate **1e-3**, dropout ~0.1, batch 32–128, checkpoint chosen by **validation accuracy**. That selection rule is a poor proxy for low FP.

Ensemble rules already implemented: **AND, mean, cascade, majority** (often 2-of-3). Preset triplets mixed families, for example (49, 53, 11) and (49, 50, 53). Correlated GRU copies make AND very conservative. Diverse families can cancel different mistakes or cancel the true gesture.

---

## 6. Split and augmentation

Split unit: **clip uid**, stratified by folder category. Augmented rows stay in train with their parent clip. A random split of frames or windows is forbidden.

**Same source video, several clips.** A person can walk the aisle (category 0, ~6 s), then stop and conceal (category 6), then walk on (category 0 again). Those are **three independently cut clips**. Each `.npy` and each video file contains only that action, not the neighbouring ones. The owner’s decision: **do not** glue them back by source-video id. A clip-level split is the intended unit. The residual risk you may still mention, without overturning this, is that the same person and the same camera can appear in train and in test as different actions. That is accepted.

`suggest_split_ratios` depends on N:

| Usable clips N | Train | Val | Test |
|----------------|------:|----:|-----:|
| N < 200 | 60% | 20% | 20% |
| 200 ≤ N < 2 000 | 70% | 15% | 15% |
| 2 000 ≤ N < 20 000 | **75%** | **12.5%** | **12.5%** |
| N ≥ 20 000 | 80% | 10% | 10% |

**N = 19 717 is just under 20 000**, so the default heuristic is **75 / 12.5 / 12.5**, not 80/10/10. The window-campaign config hardcodes **80/10/10**. The owner thinks of the campaign as 80/10/10. Pin one ratio and freeze it for every architecture.

Order-of-magnitude if the 21.2% positive prior holds inside each split:

| Policy | Train clips (positives) | Val | Test |
|--------|-------------------------|----:|-----:|
| 80/10/10 | ~15 774 (~3 338) | ~1 972 (~417) | ~1 972 (~417) |
| 75/12.5/12.5 | ~14 788 (~3 130) | ~2 465 (~522) | ~2 465 (~522) |

Tiny categories can land **zero** clips in val or test under stratification. Say how you protect them (drop, pool as “other negative,” or force one clip into val).

**Augmentation the owner proposes:**

- Train only: about **5** geometric variants per real training clip. You choose whether the original row is extra.
- Val: real clips only. Epoch, threshold, and ensemble are chosen here.
- Final test: real clips only. No augmentation, no threshold search, no second look after the number is quoted.
- The old mass-augmentation run used **15** fixed recipes and aimed near **100 000** train rows, with extra variants for some negative categories and for robbery. That is not the proposal.

Five variants on ~15 800 train clips is on the order of **80 000–95 000** rows if the original is kept. Say whether that helps, whether category 6 should get fewer copies than scarce negatives, and whether the **first** sanity-on vs sanity-off run should have **augmentation off** so the two effects are not confounded.

Allowed op families in the current code: mirror, rotate, scale, shift, noise, speed. Reject any op that can create a joint jump larger than the sanity teleport thresholds. Those rows are samples production would drop.

---

## 7. Optional proposal — smooth the skeleton before training (not done today)

The owner has an **offline** smoother in another project (HAR_v2). It is **not** wired into this trainer, **not** wired into production C3, and **not** applied to the counts in §3. They want your opinion on whether the next campaign should run it on every training array.

**Idea.** Take each `poses_full.npy` (and each synthetic variant) and, **before** the network sees it, replace jitter with a more human trajectory: vibrating wrists and elbows, high-frequency shake, some global torso drift. The stored file on disk can stay raw. The tensor that enters augmentation and the model would be the smoothed one. Val and test would use the **same** smoother as train, or the comparison is meaningless. Production would also have to smooth the live buffer, or this is another train/serve mismatch.

**Status of the tool.** Experimental. Input is `(T, 8, 2)` or `(T, 8, 3)` with optional confidence; confidence below a threshold is set to NaN **before** smoothing. Joints 0–7 are the same eight. Core / torso joints are 0, 1, 6, 7. Two methods exist.

**Method A — temporal median, optional stabilization.**

1. Odd-window sliding median per joint (`nanmedian`). Edges do not invent samples.
2. If stabilization is on: an EMA of the hip center removes global drift by translating every valid joint in the frame; a second EMA is applied **only** to the core (shoulders and hips). Elbows and wrists do **not** go through that EMA.
3. A hysteresis state machine on core motion. While the torso is “quiet,” only the torso is stabilized; the arms stay raw, so a pocket gesture is not turned into slow motion. An earlier version that EMA-smoothed every joint did that and was rejected.
4. If a raw frame has fewer than 4 valid joints, the output frame is all NaN.

Typical starting points at 12 fps: window 5 with stabilization for a stable review; window 3 without stabilization when the gesture is fast.

**Method B — constant-velocity Kalman plus an RTS smoother, one filter per joint.**

- Distances are in torso lengths, so the noise scales with how large the person is in the image.
- Implausible spikes are rejected. A large torso jump is treated as an identity change and the filter is cut.
- Process noise adapts to speed and is different for core, elbow, and wrist.
- Observation noise follows detector confidence.
- Two profiles: `train` and `viz`. `viz` is quieter at rest; both are meant to stay responsive during a gesture. The profiles are a starting point, not a calibrated store model.

**Known limits.**

- A low-pass attenuates very fast concealments. That can hurt recall on the exact gesture this model exists to catch.
- The median does not enforce bone lengths. A short gap can blend with neighboring valid frames; the final mask only partially prevents that.
- Smoothing can **hide** a teleport. If you smooth first and then run sanity, a glitch may pass. If you run sanity on the raw array and only then smooth, you still drop teleports and you only denoise clips you already trust. The owner has not chosen the order. You must.
- Applying the smoother to synthetic variants as well as the original is what they asked. Say whether that double-processes noise the augmentation just added.

**Question for you (Q21).** Use it or not. If yes: which method, which profile or window, raw-then-sanity-then-smooth versus smooth-then-sanity, and whether val/test/production must share it. If no: one sentence on why jitter should be left for the network.

---

## 8. How training is selected today, and why you may change it

- Checkpoint: best **validation accuracy**. Replace this. Prefer validation **recall at a fixed FP budget**, or a utility you define in one sentence.
- Thresholds: sweep on val from 0.50 to 0.98 (step 0.02) for probabilities, and a logit-margin sweep. **Do not tune on test.**
- Ensemble grid: AND / mean / cascade / majority, including a high-threshold mean grid from 0.85 to 0.96. Easy to overfit the val set if you search hundreds of triplets. Cap the search and say how.
- Report a curve, not one accuracy: recall, FP rate, precision, support, at the val-chosen threshold, then **once** on test.
- Also report a session illustration `1 − (1 − p)^k` and state that windows are correlated.

---

## 9. Questions you must answer

Answer every question. If evidence is thin, state the assumption and give a conditional answer.

**Q1. Sanity specification (required).** Today the trainer does **not** apply §3.4. The next version will, on every real clip and every synthetic variant, and will drop failures from train, val, and test. Say **accept** or **amend**. If you amend, give the new threshold and which real gesture you are trying to keep or reject (profile reach, back view, cart turn, true teleport). Category 6 now fails **9.2%** under this spec on raw `poses_full.npy`. Is that low enough to train? Should a variant be re-checked after augmentation, or is the parent clip’s pass enough?

**Q2. Profile grace.** Are ~16 recovery frames and anchor step ≤ 0.32 × torso sensible at 12 Hz? What real track switch gets through if grace is too loose?

**Q3. Pose tensor.** `poses_full.npy`, `poses.npy`, or full poses with the validity mask inside the network? Which matches production chunks?

**Q4. Time base.** (A) full-clip resample to 96, (B) native 96-frame / 8 s windows with a window label policy you specify, or (C) something else. A previous 8 s run did not beat full-clip ensembles on curated data. What single change would make a new window run informative?

**Q5. Five variants (required).** Is 5 right, too many, or too few after sanity? Same multiplier for every category, or fewer copies of category 6? Which ops? Is mirror safe? Should the first sanity ablation be **unaugmented**?

**Q6. Class balance (required).** Usable prior is **21.2%** positive, and the split preserves it. Keep it, reweight, or subsample? Give the **one** train positive share you would use. How do you stop a 0.5 threshold being meaningless at a store prior ≪ 1%?

**Q7. Architectures already in the catalog.** Keep, drop, or replace: TCN, dilated TCN, residual TCN, TCN-LSTM, TCN-GRU, joint attention, conformer, multi-stage TCN. Shortlist of **≤ 10 runs** with `seq_len`, epochs, early stop. Justify diversity versus three TCN-GRU copies.

**Q8. New architectures (required).** Name up to five families **not** in §5 (graph conv on 8 joints, a small modern temporal model, two-stream position+velocity with velocity defined **after** any resize, or others you justify). Mark each **try now / later / never** for this GPU budget (about two jobs at a time). Say what you drop from the 12 to make room. “Keep the same 12” is not an answer.

**Q9. Epochs and optimization.** The grid used ~15–30 epochs, lr 1e-3, select-by-accuracy. What schedule, weight decay, grad clip, and epoch budget? When is 30 epochs too many after 5× augmentation on ~15 000 real train clips?

**Q10. Ensembles.** Similar vs different members. Rank mean, AND, 2-of-3, cascade for “high recall, then min FP.” Default pair or triplet and a threshold **policy**. How many seeds (1 vs 3)?

**Q11. Calibration.** Temperature scaling on val before ensembling scores that live on different ranges: yes or no?

**Q12. Hard negatives.** After sanity, is the next FP lever architecture or mining store false alarms? How many such clips would change the plan?

**Q13. Leakage.** Three concrete ways this project could fool itself.

**Q14. Operating points.** The floor is **75% recall**. Give a research point and a deploy point at or above it, with max clip FP and the session translation. A point under 75% is allowed only if you claim more robbery clips (the owner can add on the order of 10 000) would lift it, and you say how many. You may reject the old 0.01% clip-FP target if it sits below the label-noise floor or below 75% recall.

**Q15. Ablations.** Three mandatory ablations before a long sweep, and what is a waste of GPU.

**Q16. Falsifier.** If sanity-on vs sanity-off shows no FP drop at fixed recall, what is the next hypothesis?

**Q17. Category mix (required).** Is §3.2 a good prior? Should category 6 be subsampled, and to what fraction? What happens to robbery recall if it is cut in half? Which negative ids should be expanded, dropped, or upweighted? One concrete sampling recipe.

**Q18. The run list (required).** Exact campaigns: cell (§4), architecture, epochs, seed count. Split “must train” from “only if the first wave is stuck.” Copies 48 vs 49 vs 50 need a reason or they are cut.

**Q19. Binary cells (required).** For `bin_full`, `bin_full_hardened`, `bin_filtered`, `bin_filtered_hardened`: run, drop, or fix the inconsistency (hardened+full keeps tiny categories; hardened+filtered drops them). Name any **missing** cell (sanity ablation, native window, redefined hardening). Say what a cell is not allowed to change at the same time as another factor.

**Q20. Anything else (required).** Three short lists, no padding:

- Recommendations the brief did not ask for. Each: what, why, what evidence would show it was wrong.
- Questions the owner should still answer, only if the answer changes the recipe.
- What you would not spend time on.

If a list is empty, say so in one line.

**Q21. Skeleton smoothing (required).** Read §7. It is **not** in the current trainer. Should the next campaign smooth every original `poses_full.npy` and every synthetic variant before the network? If yes, name the method (`median` window 3 or 5, with or without stabilization, or Kalman `train` / `viz`), the order relative to sanity (smooth can hide a teleport), and whether val, test, and production must use the same smoother. If no, say what jitter you prefer to leave in the loss. Do not recommend wiring it into production HAR v3; this question is only the Stage-1 tensor.

---

## 10. Non-goals

- Do not redesign the tracker, Triton pose model, or the HAR second stage.
- Do not propose RGB training.
- Do not propose a 50-architecture or 4-cell × 12-model grid.
- Do not recommend deleting category 6. Subsampling is allowed.
- Do not quote a store FP rate you cannot compute. You may bound it.
- Do not revive multiclass.

---

## 11. Facts you must not “correct” without saying you are assuming

- Usable pool: **19 717 sanity PASS** / **23 737** quality-OK / **16.94%** fail. Category 6: **3 808 pass / 384 fail**. Category 14: **365 pass / 36 fail**. Positives: **4 173 (21.2%)**.
- The strict filter’s ~50% fail rate and category 6’s ~42% fail rate are **obsolete**.
- Split unit is the clip uid. At this N the code heuristic is **75/12.5/12.5** unless pinned. Owner intent is **80/10/10**.
- Five train-only variants is the proposal. Fifteen was the old mass augmentation.
- Strong historical models were TCN-GRU **48/49**, often ensembled with conformer-like **53**.
- Production buffers are short and fixed. Full-clip resampling is a known risk.
- Multiclass is cancelled.
- Category names are the table in §2.2. Category 14 is “object into a bag” and is a positive. Categories 2, 3, and 4 are the look-alike negatives.
- Split stays at **clip** level even when several clips were cut from one recording. Each file contains only its own action.
- Production scores **96-frame** buffers with **48+49 mean @ 0.50**. Native 96-frame **training** raised FP about 4–5× at the same recall (§5.1).
- Recall floor for the next campaign is **75%**. Data are **12 fps**; if a clip is not, resample to 12 fps rather than mixing rates.
- **Sanity is not in the current training loop.** The next version is proposed to gate every real clip and every synthetic on §3.4.
- **Skeleton smoothing is not in the current training loop.** It is an optional preprocess from HAR_v2 (§7), offline only.

---

## 12. What you must write back

Write **one Markdown file in English**. Suggested name: `EXPERT_RESPONSE_SANITY_BINARY_CAMPAIGN.md`.

The file is the whole answer. Do not wrap it in a chatty preamble and do not ask the owner what to do next. Before you write it, re-read your own draft against §1–§11 and remove anything you cannot tie to a number or a decision in this brief. Use these sections, in this order:

1. **Executive summary** (at most 12 bullets). What to train, what not to train, expected direction of recall and false positives.
2. **Answers to Q1–Q21.** One heading per question. No skipped numbers.
3. **Campaign you would actually run.** A table or numbered list: cell, architecture, `seq_len`, epochs, early-stopping rule, augmentation (on/off, how many, which classes), split ratios pinned, seeds. A separate **do-not-run** list (multiclass, cells, architectures, augmentations).
4. **What you would change** relative to today: the sanity specification in §3.4 (accept or amend; it is not in training yet), whether to smooth (§7), checkpoint metric, threshold protocol, ensemble rule, class balance, category-6 sampling, pose source. Each change in one or two sentences with the reason.
5. **Execution plan.** Order of runs for about six weeks on one GPU with two jobs at a time. Mark each step S/M/L. Name the metric that **stops** the plan.
6. **Acceptance.** How the owner knows it worked, in curated-clip units **and** in a session/interaction illustration. Include the sanity-on vs sanity-off comparison.
7. **Risks and assumptions.** What would make this advice wrong.

Be specific. Prefer fewer runs that answer a question over a grid that confounds sanity, pose source, hardening, and augmentation in the same step.
