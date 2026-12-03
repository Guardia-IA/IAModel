# Expert assignment — Sanity-filtered skeleton training, architectures, and ensembles

**Date:** 2026-12-03  
**Product:** Kanvis Stage-1 shoplifting / concealment detector from **2D upper-body pose sequences** (not RGB video at inference).  
**Audience:** An external agent.  
**Language of your response:** English.

**You must think as a senior expert in machine learning, deep learning, and pose tracking / skeleton-based human activity recognition.** Treat track identity, keypoint noise, temporal scale, class imbalance, and train/serve mismatch as first-class problems. Do not answer as a generic chatbot. Quantify trade-offs. Prefer one recommended path over a menu of equal options.

**This document is self-contained.** You do not need the repository. Section 2 is the **final** sanity preflight (3 December 2026, after profile-turn grace and the relaxed limb-swap rule). Do not replace those counts with guesses.

---

## YOUR TASK

The owner is about to **retrain** after applying a **geometric pose sanity filter** so that clips with teleports, limb swaps, and impossible skeleton jumps are **not** used as training labels. The hypothesis (see §4) is that unstable pose sequences inside **robbery-labeled** clips taught the model to treat **tracking glitches** as theft, which then fires on similar glitches in the store.

They want:

1. Train only on clips that **pass** sanity (and the existing quality gates).
2. **Balance** the remaining set (robbery vs non-robbery).
3. Apply **about five geometric augmentations per real clip**, without letting synthetics dominate one class.
4. Train **several architectures**, not one.
5. Build **ensembles** that are coherent: either diverse error modes or correlated strong models — **you must decide which and why**.
6. Keep **robbery recall high** and push **false positives as low as possible**, judged eventually in **store / session** units, not only curated-clip F1.

### What you MUST deliver

One Markdown file, suggested name `EXPERT_RESPONSE_SANITY_ENSEMBLE_YYYYMMDD.md`, containing:

1. **Executive summary** (≤12 bullets): what to train next, what to drop, expected FP/recall direction.
2. **Answers to every question Q1–Q19** in §9. If data are missing, state the assumption and give a conditional recommendation. **Q8, Q17, Q18 and Q19 are mandatory:** other architectures, whether the category mix (especially category 6) should be cut or some negative categories expanded, and any further recommendation or question you believe would improve the model.
3. **Concrete campaign recipe**: dataset filters, the **clip-level split** in §2.3 (say if 80/10/10 should be pinned), sequence length and time base, augmentation policy (whether **5 variants per training clip** is right, or fewer, or class-dependent — **validation and test stay real clips only**), architecture shortlist (6–12 runs max, with epoch/LR/early-stop), ensemble rule, seeds, and a **do-not-run** list.
4. **Why sanity filtering helps or hurts recall** under the failure modes in §3.
5. **Ranked 6-week plan** with cost S/M/L and the metric that would kill the plan.
6. **Acceptance criteria** in both **curated-clip** units and **session / interaction** units.
7. **Architectures the owner has not tried** (or under-tried) that you would add, with a one-line reason each, and which ones you would **not** add.
8. **Anything else you think matters** (§9 Q19). Do not stop at the numbered questions. Add recommendations, risks, and the questions the owner should answer next if they would change the campaign.

Do not ask the owner what they want you to do. The task is this document.

---

## 1. Product and pose contract

### 1.1 What the model sees

- One tracked person, **8 joints**, order: left/right shoulder, elbow, wrist, hip.
- Tensor typically **`[T, 8, 2]`** normalized image coordinates (x/W, y/H).
- Files per exported user: `poses_full.npy` (fixed grid aligned to video frames), optional `poses.npy` (filtered / shorter), `valid_mask.npy`, `meta.json`.
- Production motion stage scores **fixed time buffers** (historically **8 s at ~12 Hz → 96 frames**, stride often **4 s**), not an arbitrarily long labeled clip.
- A later HAR / object stage may confirm alarms. **This brief is Stage-1 pose motion only.**

### 1.2 Business targets (do not confuse units)

| Target | Number | Unit |
|--------|--------|------|
| Store load | ~**1000 interactions/day** (one store, multiple cameras) | session / interaction |
| Working FP budget while iterating | on the order of **~10 false sessions / 1000** | session |
| Aspirational FP | closer to **≤ a few false alarms / 1000 interactions** | session |
| Owner preference | **high robbery recall**, then **minimum FP**. A point with recall ~50% and almost no daily FP can beat a point with recall ~75% and several FP/day. Exact cut is a product choice; propose an operating curve, not a single accuracy. |
| Historical campaign config (clip val, not store) | `target_recall_pct: 60`, `target_fp_rate_pct: 0.01` | **clip** — extremely strict; treat as aspiration, not as a number already achieved |

**Aggregation:** if each interaction contains about *k* overlapping decisions with per-decision FP rate *p*, session FP is about `1 − (1 − p)^k`. Curated **per-clip** FP of ~2% can look like **~10% of sessions** when *k* is a handful. Any recipe that only optimizes clip F1 can miss the product.

### 1.3 Labels

- Folder categories under `data_result/<category>/<clip>/`.
- **Robbery / concealment positive:** categories **6 and 14** (binary task). Other folders are negative actions (browse, pay, walk, etc.).
- **One label per clip.** The label does not mark the exact frame of the gesture.
- Known label noise: category 6 includes motions that look like pocketing; some are **not theft of store goods** (own phone, own item). Skeleton XY cannot see object ownership.
- Many robbery clips were **filmed on purpose** in an aisle (planned, single person), not only mined from store incidents.

---

## 2. How much data (final preflight, 3 December 2026)

Source: `preflight_sanity_20261203_171552.json`. Same root the next campaign should use: `/media/8TB/DatosEntrenamiento/datos_limpios_triton/data_result`. Runtime 25 min. Rules in force: profile-turn grace **and** limb-swap only when both wrists cross **and** shoulder-width/torso ≥ 0.40, more than 3 such frames.

| Pool | Count |
|------|------:|
| Clip directories on disk | **23 924** |
| Rejected before sanity (no users / no meta) | **187** (186 `no_users`, 1 `no_meta_json`) |
| Quality-OK candidates | **23 737** |
| **Sanity PASS (usable)** | **19 717** |
| Sanity FAIL | **4 020** |
| Fail rate on candidates | **16.94%** |

Earlier, stricter rules failed on the order of **half** the candidates, and about **42%** of category 6. A mid pass (profile grace only) still failed **7 198** clips. This pass fails **4 020**.

### 2.1 Fail reasons (the 4 020)

| `fail_reason` | Clips |
|---------------|------:|
| `track_teleport_step` | 2 585 |
| `torso_orientation_step` | 793 |
| `keypoint_teleport_step` | 618 |
| `unstable_warmup_extremities` | 15 |
| `no_skeleton` | 9 |

`limb_identity_swap` does **not** appear: brief profile, back-view, and one-arm reaches no longer fail the clip. Remaining fails are mostly a person-anchor teleport.

### 2.2 Category distribution

Folder id is the training label. **Binary positive = category 6 or 14.** Other ids are non-robbery actions. The owner does not want you to invent semantic names for ids that are not 6 or 14.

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
| 11 | 3 | 0 | 0 | — (none reached sanity) |
| 12 | 13 | 1 | 12 | 7.7% |
| 13 | 81 | 24 | 56 | 30.0% |
| **14 (robbery)** | **401** | **36** | **365** | **9.0%** |

Pass counts sum to 19 714; the summary reports 19 717 (three clips sit in the gap between per-category lines and the global counter — do not “fix” it).

**Usable binary prior (sanity pass):**

- Positives: 3 808 + 365 = **4 173** (category 6 is **91%** of positives).
- Negatives: 19 717 − 4 173 = **15 544**.
- Positive rate among usable clips: **4 173 / 19 717 ≈ 21.2%**.
- Category 6 alone is **3 808 / 19 717 ≈ 19.3%** of everything you would train on. On disk it is already 4 192 / 23 924 ≈ 17.5% of folders. The store prior is far below 1%.

The owner’s worry, which you must answer in Q17: **too many category-6 clips may hurt the model** (staged aisle robberies dominate the positive class and pull the decision boundary). You may recommend subsampling category 6, upweighting scarce negatives, or collecting more of a specific negative id. Do not drop category 6 entirely.

**Usable training set** for the next campaign means:

1. Pass existing collect quality (single primary user, minimum length / valid-frame policy as configured).
2. Pass **`evaluate_sanity_pose`** on `poses_full.npy` when it exists.
3. Then split **by clip identity** (never by augmented row) into train / val / test.

Do not put the 4 020 sanity fails back into training to “recover recall.”

### 2.3 Split and augmentation (this is the protocol — judge it)

The split is **by clip identity**, stratified **by folder category**, so each category keeps roughly the same train/val/test mix. A clip’s augmented copies never cross into another split. Frame-level or window-level random splits are not what this campaign does.

**Ratios the code will actually apply** (`suggest_split_ratios` in `model_config.py`), unless the run pins them:

| Usable clips N | Train | Val | Test |
|----------------|------:|----:|-----:|
| N &lt; 200 | 60% | 20% | 20% |
| 200 ≤ N &lt; 2 000 | 70% | 15% | 15% |
| 2 000 ≤ N &lt; 20 000 | **75%** | **12.5%** | **12.5%** |
| N ≥ 20 000 | 80% | 10% | 10% |

After sanity, **N = 19 717**, which is **just under 20 000**, so the default heuristic is **75% / 12.5% / 12.5%**, not 80/10/10. The window-campaign config file hardcodes **80/10/10**. The owner thinks of the campaign as **80/10/10**. You must say which to pin and why. Roughly, on the sanity-pass pool:

| Split if pinned 80/10/10 | Clips (all categories) | Of which positives (6+14), if the prior holds |
|--------------------------|-----------------------:|-----------------------------------------------:|
| Train | ~15 774 | ~3 338 |
| Val | ~1 972 | ~417 |
| Test (final, touched once) | ~1 972 | ~417 |

| Split if the heuristic wins (75/12.5/12.5) | Clips | Positives (6+14), if the prior holds |
|--------------------------------------------|------:|-------------------------------------:|
| Train | ~14 788 | ~3 130 |
| Val | ~2 465 | ~522 |
| Test | ~2 465 | ~522 |

Those positive counts are **19 717 × ratio × 0.212**. They are not a per-category guarantee: stratification is by folder id, so a tiny category (8, 10, 11, 12) can land **zero** clips in val or test. Say how you protect those ids (merge, drop, or force at least one clip into val).

**Augmentation the owner wants, and where it is forbidden:**

- **Train only:** about **5 geometric variants per real training clip** (on top of the original, or instead of counting the original — you must pick). Same multiplier for every class unless you argue otherwise.
- **Val: real clips only.** Use val to choose epoch, threshold, and ensemble. No synthetic rows.
- **Final test: real clips only.** No augmentation, no threshold search, no second look after you have quoted the number.
- Historical mass augmentation used **~15 recipes** and a target near **100 000** train rows. That is **not** the proposal. Five is.

Five variants on ~15 800 train clips is on the order of **~80 000–95 000** train rows if the original is kept. The owner wants you to say whether that is a good idea, whether 5 should be **less for the majority class and more for scarce classes**, or whether augmentation should be **off** for a first sanity-filtered run so the ablation stays readable.

---

## 3. Pose sanity filter (what it is and what just changed)

### 3.1 Purpose

Sanity answers: **is this skeleton sequence geometrically stable enough to train or run motion models?**

It is **not** an occlusion filter. Missing wrists are a separate gate in production (`wrists_visible`). Sanity looks for **instability**: identity switches, single-frame teleports, left/right limb swaps, impossible bone lengths, bad chunk stitches.

Production already **skips motion** when sanity is false. Training on clips that production would drop is a **train/serve mismatch**. Training on robbery clips that contain **real teleports** can teach **“glitch ⇒ robbery”** if those artifacts are more common in the positive folder than in negatives.

### 3.2 Main fail reasons (names)

| `fail_reason` | Intuition |
|---------------|-----------|
| `track_teleport_step` | Hip or shoulder midpoint jumps more than ~**0.45 × torso length** in one frame (after a short warmup). Classic track switch. |
| `keypoint_teleport_step` | Any of the 8 joints moves more than ~**0.38 × torso length** in one frame even if the hip stays put (wrist/elbow pop). |
| `torso_orientation_step` | Shoulder-width / torso ratio or shoulder-line angle jumps too hard (`max` ratio step ~**0.25**, angle ~**40°**), or a collapsed shoulder width suddenly expands. **This fires on real profile turns**, not only on glitches. |
| `limb_identity_swap` | **Not in this preflight’s fail list.** A frame counts only if shoulder-width/torso ≥ **0.40** (facing the camera) **and both** wrists sit on the opposite shoulder. Up to **3** such frames are allowed. Profile, back view, and a single arm reaching across the body do not count. |
| `hip_or_scale_jumps`, `implausible_bone_lengths`, `overlap_stitch_teleport`, `incomplete_skeleton` | Other geometric rejects. Full-skeleton ratio gate is **off** by default (`min_full_skeleton_frame_ratio = 0`). |

### 3.3 December 2026 change (profile-turn grace) — assume it is ON unless you argue to turn it off

Natural behavior the owner observed: person **faces the camera**, **turns slightly toward a cart**, skeleton **flattens in profile**, then **faces front again**. No hip teleport, motion is human.

New rule (conceptual):

- If the shoulder-width collapse/jump would have failed orientation (or a keypoint step), **but** the hip/shoulder **anchor step** on that frame is small (≤ ~**0.32 × torso**), **and** shoulder width **recovers** toward the recent frontal width within ~**16 frames**,
- then that episode is **not** a sanity failure.

Still fail: large **anchor** teleports, a sustained frontal swap of **both** arms, implausible bones, stitches. One-arm reaches and brief profile or back views are kept. That is why category 6 fail rate fell to **9.2%**.

**Your job includes:** say whether this grace is the right inductive bias for training, whether 16 frames / 0.32 is too loose for 12 Hz data, and whether robbery recall will rise because true concealments in profile are kept.

### 3.4 Hypothesis you must stress-test

> Unstable pose snippets inside robbery clips were associated with the positive label. In the store, a benign shopper with a similar tracking pop is scored as theft. Filtering those clips before training should cut that false-positive mode **without** being a substitute for hard-negative mining of real shopping behavior.

Argue for or against. Name an experiment that would falsify it (for example: same architecture, same split, sanity-on vs sanity-off, report FP at fixed recall on a **frozen** test, plus a slice of test clips that fail sanity held out of both trains).

---

## 4. What was trained before (full-clip campaign, ~November 2026)

This is the “campaign from about a month ago,” not the unfinished 8-second window campaign.

### 4.1 Protocol

- One labeled clip → time-resampled to a fixed **`seq_len` (often 64 or 96)** → one score.
- A 4 s theft and a 20 s browse become the **same length**. Duration can leak into the label.
- Production does **not** feed that warped full clip; it feeds **~8 s native-rate buffers**.
- An audit found **8 s window training on the same curated clips did not beat full-clip ensembles** on the metrics they published (window FP several times higher at similar recall). Do **not** propose “just train 8 s windows on the same clips” unless you explain what was unfair and what you change (labels at window level, negatives from store, no resampling, sanity, etc.).

### 4.2 Architectures actually shortlisted (12 experiment IDs)

From the campaign config comment (IDs are catalog numbers, not a claim that every ID was equally strong):

| ID | Family (as named in config) |
|----|-----------------------------|
| 5 | TCN |
| 11, 12 | Dilated TCN |
| 13 | Residual TCN |
| 37 | Joint attention |
| 40, 41 | TCN + LSTM |
| 48, 49, 50 | TCN + GRU |
| 53 | Conformer-style |
| 57 | Multi-stage TCN |

Dropped earlier as weak tails (not because F1 collapsed below ~69 on that val): some plain TCNs, a dilated TCN, some transformers, a conformer-lite, a multi-stage TCN.

**Deployed / often cited pair:** models **48 and 49** (TCN-GRU family), combined with a **mean** (or AND) rule. On one **curated clip** test, a strong full-clip ensemble region was roughly:

- Around **80% recall** with about **2–3% FP** on curated negatives for strong single models.
- Ensembles inside a **≥66% recall** band reaching **well under 1% clip FP** on that same curated test (examples quoted in an internal audit: 49+53 AND at a high threshold; 11+49 AND).  
- **Store** false alarms were still on the order of **~10% of interactions** in the owner’s experience — consistent with **aggregation + domain shift + threshold**, not with “the curated test already is the store.”

Epochs in the experiment grid are typically **15–30**, Adam, learning rate often **1e-3**, dropout ~**0.1**, batch **32–128**, checkpoint often chosen by **validation accuracy** (a poor proxy for low FP). There is no universal early-stopping policy you must preserve.

### 4.3 Ensembles already implemented

Rules in the campaign evaluator: **AND, mean, cascade, majority** (often 2-of-3). Grids of thresholds from ~0.5 up to ~0.98. Preset triplets included mixes such as **(49, 53, 11)** and **(49, 50, 53)** — i.e. **GRU-family with conformer and dilated TCN**, not only clones.

**Open design choice for you:** correlated TCN-GRU copies (48/49/50) vs **diverse** families (temporal conv vs attention vs graph). Correlated models make AND very conservative (recall dies). Diverse models can AND away different mistakes **or** AND away the true gesture if only one family sees it.

### 4.4 Augmentation that exists today (do not confuse with the new request)

Historical **mass augmentation** config:

- Up to **15 fixed recipes** per clip (noise, mirror, small geometric ops).
- Target on the order of **~100 000 training rows**.
- Extra variants for some hard-negative categories and extra robbery variants.
- Identity row not always counted inside the 15.

**Owner’s new request (this is the policy to design, not the old 15):**

- About **5 variants per real clip**.
- The **class balance of real clips must be preserved** (or explicitly re-balanced). Five copies of every robbery and five copies of every negative keeps the prior; five copies only on the minority class changes it. Say which you want and why.
- Augment **train only**. Val and test stay **real, unaugmented** clips.
- Augmentations must be **label-preserving** for skeleton theft: horizontal mirror is usually OK; large time-warp may recreate the duration shortcut; noise that **creates** teleports larger than the sanity thresholds is harmful (you would train on samples production would reject).

Propose the five ops (or a random subset of a library) and a **balance formula** (weights, sampler, or caps).

---

## 5. Constraints the next campaign must respect

1. **Split by source clip (and ideally by filming session / video id if present in `meta.json`).** Augmented rows of the same clip must not cross the split. Random frame splits are forbidden.
2. **Sanity on or off is an experimental factor**, default **on** for the run the owner wants, with one ablation **off** on a subset if cheap.
3. **Same pose tensor family in train and in the reported test** (`poses_full` vs filtered `poses.npy`). Do not train on filtered and quote a test on full without saying so.
4. **Do not select the decision threshold on the test set.** Sweep on val; report test once.
5. **Report a curve:** recall vs FP rate, plus precision, at several thresholds — not a single accuracy.
6. **Binary task** (robbery vs rest) is the deployment head. Multiclass can be an auxiliary run only if you justify it.
7. GPU budget is modest (historically **2 jobs** on one GPU). A 60-model sweep is out of scope. Your shortlist must fit a **small** grid.
8. Pose extractor for this disk set is **Triton YOLO-pose + tracker**, closer to production than an old Ultralytics-only dump, but **camera, crop, and tracker** can still differ. Mention residual domain gap; do not pretend filtering solves it.

---

## 6. Failure modes you should design against

| Mode | Mechanism | What to do in the recipe |
|------|-----------|---------------------------|
| Glitch ⇒ robbery | Teleport / swap inside positive clips | Sanity filter; do not augment noise above teleport thresholds |
| Profile turn ⇒ robbery or ⇒ drop | Shoulder width collapses when the person turns to a cart | Profile grace; check recall on profile-heavy robbery clips |
| Duration shortcut | `temporal_resize` of whole clip | Prefer native-rate windows **or** prove resize is harmless; do not mix both in one number |
| Prior shift | Train prior 20–35% positive, store prior ≪ 1% | Thresholds and calibration for rare events; do not stop at argmax / 0.5 |
| Aggregation | Many windows per session | Report a simulated session FP (`1-(1-p)^k`) and say which *k* you assumed |
| Ensemble suicide | AND of correlated models | Prefer pairs with **measured disagreement** on false positives |
| Ensemble suicide II | AND of models that only fire on different true gestures | Prefer mean or a 2-of-3 if AND kills recall below the floor you set |
| Label noise | Own-phone “concealment” | Cannot be fixed by architecture; flag as a ceiling on precision |
| Over-filtering | Sanity removes most real robberies | Cap: if category-6 pass rate collapses, loosen orientation **before** adding capacity |

---

## 7. Metrics (use these names)

**Clip test (frozen, unaugmented, sanity policy declared):**

- `support_pos`, `support_neg`
- `recall` on positives (categories 6 and 14)
- `fp_rate` = FP / negatives
- `precision`, `f1`
- Threshold **chosen on val** under an explicit constraint, e.g. **max FP rate subject to recall ≥ R** (propose R; do not silently use 0.5)

**Session proxy (even if you only have clips):**

- Assume *k* overlapping decisions per interaction (propose *k*, e.g. 3–8).
- `session_fp ≈ 1 − (1 − fp_rate)^k` if decisions were independent — state that they are **not** independent, so this is an **upper-ish** illustration, not a store measurement.

**Sanity diagnostics to publish with the dataset card:**

- Pass/fail counts **by category**
- Fail counts **by `fail_reason`**
- Fraction of category 6 removed
- A note that profile grace was on

**Checkpoint selection:**

- Do **not** pick the epoch by validation accuracy alone.
- Prefer val **recall at a fixed FP budget**, or val utility you define. Say the rule in one sentence.

---

## 8. Owner’s intended campaign (starting point — you may rewrite it)

Treat this as the owner’s draft, not as gospel.

1. Finish the full-data sanity preflight with **profile grace enabled**. Publish pass/fail by category.
2. Build the training pool = quality OK **and** sanity pass.
3. Stratified split by clip uid. Default code at N = 19 717 is **75/12.5/12.5**; the owner’s intent is **80/10/10**. Pin one (§2.3) and keep it frozen for every architecture.
4. **Five augmentations per training clip only.** Val and the final test are unaugmented real clips. You may replace “always 5” if §9 Q5 says so.
5. Train a **shortlist** of architectures (rewrite the 12 IDs if you want fewer, stronger runs): mix of temporal conv and at least one attention or graph model.
6. Epochs: owner historically used ~**15–30**. You may change this. Recommend early stopping, LR schedule, and gradient clipping if you believe the old setup overfit or underfit.
7. Ensemble **2 or 3** models. Owner is unsure whether members should be **similar** (48/49/50) or **different** (TCN-GRU + conformer + dilated TCN). Decide.
8. Primary reported point: **high robbery recall**, **lowest FP** that still meets the recall floor you chose.
9. Ablation: one strong architecture **without** sanity filter on the same split, to measure the FP change attributable to filtering.

If you disagree with step 4 or 7, replace them and explain the cost.

---

## 9. Questions you must answer (Q1–Q19)

**Q1. Sanity as a training filter.** Should every sanity fail be dropped, or only `track_teleport_step`, `limb_identity_swap`, and `keypoint_teleport_step`, while `torso_orientation_step` is kept when profile grace already passed? What fail rate on category 6 would make you **stop** and loosen the filter instead of training?

**Q2. Profile grace.** Are `recover_frames ≈ 16` and `max anchor step ≈ 0.32 × torso` sensible at 12 Hz? What failure mode appears if grace is too loose (a real track switch that “recovers” shoulder width)?

**Q3. Pose tensor.** Train on `poses_full.npy`, on filtered `poses.npy`, or on full poses with an explicit validity mask inside the network? Which matches production chunks?

**Q4. Time base.** For this next campaign, do you recommend (A) full-clip resample to 96, (B) native 96-frame / 8 s windows with a **window label policy** you specify, or (C) something else (e.g. 4 s, 6 s, multi-scale)? Given that a previous 8 s run **did not** beat full-clip ensembles on curated data, what single change would make a new window run informative rather than a repeat?

**Q5. Five variants — do this, or don’t (required).** The owner’s proposal is **5 geometric variants per real training clip**, original clip kept, **val and final test never augmented**. Answer all of the following, with one recommended policy at the end:

- Is 5 a good default, too many, or too few once sanity has already removed glitches?
- Should the multiplier be **the same for every category**, or higher for scarce ids and lower for category 6 (see Q17)?
- Name the ops you would allow. Reject any op that can **manufacture a teleport** larger than the sanity thresholds (those rows would be samples production drops).
- Is horizontal mirror safe when the label is only “robbery”, not “left hand”?
- Should the **first** campaign train **without** augmentation so sanity-on vs sanity-off is not confounded, and only turn 5× on after that?

**Q6. Class balance (required).** After sanity the usable set is **19 717** clips, of which **4 173 are positive (21.2%)** and **3 808 of those are category 6**. The split above **preserves that prior** inside train, val, and test. Say whether training should keep it, or rebalance (loss weight, sampler `positive_share`, or subsampling). A target like “one positive per four negatives” changes the train prior without changing val/test — say if you want that. How do you stop a 0.5 threshold being meaningless when the store prior is ≪ 1%? Give one number: the train positive share you would actually use.

**Q7. Architectures.** Keep, drop, or replace each family: TCN, dilated TCN, residual TCN, TCN-LSTM, TCN-GRU, joint attention, conformer, multi-stage TCN, ST-GCN / skeleton graph, 1D CNN, pure Transformer. Give a **shortlist of ≤10 training runs** (architecture + seq_len + epochs + early stop). Justify diversity vs a tight TCN-GRU cluster.

**Q8. New architectures (required).** The owner wants architectures they have **not** already run, not a reshuffle of TCN-GRU 48/49/50. Name up to **five** families outside the current shortlist (graph conv on 8 joints, a small modern temporal model, two-stream position+velocity with a consistent velocity definition, or others you justify). Mark each **try now / later / never** for an 8-joint upper body and a small GPU (about two jobs at a time). Say what you would **drop** from the existing 12 to make room. Do not answer “keep the same 12.”

**Q9. Epochs and optimization.** The grid used ~15–30 epochs, lr 1e-3, select-by-accuracy. What schedule, weight decay, grad clip, and epoch budget do you want? When is 30 epochs too many for this dataset size after 5× augmentation?

**Q10. Ensembles.** Similar vs different members. For the product goal (high recall, then min FP), rank **mean**, **AND**, **2-of-3 majority**, and **cascade**. Give a default pair or triplet and a threshold **policy** (not a single magic number). How many seeds per architecture (1 vs 3)?

**Q11. Calibration.** Temperature scaling or isotonic regression on val — worth it before ensembling scores that live on different ranges?

**Q12. Hard negatives.** After sanity, is the next FP lever **architecture** or **mining store false alarms** (clips the current ensemble fires on)? How many such clips would change your plan?

**Q13. Evaluation leakage.** List three concrete ways this project could fool itself (threshold on test, aug in val, split by window instead of clip, tuning sanity thresholds on the test store week). 

**Q14. Recall floor.** Propose numeric floors for a **research** operating point and a **deploy** operating point (recall and max clip FP, plus the session translation). The config’s 0.01% FP target is not mandatory if you show it is below the label-noise floor.

**Q15. Ablations (minimum set).** Which three ablations are mandatory before a week-long sweep, and which are waste?

**Q16. What would change your mind?** If the sanity-on vs sanity-off ablation shows **no FP drop at fixed recall**, what is the next hypothesis (label noise, window mismatch, camera domain, threshold aggregation)?

**Q17. Category mix (required).** Using the table in §2.2, is this distribution a good training prior? In particular: category 6 is **3 808 / 19 717 ≈ 19%** of usable clips and **91%** of positives, many of them staged aisle robberies. Should the owner **subsample category 6** (and to what fraction), **leave it**, or **collect or upweight** other categories? Call out categories that are too small to learn (8, 10, 11, 12) and categories with a high fail rate that may be glitch-heavy rather than “hard negatives” (7 at 48% fail, 3 at 26%, 5 at 20% with 1 126 fails). Give one concrete sampling recipe (clips per category in train, or weights) and say what happens to robbery recall if category 6 is cut in half.

**Q18. Architectures again, as a decision.** After Q7 and Q8, write the **exact list of runs** you want in the next campaign (name, why it is there, epochs, whether it is a new family). Separate “must train” from “only if the first wave looks stuck.” Similar copies (48 vs 49 vs 50) need a one-line justification or they are cut.

**Q19. What else (required).** After Q1–Q18, add whatever else you believe would improve this model and was not asked. Use three short lists:

- **Recommendations** you would make even though the brief did not ask (data, labels, split, loss, threshold, ensemble, evaluation, production mismatch). Each one: what to do, why, and what evidence would show it was wrong.
- **Questions the owner should answer** before or during the campaign, but only ones whose answer would change the recipe. Skip questions you can already resolve from this document.
- **What you would not spend time on.**

If you have nothing to add, say so in one line and why the brief already covers it. Do not pad.

---

## 10. Non-goals

- Do not redesign the camera tracker, Triton models, or the HAR second stage.
- Do not propose training on RGB pixels.
- Do not propose a 50-architecture grid.
- Do not claim a store FP rate you cannot compute from the numbers in this brief; you may **bound** it.
- Do not recommend deleting category 6. You may recommend **subsampling** it if §2.2 shows it dominates the positive class. Staged aisle clips are valid positives; geometric validity is a separate issue and is already applied.

---

## 11. Glossary

| Term | Meaning |
|------|---------|
| Clip | One labeled exported folder with pose arrays for a primary user. |
| Category 6 / 14 | Positive robbery / concealment labels in the binary task. |
| Sanity | Geometric stability gate (`sanity_pose`), not a theft classifier. |
| Profile grace | Do not fail a short front–side–front shoulder collapse if the body anchor does not teleport and width recovers. |
| Full-clip model | Whole clip resampled to a fixed `seq_len`. |
| Window model | Fixed-duration slice at native frame rate, closer to production buffers. |
| Ensemble AND | Alarm only if every member exceeds its threshold (low FP, fragile recall). |
| Ensemble mean | Average scores, one threshold (softer). |
| Session / interaction | Store unit: one customer visit, many windows. |

---

## 12. Facts you must not “correct” without saying you are assuming

- Final usable pool (3 Dec 2026 preflight): **19 717 sanity PASS** out of **23 737** quality-OK clips (**16.94%** fail). Category 6: **3 808 pass / 384 fail**. Category 14: **365 pass / 36 fail**. Positives combined: **4 173** (**21.2%** of usable clips). See §2.2 for every category.
- Old sanity, before profile grace and the relaxed limb-swap rule: on the order of **half** the candidates failed, and about **42%** of category 6. Do not cite those rates as the current filter.
- Strong historical models were **temporal conv + recurrent hybrids** (especially TCN-GRU **48/49**) plus a **conformer-like 53** in ensembles.
- Split unit is the **clip uid**, stratified by folder category. At N = 19 717 the code heuristic is **75% / 12.5% / 12.5%** because N &lt; 20 000. The owner’s intent, and the window-campaign config, is **80/10/10**. Val and test are **real clips only**.
- Historical mass aug was **~15 recipes**. **Five variants, train only**, is the new ask. You may reject it.
- Production buffer is **short and fixed**; full-clip resampling is a known scientific risk.
- Store FP has been **much more painful** than the best curated-clip ensemble numbers.

End of brief.
