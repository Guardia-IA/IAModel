# Kanvis Stage-1 — Sanity-gated binary campaign: recommended recipe and implementation plan

**Date:** 2026-12-03  ·  **Scope:** Stage-1 binary robbery scoring from one tracked person's 8-joint 2D pose sequence. Tracker, Triton pose model, HAR/object stages, RGB and multiclass are out of scope.
**Audience:** the development agent that will implement and run the campaign. Section 8 (Appendix) is the implementation spec.

**Conventions used below**

- *Brief numbers* (counts, historical rates) are copied from the brief. *Derived numbers* are arithmetic on brief numbers and are shown with the calculation. *Proposed settings* (seeds, patience, thresholds, quotas) are design choices, not measured optima.
- **B0** = today's recipe (legacy features, full-clip resize to 96, no sanity gate, model 49) **retrained on the new split**. It is the fair baseline. The deployed 48/49 checkpoints are *not* a fair baseline on the new split because they were trained on clips that will land in the new val/test (see Q13).
- **Replay unit** = a real clip is scored the way production scores a track: native 12 fps, 96-frame buffers at the production stride, production per-buffer sanity gate, clip alarm = any buffer ≥ threshold. **Legacy unit** = whole clip resized to 96, one score per clip (how all historical numbers were measured).
- **Selection metric** = validation FPR at 80% validation recall, replay unit, averaged over the three recall points {78%, 80%, 82%} to reduce single-point noise. Written below as **val-FPR@R80**.

---

## 1. Executive summary

1. **Keep the binary head (positive = 6 or 14) and the §3.4 gate, but measure before believing the hypothesis.** At clip level glitches are *anti*-correlated with theft in the raw data: 9.1% of positives fail the gate (420/4,593) vs 18.8% of negatives (3,600/19,141). A model trained without the gate sees glitchy clips that are only 10.4% positive (420/4,020) vs 21.2% among passing clips. "The training set paired glitch with theft" is therefore unlikely at clip level; expect a small effect from the training gate on the clean test. Keep the gate anyway for train/serve parity (production already gates).
2. **The biggest unmeasured problem is the unit of evaluation, not the architecture.** Every historical number is in the legacy unit; production scores 96-frame buffers. Build a **replay evaluator** first and re-score the deployed 48+49 with it (no training needed). All selection from now on uses the replay unit.
3. **Run the sanity ablation first: model 49, no augmentation, legacy features, 3 seeds per arm, identical sanity-PASS val/test.** One seed cannot resolve a ~25% relative FP change at ~30 test false positives.
4. **Test the time base with one real change: native 96-frame windows trained as multiple-instance bags** (clip label on the bag, smooth-max over window logits, no second resize). This is the change the old window run lacked (it labelled every window of a theft clip as theft). It also does temporal hard-negative mining by construction.
5. **Do not "fix" velocity by computing it after the resize.** In the full-clip regime that multiplies velocity by T/96 (2.5× for a 20 s clip) and breaks unit parity with production, where the buffer is already 96 native frames. Compute velocity on the native 12 fps grid, flag it invalid across gaps, and replace repeat-last-frame padding with invalid-flagged padding (feature contract **v2**).
6. **Pose source: `poses_full.npy` + `valid_mask.npy` plus per-joint validity channels.** Drop both `bin_filtered*` cells. One class map (`full`) for every cell. Retire `fp_hardened` as defined; hardening becomes "store negatives" (E7), which the MIL formulation absorbs with no gesture annotation.
7. **Split: pin 80/10/10 by clip UID over all 23,737 quality-OK candidates, stratified by category × sanity pass/fail.** At N = 23,737 the code heuristic also gives 80/10/10, so code and owner intent agree. Pass-only subsets ≈ 15,774 / 1,972 / 1,972 (≈ 417 positives in each held-out split).
8. **Balance: 20% positive draws (≈ 4:1), plain BCE, all unique category-6 clips kept.** Within positives, draw 80% category 6 / 20% category 14. Negatives in natural proportion. One learning-curve experiment (category 6 at 50%) answers both "what if we halve 6" and "would 10,000 more staged clips help".
9. **Augmentation: not five materialized copies.** Online random similarity transforms + mirror (with L/R swap) + low noise, re-sampled every draw, sampler-controlled class shares. Similarity transforms provably cannot change the sanity outcome, so the post-augmentation re-check is an assertion (only noise can fail it). Augmentation is off in the sanity, feature and time-base ablations.
10. **Architectures: anchor 49; challengers 53 (conformer) and a small masked 8-joint ST-GCN; a CPU gradient-boosted kinematic baseline.** Drop 5, 11, 12, 13, 37, 40, 41, 48, 50, 57 from training (48 stays as a frozen checkpoint for step 0). Final rule: equal-weight mean of temperature-scaled logits, ≤ 6 pre-registered candidates, threshold at val recall 80%.
11. **No smoothing in this campaign.** Raw jitter stays in the loss, as in production buffers.
12. **Expected direction (not a promise):** gate alone — small FP change on the clean test, slightly fewer positives scored end-to-end; MIL time base — the largest expected change in replay FP; store negatives — the largest expected change in store FP. Deployment needs measured store numbers: the curated test (≈ 1,555 negatives) cannot certify anything below ≈ 0.2% clip FP.

---

## 2. Answers to Q1–Q21

### Q1. Sanity specification — **accept the thresholds; amend the implementation; one audit-gated candidate change**

**Accept** the §3.4 thresholds as v1 of the gate for this campaign. Category 6 failing 9.2% (384 of 4,192) and category 14 failing 9.0% (36 of 401) is low enough to train: losing 9% of positives is a small fraction of the 50% cut that experiment E3 measures directly, so if E3 shows recall is insensitive to halving category 6, the 9% loss is irrelevant; if E3 shows strong sensitivity, the audit below tells us whether the 384 are real gestures.

**Mandatory implementation rules (these are amendments to *how* it runs, not to the numbers):**

1. Run the gate on the **raw 12 fps `poses_full.npy` with NaNs intact**: never after NaN→0 (a missing joint at (0,0) is a fake teleport), never after resizing to 96, never after smoothing.
2. Before freezing anything, the re-implementation must **reproduce the 3 December preflight exactly**: 19,717 PASS / 4,020 FAIL and the per-reason counts (2,585 / 793 / 618 / 15 / 9). Any difference is a bug, not a new result.
3. The production per-buffer gate and the training gate must be **the same function** (one module imported by both). Add a parity test on saved buffers.
4. **Synthetic variants:** rotation, uniform scale, translation and mirror-with-L/R-swap applied as one transform over the whole sequence are similarity transforms. Every §3.4 test is a ratio to torso length or an angle difference, so their outcome cannot change. Keep the re-check, but treat a failure after a similarity op as a **bug assertion** (log and stop). Only per-frame noise (and speed, which is not used) can legitimately fail; those variants are dropped and the original is used for that draw. The parent's PASS is therefore sufficient for similarity ops and insufficient for noise.

**Audit-gated candidate amendment (decided in week 1 on CPU, never by GPU runs):** the gate uses the *instantaneous* torso length as its scale. When a person bends to a low shelf or a cart, the image torso foreshortens and every threshold shrinks with it. The fail pattern is consistent with this: staff restocking (7) fails 48.1%, cleaning (13) 30.0%, basket/cart/bag (3) 26.2%, versus upright staged theft (6) 9.2%. Candidate v1.1: use `max(current torso, median torso over the trailing 12 frames)` as the scale. Recompute fails with v1.1 on CPU, then review a random sample of 50 clips whose status flips. **Adopt v1.1 only if** ≥ 80% of flips are plausible human motion (bending, crouching, reaching low) **and** zero flips are track switches; then use it in training *and* production. Otherwise ship v1 unchanged. Either way, freeze the gate version at the end of week 1; it does not change during the campaign.

Also compute in week 1: `fail_reason × binary label × category × camera`. If `keypoint_teleport_step` is enriched in positives relative to negatives, that is both the most plausible "glitch ⇒ theft" mechanism (fast wrist motion) *and* a warning that the gate removes real fast concealments. Report it before E1 is interpreted.

### Q2. Profile grace

Keep 16 frames and 0.32 × torso. At 12 Hz, 16 frames is 1.33 s, which covers a front→side→front turn. Taking an adult torso (shoulder-mid to hip-mid) as roughly 0.5 m, 0.32 × torso per frame is about 0.16 m per 1/12 s ≈ 1.9 m/s of anchor motion, above normal walking speed. Two shoppers standing side by side have hip centres one shoulder-width or more apart, which exceeds 0.32 × torso and is caught by `track_teleport_step` (0.45) anyway.

**What gets through if grace is too loose:** a switch between two people who *overlap in the image* (one passing behind the other, occlusion crossing). Their hip midpoints can be within 0.32 × torso at the switch frame, and a frontal re-appearance within 16 frames satisfies the recovery rule. The signal that grace does not use is **torso length continuity**: a different person usually has a different image torso length. Add logging of every grace episode (anchor step, torso-length ratio before/after, recovery frame). In the same week-1 audit, test the candidate rule "grace requires torso length within [0.75, 1.33] of the trailing median"; adopt under the same criterion as Q1. Grace never waives `track_teleport_step`, `hip_or_scale_jumps` or `overlap_stitch_teleport` (it doesn't today; keep it that way).

### Q3. Pose tensor

`poses_full.npy` + `valid_mask.npy`, with explicit per-joint validity, through **feature contract v2** (Appendix A4): per joint `(x, y, dx, dy, m, vm)` → 48 features per frame, where `m` = joint finite and frame valid, `vm` = both this and the previous frame valid for that joint. Invalid positions and velocities are set to 0 *with* their flag at 0, so "not observed" is distinguishable from "observed at the origin". This matches production chunks, which are native 12 fps grids with NaNs and a mask. `poses.npy` deletes frames and creates adjacency between frames that were not adjacent; production never does that. Production must build v2 with the same module (Appendix A4, parity test).

### Q4. Time base

**Reference:** (A) full-clip resize to 96, because it is today's recipe and B0 must exist. **Challenger, must-run:** (C) **production-path training** — native 96-frame windows at 12 fps, **no resize**, the production per-buffer gate applied to each window, and **multiple-instance labels**: each clip is a bag; positive bag → smooth-max of window logits pushed to 1; negative bag → the same pooled score pushed to 0 (which pushes the *hardest* window of every negative clip down).

**Why this is the single change that makes a window run informative:** `win_bin_full_baseline` gave every window of a theft clip the theft label, so to reach 80% *window* recall the model had to fire on walking and browsing windows inside theft clips, and it fired on the same motions in negatives (FP 11.9% vs 2.6% for model 49). MIL removes exactly that label noise: a positive clip only needs one window to fire. Evaluated in the replay unit, (A) and (C) are measured on what production does, so the comparison is no longer window-unit vs clip-unit.

Within this campaign, (A) vs (C) differs in time base + label policy together; that is inherent (MIL cannot be done on a single resized clip). If (C) wins and attribution matters, the conditional job C1 (native windows, every-window inherited label, all else equal) isolates the label policy. Clips shorter than 96 frames are one window, padded with invalid frames (m = 0) on the side production pads (owner question).

### Q5. Five variants — **do not materialize five copies**

Five fixed variants on ≈ 15,774 train parents is ≈ 94,644 rows with the original kept (15,774 × 6), all carrying the information of 15,774 independent parents; it multiplies optimizer steps per parent by 6, which is the main reason 30 epochs would be too many. Recommended instead:

- **Online augmentation:** each time a parent is drawn, apply one freshly sampled transform with probability 0.8 (original with 0.2). Over 30 parent-epochs that is ≈ 24 distinct variants per parent at zero storage, and no parent is over-represented.
- **Ops:** mirror p = 0.5 (x → 1 − x **and** swap 0↔1, 2↔3, 4↔5, 6↔7; mirror is safe for this task — concealment is not handedness-specific — but verify on 20 visual examples); rotation ±8°, uniform scale 0.9–1.1 about the sequence's mean hip midpoint, shift ±0.05; all one transform for the whole sequence, applied in **pixel-aspect space** (coordinates are x/width, y/height, so rotating in normalized space shears the skeleton on a 16:9 frame); Gaussian noise σ = 0.01 × torso per finite joint per frame, p = 0.5. Reject the variant if any finite joint leaves [0, 1] (production never produces such coordinates). **No speed op** this campaign: it changes gesture duration, which is exactly the variable E4 studies.
- **Same augmentation policy for every category.** Class and category shares are the sampler's job (Q6/Q17), not augmentation counts. Using different multipliers per category (as the old ×1.35 / ×0.85 boosts did) couples two mechanisms and makes neither interpretable.
- **The sanity, feature and time-base ablations are unaugmented.** Augmentation is its own ablation (E5).
- If the code can only materialize rows: two variants + original, uniform across categories, and count epochs in parent draws.

### Q6. Class balance

**One number: 20% positive draws per epoch** (≈ 4:1, the baseline ratio), plain binary cross-entropy, no class weights, no asymmetric loss. The natural pass-pool rate is 21.2%, so this is almost no reweighting; heavier reweighting only moves the score scale, and the operating threshold is chosen at fixed recall anyway.

The 0.50 threshold is meaningless at a store prior ≪ 1%, so it is not used. The operating threshold is the empirical score at which **validation recall = 80%** (replay unit). If a store-probability is ever displayed, shift logits by `log(π/(1−π)) − log(0.2/0.8)` with π estimated on representative store traffic; this is reporting only and does not change alarms.

### Q7. Catalog architectures

| Id | Decision | Reason |
|---|---|---|
| 49 TCN-GRU (3 layers) | **Keep — anchor** for every ablation | Best single historical model; part of the deployed pair. |
| 53 Conformer-style | **Keep — challenger** | 49+53 mean was the best historical high-recall point (84.6% recall, 2.09% FP). |
| 48 TCN-GRU (2 layers) | **Do not retrain.** Keep the deployed checkpoint frozen for step 0 | A near-copy of 49; its only value is reproducing the deployed pair. A seed ensemble of 49 tests the same "averaging" effect. |
| 50 TCN-GRU | Drop | Third GRU copy. |
| 11 dilated TCN | Conditional (C3) | Only historical value is the 11+49 AND point, which is under the floor. Screen only if 53 and ST-GCN add no diversity. |
| 5, 12, 13, 40, 41, 37, 57 | Drop | Same FP pattern as 49 in the window run; no evidence of complementary errors; GPU better spent on seeds. |

Architecture runs (≤ 10): 53 ×1 seed screen, +2 seeds if it passes; ST-GCN ×1, +2 if it passes; 11 ×1 conditional; plus the CPU baseline. All `seq_len = 96`, recipe in Q9. "Passes" = val-FPR@R80 within 1.2× of 49 under the same recipe, or adds ≥ 15% relative FP reduction when averaged with 49 on val.

Diversity versus three GRU copies: a pair is only worth its cost if its members make *different* false positives at the same recall. Measure it directly: on val, the Jaccard overlap of false-positive clips at R80. Copies of 49 are expected to overlap heavily (the historical "AND is very conservative" observation is consistent with this). Keep the 49 seed-pair as the control so that "diverse pair beats seed pair" is an actual measurement.

### Q8. New architectures (families not in §5)

| Family | Decision | Detail |
|---|---|---|
| **Small masked ST-GCN on 8 joints** | **Try now** (E6) | Graph: L/R shoulder–elbow–wrist chains, shoulder–shoulder, hip–hip, shoulder–hip same side; partitions self/inward/outward. 4 blocks (64, 64, 128, 128 channels), temporal kernel 9, temporal stride 2 in block 3, dropout 0.3, masked aggregation (normalize by valid neighbours), masked global pooling over valid (t, joint). Input `(6, 96, 8)` from v2. Tests whether explicit wrist–torso geometry separates bag/basket placement from concealment. |
| **Gradient-boosted trees on kinematic features** | **Try now — CPU, no GPU slot** | Per window: wrist-to-hip-midpoint and wrist-to-same-side-hip distance (÷ torso) min/mean/slope, time spent near hip, wrist speed percentiles, elbow angle stats, shoulder-width/torso stats, wrist validity fraction. Totally different inductive bias, interpretable, and doubles as the shortcut probe (Q13). Enters the ensemble pool only if its val-FPR@R80 ≤ 1.5× that of 49. |
| **Attention-MIL pooling head** | Later | Replace smooth-max with learned attention over window embeddings, only if E4 wins and smooth-max training is unstable. |
| **Two-stream position / velocity (late fusion)** | Later | On native windows only. As framed in the brief ("velocity after any resize") it is the wrong fix in the full-clip regime (Q4/§4); in the production-path regime the inconsistency disappears and this is a pure capacity change. |
| **Large skeleton transformers / graph-transformer hybrids** | Never on this budget | 8 joints, ≈ 15.8k train parents, two concurrent jobs; transformers were already in the weak tail. |

Room is made by dropping ten of the twelve catalog models (Q7).

### Q9. Epochs and optimization

Common recipe (proposed settings, identical for all arms unless an experiment changes them):

- AdamW, peak lr 1e-3, betas (0.9, 0.999), decoupled weight decay 0.01 on weights only (not biases/norms), batch 128, grad-norm clip 1.0, 1-epoch linear warm-up then cosine to 1e-5. Catalog dropout per architecture.
- **One epoch = one pass of N_train_parents draws** through the sampler (≈ 15.8k), whatever the augmentation; MIL draws one bag per draw (≤ 12 windows, stride 24 frames, random offset each epoch).
- Unaugmented: max 30 epochs, patience 6. Augmented: max 40, patience 8 (fresh variants keep later epochs informative).
- Evaluate every epoch on val in the replay unit (and legacy unit for full-clip arms). Early-stop and select on the **3-epoch moving average** of val-FPR@R80; ties → lower val log-loss → earlier epoch. If no epoch reaches 80% val recall, report the run as failed.
- **30 epochs is too many** when epochs are counted in materialized rows: with five variants + original, 30 "epochs" is 180 passes over each parent. Counted in parent draws, 30 is a ceiling that patience will usually cut.

### Q10. Ensembles

Ranking for "recall ≥ 75%, then minimum FP": **(1) mean of temperature-scaled logits**, (2) 2-of-3 majority (only with three individually credible members), (3) cascade (only under a latency constraint, which these model sizes do not create), (4) AND (historically under the floor: 49+53 AND 67.2%, 11+49 AND 66.4%).

**Pre-registered candidate set (val only, at most these six):**
1. 49 single (seed 1, pre-registered, not the best seed)
2. 49 seed-pair mean (seeds 1+2) — controls for the averaging effect
3. 49 + 53 mean
4. 49 + ST-GCN mean
5. 49 + 53 + ST-GCN mean
6. 2-of-3 over the members of 5

(4)–(6) exist only if ST-GCN passes its screen; the GBM may replace a member only under the Q8 criterion. Choose the lowest val-FPR@R80; ties → fewer members. Threshold policy: one ensemble threshold = the empirical score at val recall 80% (exact order statistic, not a 0.02 grid). Seeds: 1 seed to screen an architecture; 3 seeds for every ablation arm and every finalist. Seeds are for estimating variance, never for picking the luckiest model.

**Temporal persistence** is a cheap, pre-registered seventh option that needs no training: alarm only if ≥ 2 of 3 consecutive buffers exceed the threshold. A 4–8 s gesture spans several buffers at stride 24, so recall cost may be small while isolated single-buffer spikes are removed. Evaluate it on val in the replay unit; adopt only if val recall stays ≥ 80%.

### Q11. Calibration

Yes. One scalar temperature per member, fit by log-loss on real validation logits, before averaging. One parameter per model does not overfit 1,972 clips, does not change a single member's ranking, and stops the sharpest member from dominating the mean. Report the uncalibrated mean alongside. No isotonic calibration at this size. Never fit on test.

### Q12. Hard negatives

After the gate, the next FP lever is **store data, not architecture**. Arithmetic: store alarms ≈ 10% of ≈ 1,000 interactions/day ≈ 100 alarmed sessions/day, so a few days of shadow logs supply hundreds of candidates.

Two kinds of store negatives, both usable as MIL negative bags without marking any gesture:
- **Verified false-alarm sessions** (human-reviewed alarms). Trigger for E7: **≥ 300 distinct verified sessions spanning ≥ 3 cameras and ≥ 5 days.** Deduplicate overlapping buffers; at most one bag per session per epoch.
- **Random un-alarmed sessions** as weak negatives: their contamination is bounded by the theft prevalence (≪ 1%). Collect ≥ 3,000. They teach "ordinary store traffic", including walking, carts and staff, which curated data under-represents.

In E7 replace 25% of negative draws with store bags (half verified false alarms, half random). Hold out **separate store days** for evaluation; never mine from them. If ≥ 50% of verified false alarms come from one camera or one behaviour (e.g., staff restocking), fix that specifically before retraining. Logging, consent and storage of store skeletons are the owner's decision (Q20).

### Q13. Leakage — three ways to fool ourselves

1. **The deployed comparator has seen the new test.** 48/49 were trained on ≈ 80% of the curated clips of a different split; scoring them on the new val/test inflates them. Compare new models to **B0** (today's recipe retrained on the new split). Use the deployed pair only on its *own* old test split, for the step-0 replay calibration.
2. **Shortcuts that the full-clip recipe can encode: duration, padding and image position.** Resizing every clip to 96 maps duration to apparent speed; repeat-last-frame padding gives short clips a frozen tail; staged category-6 clips were filmed in planned aisles, so absolute image position and camera can predict the label. **Probe in week 1 on CPU:** a GBM on (clip duration), on (number of padded frames), and on (mean hip position, mean torso length, camera id). Any probe with validation ROC-AUC ≥ 0.70 is a shortcut; report per-feature AUC. If the position/camera probe fires and the existing `normalize` is not body-centric, schedule conditional job C4 (hip-centred, torso-scaled coordinates). Then also report FP by duration bucket (< 6 s, 6–15 s, > 15 s).
3. **Validation overuse and gate/preprocessing drift.** Choosing epoch, threshold, temperature and ensemble on the same val is acceptable only with the bounded, pre-registered search above; the test is opened once. Equally dangerous: computing the gate after NaN→0, fitting normalization statistics on all splits, or a production feature builder that differs from the trainer's. One shared module + golden parity tests (Appendix A4, A8).

Residual risk accepted by the owner: the same person/camera may appear in train and test as different actions (clip-level split is kept). Report results per camera where metadata allows.

### Q14. Operating points

Session illustration with **k = 5** decisions per interaction (assumed: ≈ 24 s interaction, 8 s buffer, 4 s stride), independent: `1 − (1 − p)^5`. Note that the deployed pair's 2.19% clip FP gives 10.5% — the same order as the observed ≈ 10% of store interactions, so k ≈ 5 is a plausible calibration (decisions are correlated, so this remains an illustration).

| Clip FP p | Session FP 1−(1−p)^5 | Per 1,000 interactions |
|---:|---:|---:|
| 2.19% (deployed, legacy unit) | 10.5% | ≈ 105 |
| 2.0% | 9.6% | ≈ 96 |
| 1.0% | 4.9% | ≈ 49 |
| 0.5% | 2.5% | ≈ 25 |
| 0.2% | 1.0% | ≈ 10 |

- **Research point:** validation recall ≥ 85%; max clip FP 2.0% (legacy unit), i.e. today's FP at higher recall; ≈ 96/1,000 sessions illustrative. Used to study the high-recall region and learning curves, never deployed.
- **Deploy-candidate point:** threshold at **validation recall 80%** so that test recall ≥ 75% with margin. Max **1.0% clip FP** (legacy unit) **and** replay clip FPR ≤ 0.5× the step-0 deployed-pair replay FPR at matched recall → ≈ 49/1,000 illustrative. This is a *promotion to shadow* gate, not a deployment certificate: reaching the ≈ 10/1,000 working budget needs ≈ 0.2% clip FP, i.e. ≈ 3 false positives on ≈ 1,555 test negatives, which the curated test cannot resolve (zero observed only bounds FP below 3/1,555 ≈ 0.19% at 95%). Store shadow decides (Section 6).
- Why 80% on val: recall SE at ≈ 417 positives and 80% is √(0.8·0.2/417) ≈ 2.0 pp; a val–test difference has SE ≈ 2.8 pp, so a 5 pp margin keeps the test point ≥ 75% with ≈ 96% probability if the model generalizes.
- **Reject the 0.01% clip target**: 0.16 expected false positives on ≈ 1,555 negatives is not measurable, and own-item pocketing that is skeleton-identical to category 6 sets a store FP floor above it.
- **Below-floor exception:** none recommended a priori. E3 decides whether more category-6 clips would lift recall (Q17).

### Q15. Mandatory ablations, and GPU waste

1. **E1 Sanity gate in training:** off vs on; model 49; legacy features; full-clip; no augmentation; 3 seeds per arm; both evaluated on the identical sanity-PASS val/test (replay and legacy units).
2. **E2 Feature contract:** v1 (legacy) vs v2; gate on; 49; no augmentation; 3 seeds (control = E1 gate-on arm).
3. **E4 Time base:** full-clip resize vs native-window MIL; gate on; winning features; 49; no augmentation; 3 seeds.

Augmentation (E5) and the category-6 learning curve (E3) are cheap and also run before any architecture work. **Waste of GPU:** multiclass; any `bin_filtered*` cell; the 4-cell × 12-model grid; fresh 48/50 copies; another every-window-labelled 8 s run; materialized 5- or 15-variant sets; hundreds of ensemble triplets; smoothing ablations this campaign; single-seed ablations.

### Q16. Falsifier — if gate on vs off shows no FP drop at fixed recall

That outcome is the expected one given the fail-rate asymmetry (Section 1, bullet 1), so it should not stall the plan. Keep the gate for train/serve parity and coverage reasons. Next hypotheses, already in the plan, in order:

- **H2 time-scale mismatch** (store FP comes from scoring 8 s buffers with a model trained on whole resized clips) → E4.
- **H3 missing store domain** (own-item pocketing, carts, staff, crowded aisles that curated data lacks) → E7.
- **H4 sub-threshold glitches** that pass the production gate and look like fast wrist motion → conditional C2, "asymmetric gate": drop failing positives, keep failing negatives in training (they teach "jump ≠ theft"); one arm, 3 seeds, compared with the E1 gate-on arm.

Also verify that production actually gates every buffer with the same function (parity test); a production gate that differs from §3.4 would make the whole question moot.

### Q17. Category mix

§3.2 is a fair description of the curated pool, not a store prior.

- **Category 6: keep 100% of unique passing clips; do not subsample.** Subsampling saves almost no GPU (epochs are counted in draws) and discards diversity. Control its weight with the sampler: positives drawn 80% from 6, 20% from 14 (natural 91% / 9%). In the train split that is ≈ 292 category-14 parents drawn about 2.3× as often as each category-6 parent per epoch (0.20/292 vs 0.80/3,046 per draw ≈ 2.6× — acceptable with augmentation on; without augmentation it is still only a few repeats per epoch).
- **What happens if category 6 is halved:** measured by **E3** (category 6 at 50% of train parents, ≈ 1,523 instead of ≈ 3,046; everything else as E1 gate-on). Decision rule at matched val-FPR: if val recall drops < 2 pp, category 6 is saturated and recording 10,000 more staged clips is not the priority (store negatives are); if it drops ≥ 5 pp, positives are data-limited and more staged clips — preferably new actors, cameras and aisles — should be recorded; in between, add conditional C6 (25% point) before deciding.
- **Negatives:** natural proportions of passing train parents. Keep staff categories 7, 10, 13 (production sees staff). Pool 8, 10, 11, 12 into one rare-negative stratum (17 passing clips; 11 has none): included, never oversampled, no per-id claims. Do not down-weight walking (0, 5): in replay, long walking tracks generate many buffers and are a large share of store traffic. **Data-driven rule** for the next run: if a negative category's val replay FPR exceeds 2× the overall val FPR, upweight that category 1.5× in the following job and log it.
- **Collect next:** real (non-staged) 2/3/4 and staff footage, and store sessions (Q12), before more staged positives — unless E3 says otherwise.

### Q18. The run list

**Must train**

| ID | Experiment | Cell | Arch | Features | Time base | Aug | Seeds | Epochs / patience |
|---|---|---|---|---|---|---|---|---|
| J1–J3 | E1 gate off = **B0** | `bin_full_s0_v1` | 49 | v1 | full-clip → 96 | off | 3 | 30 / 6 |
| J4–J6 | E1 gate on | `bin_full_s1_v1` | 49 | v1 | full-clip → 96 | off | 3 | 30 / 6 |
| J7–J9 | E2 features | `bin_full_s1_v2` | 49 | v2 | full-clip → 96 | off | 3 | 30 / 6 |
| J10–J12 | E3 learning curve | `bin_full_s1_v1_c6half` | 49 | v1 | full-clip → 96 | off | 3 | 30 / 6 |
| J13–J15 | E4 time base | `bin_win_mil_s1_vX` | 49 | winner of E2 | native windows, MIL | off | 3 | 30 / 6 |
| J16–J18 | E5 augmentation | best of E2 (full-clip) + online aug | 49 | winner of E2 | full-clip → 96 | on | 3 | 40 / 8 |
| J19 (+2) | E6 screen | final recipe | 53 | final | final | final | 1 (+2 if passes) | final |
| J20 (+2) | E6 screen | final recipe | ST-GCN | final | final | final | 1 (+2 if passes) | final |
| J21–J23 | 49 on final recipe (only if the final recipe ≠ an already-trained arm) | final | 49 | final | final | final | 3 | final |
| J24–J26 | E7 store negatives (when Q12 trigger is met) | final + store bags | 49 | final | final | final | 3 | final |

"Final recipe" = winner of E2 × winner of E4 × E5 decision. E5 is run on the full-clip arm so it can start before E4 finishes; the augmentation decision is assumed to transfer to MIL (spatial ops only). CPU, no slot: gradient-boosted kinematic baseline + shortcut probes.

**Only if the first wave is stuck or attribution is needed:** C1 native windows with inherited every-window labels (49, 1 seed); C2 asymmetric gate (49, 3 seeds); C3 dilated TCN 11 screen; C4 body-centric normalization (49, 3 seeds); C6 category-6 25% point.

**Cut:** fresh 48 (a near-copy of 49; its averaging effect is tested by the 49 seed pair) and 50 (third GRU copy).

### Q19. Binary cells

| Existing cell | Decision |
|---|---|
| `bin_full` | **Keep as the reference** (B0 = gate off; `bin_full_s1_*` = gate on). Class map changed to `full` for every cell: the four tiny categories add 17 passing negatives, are real negatives, and one map everywhere removes the inconsistency. |
| `bin_full_hardened` | **Retire as defined.** 6:1 ratio and asymmetric loss mostly move the operating point, which is chosen at fixed recall anyway; its ×1.35/×0.85 boosts belonged to the 15-variant planner and are meaningless with online augmentation; it also silently changed the class map. Its useful intent survives as E7 (store negatives, nothing else changed) and as MIL's built-in hard-window mining. |
| `bin_filtered` | **Drop.** Compact timeline is not what production scores. |
| `bin_filtered_hardened` | **Drop.** Same, plus a different class map from its sibling. |

**Missing cells, now added:** `bin_full_s0/s1` (gate ablation), `bin_full_s1_v2` (feature contract), `bin_win_mil_s1` (production-path time base), `*_storeneg` (redefined hardening).

**What a cell may not change at the same time:** the gate cell changes only training-pool eligibility (same split membership for common parents, same features, class map, sampler, update budget, seeds, val/test). The feature cell changes only the feature builder. The time-base cell changes only time base + label policy (inseparable) and keeps the clip-level training pool. The store-negative cell changes only the negative pool. No cell changes two of {gate, features, time base, augmentation, negative pool, architecture}. A combination of individually winning factors is only promoted after it is itself trained and evaluated (J21–J23).

### Q20. Anything else

**Recommendations not asked for**

- **Step 0: replay the deployed 48+49 before any training.** Score it on its own old test in (a) the legacy unit — must reproduce 81.8% recall / 2.19% FP, which validates the evaluator and preprocessing — and (b) the replay unit. Why: it calibrates the curated replay unit against the known ≈ 10% store rate. Wrong if the replay FPR is no higher than the legacy FPR, in which case the time-base problem is smaller than assumed and E4 drops in priority.
- **Report false alarms per negative track-minute** (replay unit, after the production cooldown/dedup). Session FP ≈ 1 − exp(−λ·L) with λ = false alarms per minute and L = interaction length in minutes; for 1% at L = 0.5 min, λ ≤ 0.02/min. Why: it transfers to the store without assuming independent decisions. Wrong if store session FP does not track λ·L within a factor of 2 once shadow data exist.
- **One shared feature/gate module for trainer and production C3, with golden tests** on saved live buffers (timestamps, masks, velocities, scores bit-for-bit within tolerance). Wrong if the parity test passes and replay-vs-store still diverge — then the gap is domain, not code.
- **Temporal persistence (2 of 3 buffers)** as a pre-registered post-processing candidate (Q10). Wrong if it costs > 2 pp val recall for < 20% relative FP reduction.

**Owner questions that change the recipe**

- Production stride, cooldown and alarm de-duplication, and how a track shorter than 96 frames is scored (padding side, or not scored). These define the replay unit and the session translation.
- Is the production gate per buffer exactly §3.4 (same code)? If not, Q1 rule 3 must land first.
- Are production skeleton buffers logged, and may they be used for training/evaluation? This decides whether E7 and the store acceptance happen in this campaign.
- Can the owner stage ≈ 100 thefts **in the live store** across cameras? This is the only clean store-recall measurement.
- Which metadata gives the true frame rate (and is pixel width/height available for aspect-correct rotation)?

**Not worth time now:** multiclass; filtered-pose cells; catalog-wide sweeps; triplet searches; the 15-variant planner; smoothing; chasing the 3-clip gap between 19,714 and 19,717 beyond logging it in the manifest; asymmetric/focal losses; fresh 48/50.

### Q21. Skeleton smoothing — **no, not in this campaign**

Leave the jitter that survives the raw gate in the loss: production buffers contain it, the model must tolerate it, and the noise augmentation (σ = 0.01 × torso) already exercises it. Reasons: no live Stage-1 smoother exists (train/serve mismatch); a low-pass attenuates the fast 3–5-frame wrist motions this model exists to catch; smoothing before the gate can hide a teleport; smoothing synthetic variants would partially undo the noise augmentation that was just added.

If it is ever tested (a later campaign, after production can run it): raw → gate on raw → **Method A median window 3, no stabilization** → features; identical in train, val, test and production; smoothing applied to the parent before augmentation so injected noise is not smoothed away; evaluated as a single-factor arm in the replay unit.

---

## 3. Campaign you would actually run

**Fixed for every job**

| Item | Setting |
|---|---|
| Label | positive = 6 or 14; all other folders negative; class map `full` |
| Pose source | `poses_full.npy` + `valid_mask.npy`; 12 fps verified/resampled before the gate |
| Gate | §3.4 v1 (or v1.1 if adopted in week 1), raw NaN arrays; clip-level for training eligibility; per-buffer in replay and production |
| Split | **80/10/10 by clip UID over all 23,737 quality-OK candidates**, stratified by category × sanity pass/fail; rare stratum {8, 10, 11, 12}; manifest hashed and frozen in week 1 |
| Val/test | real clips only; primary = sanity-PASS subset (≈ 1,972 each); secondary = all clips with per-buffer production gate (end-to-end coverage) |
| Sampler | 20% positive draws; positives 80% cat 6 / 20% cat 14; negatives natural |
| Optimizer | Q9 |
| `seq_len` | 96 for all |
| Selection | val-FPR@R80 (replay unit, 3-point average), 3-epoch moving average; threshold at val recall 80% |
| Evaluation units | replay (primary) + legacy (full-clip arms, for history) |

**Run order:** P0 (CPU) → E1 → E2 ∥ E3 → E4 ∥ E5 → E6 (+ J21–J23) → E7 (if store data) → ensemble selection on val → freeze → one test readout → store shadow. Job IDs as in Q18.

**Do-not-run list**

- Multiclass cells (`mc_*`), `merge_rare`.
- `bin_filtered`, `bin_filtered_hardened`, `bin_full_hardened` as currently defined.
- Architectures 5, 11 (unless C3), 12, 13, 37, 40, 41, 50, 57; fresh 48; large transformers/graph-transformers.
- Materialized 5- or 15-variant sets; speed augmentation; augmentation inside E1/E2/E3/E4; per-category augmentation multipliers.
- Every-window-labelled native windows as a main arm (only C1, for attribution).
- Smoothing of any kind; asymmetric/focal loss; 6:1 ratio.
- AND ensembles below the floor; open-ended triplet or threshold searches; any threshold or temperature fitted on test.

---

## 4. What you would change relative to today

| Component | Change and reason |
|---|---|
| Sanity (§3.4) | Wire it into the trainer, unchanged numerically, on raw 12 fps NaN arrays; same function per buffer in production; reproduce preflight counts exactly; re-check variants as an assertion. Optional v1.1 robust torso scale only if the week-1 audit criterion is met. |
| Smoothing (§7) | Off. Fast gestures and train/serve parity come first. |
| Pose source | Full grid + mask + per-joint validity (v2). Compact poses dropped. |
| Velocity | Keep it on the native 12 fps grid (units match production), flag it across gaps, pad with invalid frames instead of repeating the last frame. Do not compute it after the resize. |
| Time base | Add the production-path MIL arm; keep full-clip resize as reference; choose by replay unit. |
| Evaluation unit | Replay unit (production buffers, per-buffer gate, any-buffer alarm) is primary; legacy unit kept for history. |
| Checkpoint metric | Validation accuracy → val-FPR@R80, smoothed over epochs. |
| Threshold protocol | Exact order-statistic threshold at val recall 80%; frozen before the single test readout. |
| Ensemble rule | Mean of temperature-scaled logits over ≤ 6 pre-registered candidates; seed-pair control; optional 2-of-3 temporal persistence. |
| Class balance | 20% positive draws, plain BCE, no asymmetric loss. |
| Category 6 | Keep all unique clips; 80% of positive draws; E3 measures the value of more staged clips. |
| Augmentation | Online similarity + mirror + low noise; uniform across categories; off in ablations. |
| Hardening | Redefined as store negatives (E7) only. |
| Split | Pinned 80/10/10 over all candidates, stratified by category × gate outcome. |
| Baseline | B0 = today's recipe retrained on the new split, not the deployed checkpoints. |

---

## 5. Execution plan (≈ 6 weeks, one GPU, two concurrent jobs)

Runtime has not been benchmarked. If J1 takes more than ≈ 12 h wall-clock, reduce E2, E3 and E5 to 2 seeds; E1 always keeps 3.

| Week | Size | Work | Exit / decision |
|---|---|---|---|
| 1 | **M** (CPU) | P0.1 fps audit/resample · P0.2 gate re-implementation (reproduce preflight exactly) · P0.3 fail-reason × label × category × camera table, v1.1 torso-scale and grace audits · P0.4 split manifest · P0.5 replay evaluator + step 0 (deployed pair: legacy unit must reproduce 81.8% / 2.19%) · P0.6 shortcut probes + GBM baseline · start store logging if allowed | Gate version frozen; manifest hashed; evaluator validated |
| 2 | **M** | E1: J1–J6 | Report gate effect with paired CI; continue regardless (Q16) |
| 3 | **M** | E2 (J7–J9) ∥ E3 (J10–J12) | Feature winner; category-6 data decision |
| 4 | **M** | E4 (J13–J15) ∥ E5 (J16–J18) | Time-base winner; augmentation decision → final recipe |
| 5 | **L** | E6 screens J19, J20; 49 on final recipe J21–J23 if needed; +2 seeds for passing challengers | Candidate pool |
| 6 | **M** | E7 (J24–J26) if Q12 trigger met · ensemble/temperature/threshold selection on val · freeze · **one** test readout · start store shadow | Frozen candidate. If E7 data arrive late, freeze without it rather than delaying the readout indefinitely; the test readout may slip one week, the protocol may not. |

**Stop metric: val-FPR@R80 (replay unit, 3-seed mean) relative to B0.** If after E1–E5 no recipe change lowers it by ≥ 25% relative to B0, stop architecture work (skip E6) and move the remaining budget to store negatives (E7) and data collection. If no arm reaches 80% validation recall at all, stop promotion and use E3 to decide between more positives and a label audit.

---

## 6. Acceptance

**A. Sanity hypothesis (E1).** Per seed, compare gate-off vs gate-on on the identical PASS test at each model's val-chosen threshold, and descriptively at exactly matched test recall (80%, ROC interpolation — never used for deployment). Report per arm: recall, FPR, precision, TP/FP/FN/TN, support, both units. Statistic: mean FPR difference over 3 seeds with a paired bootstrap over test clips (same resample for both arms). **"Gate reduces FP"** only if the 95% interval excludes 0; otherwise "no detectable effect". Also report clips removed by the gate per category and reason, and end-to-end recall on all test clips including per-buffer gate abstentions. Coverage illustration: 4,173/4,593 ≈ 90.9% of positives pass at clip level; if every failing positive were missed, 82.6% recall among passing positives would be needed for 75% overall — per-buffer gating should recover part of that, which the secondary test set measures.

**B. Curated promotion gate (frozen candidate, one test readout).**
- Test recall ≥ 75% at the val-chosen threshold (val recall target 80%), reported with 95% CI; category-6 and category-14 recall as diagnostics (category 14 has ≈ 36 test positives, CI ≈ ±13 pp).
- Legacy-unit clip FPR ≤ 1.0% and replay-unit clip FPR ≤ 0.5× the step-0 deployed-pair replay FPR at matched recall.
- Better than B0 on val-FPR@R80 and on test FPR at the locked threshold.
- Session illustration (Q14 table, k = 5) and false alarms per negative track-minute.

**C. Store acceptance (deployment).** Shadow mode on held-out store days with the frozen stride, gate, cooldown and session definition.
- False sessions ≤ 10 per 1,000 legitimate interactions with a one-sided 95% upper bound ≤ 1.0%: if the true rate is ≈ 0.6%, this needs ≈ 1,000 interactions under independence; plan ≈ 2,000 (≈ 2 store days) because days cluster.
- Theft recall ≥ 75% on ≈ 100 thefts staged in the live store across cameras: observed ≥ 82/100 gives a one-sided 95% lower bound ≈ 75.7%.
- Milestone before that: false sessions ≤ 50/1,000 (half of today's ≈ 100).
- A failed locked test closes the campaign; a revised model needs a fresh readout.

---

## 7. Risks and assumptions

- **The gate hypothesis may be largely false at clip level** (fail-rate asymmetry). The plan does not depend on it; the gate stays for parity.
- **Replay on curated clips is still not the store:** curated negatives are single-person, cut around actions and partly staged. It is a better proxy than the legacy unit, but only shadow data certify.
- **MIL may be unstable or lose recall** on very short positives (single padded window). Mitigation: smooth-max pooling; fall back to the full-clip reference if E4 loses on val.
- **Velocity units:** keeping native-grid velocity in the full-clip arm means velocity and subsampled positions are not mutually consistent; the model receives both channels, and the inconsistency disappears in the MIL arm.
- **Shortcuts (duration, padding, position/camera)** could inflate every curated number; the week-1 probes are the guard.
- **Label ceiling:** own-item concealment in category 6 and bag placements in 3 vs 14 are indistinguishable in XY skeletons; the store FP floor this creates is unknown and may make ≤ 10/1,000 unattainable for Stage-1 alone.
- **Small held-out supports:** ≈ 417 positives and ≈ 1,555 negatives per held-out split; differences below ≈ 25% relative FP or ≈ 3 pp recall are within noise for a single seed.
- **Count gap:** summary 19,717 vs category sum 19,714; plan with the reported totals, log the three UIDs in the manifest, do not manufacture rows.
- **Split ratio:** 80/10/10 over all candidates is chosen; 75/12.5/12.5 would shrink recall SE only from ≈ 2.0 to ≈ 1.75 pp.
- **Settings are proposals** (seeds, patience, quotas, triggers, thresholds of the audits). Derived numbers are arithmetic on brief counts. No new training or store result has been measured.

---

## 8. Appendix — implementation spec for the development agent

### A1. Frame rate (P0.1)
- For each clip: `fps_est = T / (t_end − t_start)` from `meta.json`. Flag if |fps_est − 12| / 12 > 5%.
- Flagged clips: resample to 12 fps on timestamps: linear interpolation per joint only between finite samples ≤ 1 source frame apart; otherwise NaN; recompute `valid_mask`. Unknown-rate clips: quarantine (exclude), list them.
- Gate thresholds are per frame and are applied **after** this step. Log counts of resampled/quarantined clips; if any, the preflight counts change and must be recomputed and reported (not guessed).

### A2. Sanity gate (P0.2–P0.3)
- One module `pose_sanity.py`: `check(poses_xy_nan: (T,8,2), version="v1") -> (passed: bool, reason: str, diagnostics: dict)`. Used by the trainer (clip level), the replay evaluator and production (per 96-frame buffer).
- Golden test: running it over the quality-OK candidates must give 19,717 / 4,020 and per-reason 2,585 / 793 / 618 / 15 / 9.
- Diagnostics to log: per-rule max ratios, grace episodes (anchor step, torso ratio, recovery frames).
- Reports: `fail_reason × label × category × camera` CSV; v1.1 (robust torso scale = max(current, median of trailing 12 frames)) and grace torso-continuity candidates: list of flipped clips + 50-clip review sheet. Adoption criterion in Q1/Q2.

### A3. Split manifest (P0.4)
- Units: clip UID over all 23,737 quality-OK candidates. Strata: category (rare stratum {8,10,11,12}) × gate pass/fail. Ratios 80/10/10, fixed seed.
- Output `split_manifest_v1.json`: uid, category, binary label, gate pass, fail reason, split, duration, fps, camera/video_source; plus SHA-256 of the file. Every job logs this hash.
- Checks: no UID in two splits; exact-duplicate array hashes across splits reported; per-split per-category counts reported (zeros allowed).

### A4. Feature builders (shared with production)
- `features.py`, `build(poses_nan, valid_mask, contract="v1"|"v2", time_base="full"|"window")`.
- **v1 (legacy, = today's production):** masked frames → NaN; NaN→0; existing `normalize`; `add_velocity` on the native grid (first-frame difference); `temporal_resize` to 96 (linspace subsample; repeat-last pad); flatten to (96, 32).
- **v2:** on the native grid: `m[t,j]` = finite and frame valid; `normalize` (unchanged); positions of invalid joints set to 0; `dx,dy[t,j] = p[t,j] − p[t−1,j]` if `m[t,j] & m[t−1,j]` else 0, with `vm[t,j]` accordingly (vm = 0 at t = 0). Full-clip: subsample indices by linspace (same as v1) applied to all six channels; short clips padded with frames of all-zero values and m = vm = 0 (pad side = production's). Windows: no resize. Output (96, 8, 6) → flatten (96, 48) for TCN/GRU/conformer, (6, 96, 8) for ST-GCN.
- Golden parity test: saved live buffers → production path vs trainer path, identical tensors within 1e-6.

### A5. Sampler
- Epoch = N_train_parents draws. Draw class (positive with p = 0.20), then category (positives: 6 with 0.8, 14 with 0.2; negatives: proportional to train-parent counts), then a parent uniformly without replacement within the epoch where possible.
- E3: category-6 parent pool subsampled to 50% with a fixed seed (stratified by camera if available); sampler shares unchanged.
- E7: negatives: 25% store bags (half verified false alarms, half random sessions), 75% curated as above.
- Log realized per-category draw counts per epoch.

### A6. Augmentation (E5 onward)
- Online, per draw, p = 0.8: mirror (p 0.5, x→1−x + swap 0↔1, 2↔3, 4↔5, 6↔7); rotation U(−8°, 8°), scale U(0.9, 1.1) about mean hip midpoint, shift U(−0.05, 0.05)², applied in pixel-aspect space (x·W/H), one transform per sequence; noise N(0, (0.01·torso)²) per finite joint per frame with p 0.5. NaNs preserved.
- Reject if any finite joint ∉ [0,1] → use original. Re-run gate: failure after similarity-only ops → raise (bug); after noise → use original, count it.
- Log acceptance rate by op and category.

### A7. Trainers
- Full-clip: one tensor per parent (v1 or v2), BCE on clip logit.
- MIL: windows of 96 frames, stride 24, random offset ∈ [0, 23] per epoch, ≤ 12 windows per bag (random subset if more); drop windows failing the per-buffer gate (drop the bag if empty); clip logit = (1/r)·log(mean(exp(r·z_i))) with r = 5; BCE on clip logit. Same backbone as the full-clip arm.
- Optimizer, epochs, patience, selection: Q9. Save per-epoch val curves (replay and legacy) and the selected checkpoint.

### A8. Evaluators and statistics
- **Legacy unit:** one score per clip after v1/v2 full-clip build.
- **Replay unit:** for each clip, native 96-frame buffers at the production stride (default 24 frames if the owner has not answered), per-buffer gate (failed buffer = no score), production feature path, clip score = max buffer score (or 2-of-3 persistence when that candidate is evaluated). Clips < 96 frames → one padded buffer.
- Metrics at a given threshold: recall, FPR, precision, TP/FP/FN/TN, support, by category, by camera, by duration bucket; false alarms per negative track-minute (with production cooldown if known).
- Threshold: exact order statistic at val recall 80% (and 78%, 82% for the averaged selection metric).
- Paired bootstrap (2,000 resamples of test clips, identical for both arms; average the per-seed differences) for every ablation comparison.
- Step 0: deployed 48+49 (v1, mean, 0.50) on its old test: legacy unit must reproduce 81.8% / 2.19% (461/1,918 support); then replay unit.

### A9. Calibration and ensembles
- Per member: temperature T > 0 fitted by log-loss on val logits (L-BFGS on log T). Ensemble = mean of z/T. Candidates exactly as in Q10. Selection on val only; freeze members, temperatures, threshold, persistence rule and session aggregation before opening test.

### A10. Per-job report (JSON)
`job_id, experiment, cell, arch, seed, features, time_base, aug, gate_version, manifest_hash, sampler_config, epochs_run, selected_epoch, val_curves, val_threshold, val_metrics{replay, legacy}, temperature, realized_draw_counts, aug_acceptance, wall_clock`. Test metrics are written only by the single final readout script, which refuses to run twice for the same frozen candidate.

### A11. Store pipeline (if logging is allowed)
- Log per track: 96-frame buffers (raw NaN xy + mask), scores, gate results, camera, timestamp, session id, alarm/cooldown events.
- Review queue for alarms (verified false alarm / theft / ambiguous ownership — ambiguous never used as a negative). Random un-alarmed sessions sampled daily as weak negatives.
- Separate evaluation days chosen in advance; never mined.
