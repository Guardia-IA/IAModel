# Kanvis Stage-1: Sanity-Filtered Binary Training Campaign

## 1. Executive summary

* **Gate all real and synthetic clips with the §3.4 sanity spec as-is.** The 9.2% fail rate on category 6 and 16.94% overall fail rate (19,717 usable clips) are healthy; do not relax thresholds before measuring the sanity-on vs. sanity-off ablation.
* **Train one canonical binary cell (`bin_full_sanity`) on `poses_full.npy` + `valid_mask.npy`.** Drop `bin_filtered` and `bin_filtered_hardened` permanently due to timeline warping against the 96-frame production buffer.
* **Fix the velocity bug immediately.** Compute `add_velocity` *after* `temporal_resize` to 96 frames (not before), and pass `valid_mask` into the model so NaN-to-0 padding is distinguishable from real coordinates.
* **Do not wire the HAR_v2 skeleton smoother (§7) into this campaign.** It introduces a production train/serve mismatch, risks attenuating fast concealment gestures, and confounds the sanity ablation.
* **Pin the clip-level split to 75 / 12.5 / 12.5** across all runs (matching the $N=19,717$ heuristic) and pool tiny categories (8, 10, 11, 12) into an `other_negative` stratum for stratification only; keep them as binary negatives.
* **Run the sanity ablation unaugmented first.** Mixing $5\times$ augmentation into the first sanity run confounds data-cleaning gains with regularization gains.
* **Replace uniform $5\times$ augmentation with class-aware augmentation ($2\times$ for Cat 0, 5, 6; $5\times$ for Cat 14 and hard negatives 1, 2, 3, 4, 7, 9, 13)**, re-checking sanity on every generated variant.
* **Keep 100% of category 6 real clips** (do not subsample it); control the training batch positive share to $\approx 15\%$ via weighted sampling and class-aware augmentation.
* **Prune the 12-model catalog to 4 diverse architectures + 1 new graph model:** keep `49` (TCN-GRU), `53` (Conformer), `11` (Dilated TCN), `57` (MS-TCN), and add a lightweight **8-joint ST-GCN**. Drop redundant TCN-GRU copies (`48`, `50`) and weaker TCN/LSTM variants.
* **Replace validation accuracy with validation FP rate at fixed 78% recall** for checkpoint selection and early stopping; apply temperature scaling on validation logits before ensembling.
* **Ensemble diverse families (`49 + 53 + ST-GCN`) using Calibrated Mean**, not AND. AND rules push recall below the 75% floor.
* **Expected direction:** Sanity filtering + velocity fix + diverse calibrated ensembling should hold **$\ge 75\%$ recall** while cutting curated-clip FP from **2.19%** (current `48+49` mean) toward **$\le 1.0\text{--}1.5\%$**, moving correlated store session FP down from $\sim 10\%$ toward $\sim 2\text{--}5\%$ (with real store hard-negative mining required to reach $\le 1\%$).

---

## 2. Answers to Q1–Q21

### Q1. Sanity specification
**Accept §3.4 as-is** for the next campaign. A 9.2% fail rate on category 6 (3,808 passing) and 9.0% on category 14 (365 passing) leaves 4,173 usable positives—more than enough to train without relaxing the gate. Relaxing thresholds now risks re-introducing the exact tracking glitches that teach "teleport $\Rightarrow$ theft."

**Re-check every synthetic variant after augmentation.** A parent clip passing sanity does not guarantee that rotation, speed-warping, or additive Gaussian noise stays below the $0.38 \times \text{torso}$ keypoint-step or $0.45 \times \text{torso}$ anchor-step thresholds. Drop any variant that fails; never repair it.

### Q2. Profile grace
At 12 Hz, **16 frames (1.33 s)** recovery and **$\le 0.32 \times \text{torso}$** anchor step are sensible. A shopper turning sideways to reach a shelf and turning back typically completes the rotation in 0.8–1.5 s while their hip center stays anchored.

**Track switch risk:** If two shoppers pass closely in a narrow aisle and the tracker swaps IDs to a second person standing within $0.32 \times \text{torso}$ who happens to face the camera within 16 frames, grace will waive the swap. This is an acceptable residual risk compared to dropping legitimate profile-reach thefts.

### Q3. Pose tensor
Use **`poses_full.npy` + `valid_mask.npy`** passed explicitly into the network as a binary validity channel (making input `(T, 8, 5)` = `x, y, dx, dy, valid_mask`, or per-joint finite mask if available).

`poses_full.npy` preserves the real video time grid and matches the 96-frame production buffer. Passing `valid_mask` fixes the current defect where `NaN -> 0` teleports missing joints to the top-left image corner `(0, 0)` without telling the network the frame is empty. Drop `poses.npy` (`filtered`); deleting low-confidence frames warps time and creates a permanent train/serve mismatch.

### Q4. Time base
Keep **(A) full-clip resample to 96 frames** for this campaign, with two mandatory fixes:
1. Resample any non-12 fps clip to 12 fps *before* sanity checking (since §3.4 thresholds are per-frame, not per-second).
2. Compute `add_velocity` (`dx, dy`) **after** `temporal_resize` to 96 frames so position and velocity are physically consistent on the 96-frame tensor.

**Why not (B) native 8 s windows right now:** The prior `win_bin_full_baseline` run suffered $4\text{--}5\times$ higher FP at matched recall because clip-level labels assign "robbery" to every 8 s window inside a 20 s category-6 clip, even windows where the shopper is just walking.

**Single change to make a future window run informative:** Train with **Multiple Instance Learning (MIL) / top-$k$ window pooling** under a clip-level loss (only the highest-scoring window in a positive clip is pushed to 1, while all windows in a negative clip are pushed to 0), rather than hard-labeling every 8 s slice as positive. Run that only *after* sanity is validated on full clips.

### Q5. Five variants
Uniform $5\times$ augmentation is **too much for easy/dominant classes and confounds the sanity ablation**.
* **Sanity ablation:** Run **0 variants (unaugmented)** for sanity-on vs. sanity-off.
* **Main campaign:** Use **class-aware augmentation** (keeping the original clip):
  * **Cat 0, 5, 6:** 2 variants per clip ($3\times$ total).
  * **Cat 14 and hard/scarce negatives (1, 2, 3, 4, 7, 9, 13):** 5 variants per clip ($6\times$ total).
* **Allowed ops:** Horizontal mirror (**safe**, provided left/right joint indices `(0 <-> 1, 2 <-> 3, 4 <-> 5, 6 <-> 7)` are swapped properly), small rotation ($\pm 8^\circ$), scale (0.90–1.10), shift ($\pm 0.05$), mild speed warp ($0.85\text{--}1.15\times$), and low-amplitude Gaussian noise ($\sigma \le 0.01 \times \text{torso}$). Reject any op that trips §3.4 on re-check.

### Q6. Class balance
Keep the natural real-clip pool (21.2% positive) intact—do not discard real data—but **target a $\sim 15\%$ positive share per training batch** ($\sim 5.7:1$ negative-to-positive) via the class-aware augmentation above and weighted batch sampling.

**Preventing a meaningless 0.50 threshold:** Never deploy at 0.50. Because the store prior is $\ll 1\%$, treat model outputs as ranking scores, calibrate logits via temperature scaling on validation, and select the operating threshold on the validation PR/ROC curve to minimize FP rate subject to $\text{Recall} \ge 75\%$.

### Q7. Architectures already in the catalog
Prune the 12-model shortlist to **4 diverse families** (`seq_len=96`, max 18 epochs augmented / 25 unaugmented, early-stop patience 5):

| Keep | Drop | Reason |
|------|------|--------|
| **49** (TCN-GRU, 3-layer) | 48, 50 | Strongest recurrent baseline; 48 and 50 are correlated TCN-GRU copies that waste GPU and hurt ensemble diversity. |
| **53** (Conformer) | 37 (Joint Attention) | Proven complementary partner to 49 (49+53 mean hit 84.6% recall at 2.09% FP); 37 is superseded by ST-GCN. |
| **11** (Dilated TCN) | 5, 12, 13 | Captures multi-scale receptive fields cleanly without recurrence; 5/12/13 are redundant TCN variants. |
| **57** (MS-TCN) | 40, 41 (TCN-LSTM) | Multi-stage temporal refinement is structurally distinct from GRU/Conformer; TCN-LSTM overlaps heavily with 49. |

### Q8. New architectures
Drop 8 of the 12 catalog models (per Q7) to make room for:
1. **Lightweight 8-Joint ST-GCN (Spatial-Temporal Graph Convolution)** — **Try now (Wave 1).** Explicitly models the anatomical adjacency matrix (shoulders–elbows–wrists–hips) instead of flattening 8 joints into an unstructured vector.
2. **Two-Stream TCN-GRU (Position + Post-Resize Velocity)** — **Try now (Wave 1, as an upgrade to `49`).** Separates static posture from motion dynamics after fixing the velocity-before-resize bug.
3. **1D ConvNeXt-Tiny** — **Try later (Wave 2).** Modern depthwise-separable temporal backbone; good fallback if Conformer overfits.
4. **Relative-Position Skeleton Transformer** — **Try later (Wave 2).** Useful only if global long-range attention outperforms `53`.
5. **Large Graph Transformers (e.g., CTR-GCN / SkateFormer)** — **Never.** Over-parameterized for 8 upper-body joints on $\sim 15\text{k}$ clips; high overfitting risk and poor GPU ROI.

### Q9. Epochs and optimization
* **Optimizer:** AdamW, initial lr `1e-3`, **Cosine Annealing** schedule (2-epoch linear warmup, min lr `1e-5`), weight decay `1e-2`, gradient clipping `1.0`.
* **Epoch budget:** **25 epochs** for unaugmented ablations; **18 epochs** for augmented runs ($3\text{--}6\times$ variants yield $\sim 60\text{k--}70\text{k}$ training rows, where 30 epochs causes severe overfitting on repeated parent clips).
* **Early stopping:** Patience 5 on **validation FP rate at fixed 78% recall** (never validation accuracy).

### Q10. Ensembles
**Diverse members** outperform correlated copies. Correlated TCN-GRU pairs (`48+49`) share the same failure modes on look-alike shopping gestures; mixing recurrent (`49`), attention (`53`), and graph (`ST-GCN`) cancels uncorrelated false alarms.

* **Rule ranking for "$\text{Recall} \ge 75\%$, then min FP":**
  1. **Calibrated Mean (Best):** Smooths variance and cuts FP without collapsing recall.
  2. **2-of-3 Majority:** Viable if all three members individually sit $\ge 80\%$ recall, but harder to tune smoothly.
  3. **Cascade:** Useful for latency, not needed for 3 small models on $96 \times 8$ tensors.
  4. **AND (Worst for this floor):** Drives recall below 75% (e.g., `49+53` AND fell to 67.2% recall).
* **Default triplet:** `49 (TCN-GRU) + 53 (Conformer) + ST-GCN`, combined via **Calibrated Mean**.
* **Threshold policy:** Sweep a single ensemble threshold on calibrated validation probabilities (0.50–0.98, step 0.01) to pick the lowest FP rate with **Val Recall $\ge 78\%$** (providing a 3-point safety margin above the 75% floor).
* **Seeds:** **1 seed** during Wave 1 screening; **3 seeds** only for the final 3 ensemble members once architecture choices are locked.

### Q11. Calibration
**Yes.** Fit a single scalar temperature $T$ per model on validation logits (minimizing NLL) before averaging probabilities. Conformer, TCN-GRU, and ST-GCN produce differently sharpened probability distributions; uncalibrated averaging lets the most overconfident model dominate the ensemble.

### Q12. Hard negatives
**Mining store false alarms is the next major FP lever** after sanity filtering. Sanity removes tracking-glitch FPs, but it cannot teach the model to distinguish "puts own phone in pocket" or "puts item in personal tote" from theft using 2D skeletons alone.

**Volume needed to change the plan:** **500–1,000 curated real-store false-alarm clips** (passing sanity) injected into the negative training pool will move session FP more than any architecture change.

### Q13. Leakage
1. **Same person / same camera across splits:** Because clips are split by `clip_uid` rather than `video_source`, a shopper walking (Cat 0) in train and concealing (Cat 6) in test lets the model memorize camera perspective, body proportions, or background scale.
2. **Threshold & ensemble overfitting on validation:** Sweeping hundreds of triplet combinations and per-model thresholds on $\sim 1,900$ validation negatives overfits the operating point, causing test FP to jump. Cap the ensemble search to $\le 5$ pre-registered triplets.
3. **Duration leakage via full-clip resampling:** If staged category-6 clips are systematically shorter (e.g., 4–6 s) than browsing clips (15–20 s), `temporal_resize` to 96 frames encodes clip duration as apparent motion speed.

### Q14. Operating points
Assuming $k = 5$ overlapping 8 s decisions per store interaction (e.g., a 24 s interaction at 4 s stride), the independent upper bound is $1 - (1 - p)^5$ (actual correlated session FP will be lower, roughly $2\text{--}3 \times p$).

| Point | Recall Floor | Max Curated Clip FP ($p$) | Session Upper Bound ($k=5$) | Expected Correlated Session FP |
|-------|-------------|---------------------------|-----------------------------|-------------------------------|
| **Research target** | **$\ge 80\%$** | **$\le 1.5\%$** | 7.3% | $\sim 3.0\text{--}4.5\%$ |
| **Deploy target** | **$\ge 75\%$** | **$\le 1.0\%$** | 4.9% | $\sim 2.0\text{--}3.0\%$ |

**Reject the old 0.01% clip-FP target.** On a $\sim 1,943$-negative test set, 0.01% is 0.19 clips (statistically unmeasurable) and sits well below the irreducible label-noise floor (own phone / own item concealments in Cat 6).

### Q15. Ablations
**Three mandatory ablations (all on `49` TCN-GRU, 1 seed, pinned split):**
1. **Sanity ON vs. Sanity OFF** (unaugmented, same frozen sanity-passing test set) — falsifies the core hypothesis.
2. **Post-resize velocity + `valid_mask` channel vs. legacy pre-resize velocity + NaN-to-0** — verifies the preprocessing fix.
3. **Class-aware augmentation vs. unaugmented** — confirms augmentation improves FP at $\ge 75\%$ recall rather than adding noise.

**Waste of GPU:** Running `bin_filtered*`, running multiclass, or sweeping $12 \text{ architectures} \times 4 \text{ cells}$.

### Q16. Falsifier
If **Sanity ON vs. Sanity OFF** shows no FP drop at fixed 75–80% recall on the frozen test set, the next hypothesis is that **store false alarms are driven by visually plausible human look-alikes (Cat 2, 3, 4, own-phone gestures) and duration/window mismatch**, not tracking glitches. Action: pivot immediately to mining 500–1,000 real-store FP clips and running the MIL 8 s window experiment (Q4).

### Q17. Category mix
§3.2 is a reasonable curated pool, but **category 6 (19.3% of all clips, 91% of positives)** is over-represented relative to category 14 (1.9%) and look-alike negatives (2, 3, 4).
* **Do not subsample category 6 in half.** Cutting Cat 6 by 50% throws away $\sim 1,900$ real concealment trajectories and will directly degrade robbery recall on rare angles/gestures.
* **Concrete sampling recipe:** Keep 100% of real clips across all categories 0–14. Apply **$2\times$ augmentation** to Cat 0, 5, 6 and **$5\times$ augmentation** to Cat 14 and hard negatives (1, 2, 3, 4, 7, 9, 13). Use a weighted sampler targeting **15% positive per batch** (with Cat 14 upsampled to $\sim 25\%$ of positive batch slots, and Cat 2/3/4 upsampled to $\sim 45\%$ of negative batch slots).

### Q18. The run list
**Must train (Wave 1):**
* `bin_full_nosanity` | `49` (TCN-GRU) | 0 aug | 25 ep | 1 seed *(Sanity falsifier)*
* `bin_full_sanity` | `49` (TCN-GRU) | 0 aug | 25 ep | 1 seed *(Sanity baseline)*
* `bin_full_sanity` | `49` (TCN-GRU, fixed vel + mask) | 0 aug | 25 ep | 1 seed *(Preprocess ablation)*
* `bin_full_sanity` | `49` (Two-Stream TCN-GRU) | class-aware aug | 18 ep | 3 seeds
* `bin_full_sanity` | `53` (Conformer) | class-aware aug | 18 ep | 3 seeds
* `bin_full_sanity` | `ST-GCN` (8-joint) | class-aware aug | 18 ep | 3 seeds
* `bin_full_sanity` | `11` (Dilated TCN) | class-aware aug | 18 ep | 1 seed
* `bin_full_sanity` | `57` (MS-TCN) | class-aware aug | 18 ep | 1 seed

**Only if Wave 1 is stuck (Wave 2 — fails to beat 1.5% clip FP at $\ge 75\%$ recall):**
* `bin_full_sanity_hardened` | Top-2 models from Wave 1 | Asymmetric Loss + hard-negative mining | 18 ep | 1 seed
* `bin_full_sanity` | `1D ConvNeXt-Tiny` | class-aware aug | 18 ep | 1 seed

*Copies `48` and `50` are cut; `49` is the sole TCN-GRU representative.*

### Q19. Binary cells
* **`bin_full` $\to$ Replace with `bin_full_sanity`:** Canonical cell. `poses_full.npy` + `valid_mask`, all categories 0–14 kept (8/10/11/12 pooled for stratification), §3.4 sanity ON.
* **`bin_full_hardened` $\to$ Fix & rename to `bin_full_sanity_hardened`:** Must use the **exact same category set and sanity gate** as `bin_full_sanity`. Only allowed to change loss (Asymmetric/Focal) and hard-negative mining. Run in Wave 2 only if needed.
* **`bin_filtered` & `bin_filtered_hardened` $\to$ Drop.** Timeline mismatch with production 96-frame buffers.
* **Missing cell added:** `bin_full_nosanity` (identical to `bin_full_sanity`, except sanity OFF, unaugmented) solely for the Q15 ablation. No cell may change sanity, pose source, category drops, and augmentation simultaneously.

### Q20. Anything else
**Recommendations the brief did not ask for:**
* **Log clip duration alongside test FP/FN errors.** *Why:* Quantifies whether full-clip resampling is leaking duration into the score. *Falsifier:* Error rates are uniform across short ($< 6\text{ s}$) and long ($> 15\text{ s}$) clips.
* **Evaluate all models on a secondary "hard-negative only" slice (Cat 2, 3, 4 vs. Cat 6, 14).** *Why:* Overall clip FP is diluted by easy walking bins (Cat 0, 5 = 42% of usable data). *Falsifier:* Hard-negative FP tracks overall FP proportionally.

**Questions the owner should still answer (only if it changes the recipe):**
* Are any clips in `data_result` recorded at a frame rate other than 12 fps? (If yes, resample to 12 fps before sanity.)
* Can production C3 pass `valid_mask` as a 5th input channel to the Stage-1 ONNX/Triton model? (If no, keep NaN-to-0 in training to avoid train/serve mismatch.)

**What not to spend time on:**
* Tuning the 15-variant mass-augmentation planner.
* Debugging the 3-clip discrepancy between §3.2 sum (19,714) and summary (19,717).
* Sweeping ensemble weights beyond simple calibrated mean.

### Q21. Skeleton smoothing
**Do not use the HAR_v2 smoother in this campaign.** Leave raw post-sanity jitter in the training data.

1. **Train/serve mismatch:** Production C3 does not run the smoother. Adding it to training without wiring it into production breaks alignment.
2. **Recall risk:** Temporal median / EMA / Kalman low-pass filtering attenuates rapid 3–5 frame wrist-to-pocket concealments.
3. **Confounded ablation & double-processing:** Smoothing synthetics double-processes injected Gaussian noise and confounds the sanity-gate measurement.

*(If revisited in a future campaign after production C3 supports it: run **raw $\to$ sanity $\to$ median window 3 without stabilization** identically across train, val, test, and production.)*

---

## 3. Campaign you would actually run

**Pinned split:** **75 / 12.5 / 12.5** by `clip_uid`, stratified by folder category (categories 8, 10, 11, 12 pooled into `other_negative` for stratification). Real clips only in val ($\sim 2,465$ clips) and test ($\sim 2,465$ clips).

| Wave | Cell | Architecture | `seq_len` | Epochs | Early Stop | Augmentation | Seeds |
|------|------|--------------|-----------|--------|------------|--------------|-------|
| **1A (Ablation)** | `bin_full_nosanity` | `49` (TCN-GRU) | 96 | 25 | Patience 5 (Val FP@78%R) | Off | 1 |
| **1A (Ablation)** | `bin_full_sanity` | `49` (TCN-GRU, legacy prep) | 96 | 25 | Patience 5 (Val FP@78%R) | Off | 1 |
| **1A (Ablation)** | `bin_full_sanity` | `49` (TCN-GRU, fixed vel+mask) | 96 | 25 | Patience 5 (Val FP@78%R) | Off | 1 |
| **1B (Screen)** | `bin_full_sanity` | `49` (Two-Stream TCN-GRU) | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | 1 |
| **1B (Screen)** | `bin_full_sanity` | `53` (Conformer) | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | 1 |
| **1B (Screen)** | `bin_full_sanity` | `ST-GCN` (8-joint) | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | 1 |
| **1B (Screen)** | `bin_full_sanity` | `11` (Dilated TCN) | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | 1 |
| **1B (Screen)** | `bin_full_sanity` | `57` (MS-TCN) | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | 1 |
| **1C (Final)** | `bin_full_sanity` | Top-3 diverse (`49`, `53`, `ST-GCN`) | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | +2 (3 total) |
| **2 (Conditional)** | `bin_full_sanity_hardened` | Top-2 from 1B | 96 | 18 | Patience 5 (Val FP@78%R) | Class-aware ($2\times / 5\times$) | 1 |

**Do-Not-Run List:**
* **Multiclass:** All `mc_*` cells and `merge_rare` class maps.
* **Cells:** `bin_filtered`, `bin_filtered_hardened`, and unfixed `bin_full_hardened` (inconsistent category drops).
* **Architectures:** `48`, `50` (redundant TCN-GRU), `5`, `12`, `13` (redundant TCN), `37` (joint attention), `40`, `41` (TCN-LSTM), and large Graph Transformers.
* **Augmentations / Preprocesses:** 15-variant mass augmentation, uniform $5\times$ augmentation on Wave 1A, and HAR_v2 skeleton smoothing.

---

## 4. What you would change

* **Sanity specification (§3.4):** **Accept and wire into training** before splitting, and re-check every synthetic variant after augmentation; this removes "glitch $\Rightarrow$ theft" labels without losing excessive category-6 volume.
* **Skeleton smoothing (§7):** **Do not apply.** Keeping raw post-sanity trajectories avoids a production train/serve mismatch and preserves fast concealment velocities.
* **Pose source & preprocessing:** **Use `poses_full.npy` + `valid_mask.npy` channel, and compute `add_velocity` *after* `temporal_resize`.** This aligns training with the 96-frame production buffer and fixes physically inconsistent velocities.
* **Checkpoint metric:** **Replace validation accuracy with validation FP rate at fixed 78% recall.** Accuracy is dominated by easy walking negatives and does not optimize the business objective.
* **Threshold protocol:** **Apply temperature scaling on validation logits, then sweep a single threshold on val for $\text{Recall} \ge 78\%$; evaluate once on test.** Prevents overconfident models from dominating and stops test-set leakage.
* **Ensemble rule:** **Use Calibrated Mean over 3 diverse families (`49 + 53 + ST-GCN`) instead of `48+49` mean or AND.** Diverse inductive biases cut uncorrelated FPs while staying above the 75% recall floor.
* **Class balance & Cat-6 sampling:** **Keep 100% of Cat 6 real clips, but balance batches to $\sim 15\%$ positive via class-aware augmentation ($2\times$ easy/Cat-6, $5\times$ Cat-14/hard negatives).** Preserves theft diversity while forcing the model to separate look-alikes (Cat 2, 3, 4).

---

## 5. Execution plan (6 weeks, 1 GPU, 2 concurrent jobs)

1. **Week 1 (S) — Pipeline & Split Freeze:** Wire §3.4 sanity gate, post-resize velocity, `valid_mask` channel, and pinned 75/12.5/12.5 split. Verify 12 fps uniformity.
2. **Week 2 (M) — Wave 1A Ablations (3 runs):** Run `bin_full_nosanity`, `bin_full_sanity` (legacy prep), and `bin_full_sanity` (fixed prep) on `49` (unaugmented).
   * **Stop / Pivot Trigger:** If `bin_full_sanity` does not reduce val FP at 78% recall relative to `bin_full_nosanity`, pause architecture sweeps and prioritize mining 500–1,000 real-store FP clips.
3. **Week 3–4 (L) — Wave 1B Architecture Screen (5 runs):** Train `49` (Two-Stream), `53`, `ST-GCN`, `11`, and `57` with class-aware augmentation (2 jobs at a time).
4. **Week 5 (M) — Wave 1C Multi-Seed & Calibration (6 runs):** Train 2 additional seeds for the top-3 diverse families. Fit validation temperature scaling and evaluate $\le 5$ pre-registered calibrated-mean ensembles on val.
5. **Week 6 (S) — Frozen Test Evaluation & Optional Wave 2:** Run the winning ensemble **once** on the frozen test set. If test FP $> 1.5\%$ at $\ge 75\%$ recall, trigger Wave 2 (`bin_full_sanity_hardened` with Asymmetric Loss).

---

## 6. Acceptance

The campaign succeeds if, on the **frozen real-clip test set** ($\sim 2,465$ clips, $\sim 522$ positives, $\sim 1,943$ negatives) at the **validation-chosen threshold**:

1. **Sanity Ablation Pass:** `bin_full_sanity` achieves a lower test FP rate than `bin_full_nosanity` at matched recall ($\ge 75\%$) on the identical sanity-passing test split.
2. **Curated-Clip Target:** The final calibrated ensemble achieves **$\text{Recall} \ge 75\%$** and **$\text{Clip FP} \le 1.0\%$** (deploy target) or **$\le 1.5\%$** (research milestone), improving on the deployed `48+49` baseline (81.8% recall, 2.19% FP).
3. **Session/Interaction Translation ($k=5$ overlapping windows):**
   * At **1.0% clip FP**, the independent session upper bound is $1 - (1 - 0.01)^5 = \mathbf{4.9\%}$ (expected correlated store session FP **$\sim 2.0\text{--}3.0\%$**, down from $\sim 10\%$ today).
   * Reaching the $\sim 10/1,000$ (1.0%) working store budget will then be verified in shadow mode, with store-mined hard negatives closing the remaining gap.

---

## 7. Risks and assumptions

* **Production `valid_mask` support:** Assumes production C3 can pass the 5th `valid_mask` channel to the model. If it cannot, drop the mask channel from training immediately to avoid train/serve mismatch.
* **Clip-level split leakage:** Accepting `clip_uid` splits means the same shopper/camera can appear in train and test across different actions; curated test FP may slightly underestimate true unseen-store FP.
* **Duration leakage:** Full-clip resampling to 96 frames assumes staged Cat-6 clip durations do not systematically differ from negative clip durations; if they do, MIL 8 s window training becomes mandatory.
* **Precision ceiling of 2D skeletons:** 8-joint XY skeletons cannot distinguish a shopper pocketing their own phone from pocketing store merchandise. If this label-noise floor exceeds 1.0% of negatives, Stage-1 cannot reach $\le 1.0\%$ FP alone without Stage-2 object confirmation.