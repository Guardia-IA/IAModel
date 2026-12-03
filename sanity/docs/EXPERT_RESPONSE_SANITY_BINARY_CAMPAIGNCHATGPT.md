# Kanvis Stage-1 --- Recommended Sanity-Filtered Binary Campaign

**Decision date:** 2026-12-03\
**Scope:** Stage-1 binary robbery scoring from one tracked person's
8-joint 2D pose sequence. RGB, tracker redesign, and later
HAR/object-confirmation stages are out of scope.

## 1. Executive summary

-   **Keep the binary target:** positive = categories 6 and 14; every
    other retained category is negative. Do not revive multiclass
    training.
-   **Use `poses_full.npy` plus its validity information**, not compact
    `poses.npy`. Preserve the video timeline and expose missingness to
    the model rather than silently turning every missing joint into an
    ordinary coordinate.
-   **Accept the §3.4 sanity rules with operational safeguards.** Run
    sanity on raw, 12-fps arrays before smoothing or augmentation; then
    re-check every generated training variant. Never repair a failed
    clip or variant.
-   The current preflight is the governing count: 19,717 PASS, 4,020
    FAIL among 23,737 quality-OK candidates (16.94%). The positive pool
    is 4,173, including 3,808 category-6 and 365 category-14 clips. Do
    not restore the 4,020 failures.
-   **First isolate sanity with one unaugmented, same-architecture
    comparison.** Train one `bin_full`-style model with sanity OFF and
    its exact counterpart with sanity ON. Use the same frozen clip split
    and evaluate both on the same real, sanity-PASS validation/test
    clips.
-   **Do not run the four-cell Cartesian grid.** Retain full-grid
    baseline as the anchor; redefine hardening so it changes only
    sampling/loss; drop both filtered-pose cells. The filtered timeline
    is not production-like.
-   Pin the split to **75/12.5/12.5**, stratified by category at
    clip-UID level. The 19,717 usable clips are just below the
    heuristic's 20,000 boundary. Freeze the resulting manifest before
    any training.
-   Use full-clip-to-96 as the initial training path because the
    historical native 8-second window experiment had roughly 4--5× the
    FP rate at comparable recall. Do not claim this removes the
    train/serve temporal-scale mismatch; measure it and defer a new
    window experiment until store/session data and a defensible
    window-label policy exist.
-   Start with a **20% positive training-batch share**, keep all
    category 14, and initially retain 75% of category 6. If recall falls
    below 75%, restore category 6 before changing architecture.
-   Keep a compact, diverse architecture set: 49 as the anchor, 53 as
    the first diverse partner, then 11 and 13 as challengers; retain 48
    only as a historical reproduction/ensemble comparator. Drop 50 and
    redundant TCN-GRU/TCN copies.
-   Select checkpoints and thresholds by **recall subject to a
    predeclared FP constraint**, not accuracy. The operating point must
    remain at or above 75% recall. A low-FP point below that floor is
    not acceptable.
-   Do not smooth in this campaign. Sanity must see raw coordinates, and
    a smoother can attenuate the concealment gesture or hide a teleport.
    Leave realistic detector jitter for the model to learn to tolerate.
-   The likely next FP lever after the sanity experiment is **verified
    hard-negative mining from real store sessions**, not another broad
    architecture sweep. Curated-clip FP is not a substitute for
    session-level measurement.

## 2. Answers to Q1--Q21

### Q1. Sanity specification

**Decision: ACCEPT §3.4, with implementation and audit safeguards; do
not loosen it to recover more category-6 clips.**

The current rule is already materially more appropriate than the
obsolete strict filter: category 6 now fails 9.2% (384/4,192) and
category 14 fails 9.0% (36/401), rather than the obsolete roughly 42%
category-6 loss. The overall candidate fail rate is 16.94%. That is a
tolerable training-data exclusion when the stated purpose is to remove
geometrically unstable tracks that production itself should not score.
It is not proof that every rejected positive is invalid, so retain a
rejection audit by category and fail reason; do not put those clips back
into supervised training.

Order of operations:

1.  Enforce one-user/file/metadata quality checks.
2.  Convert every source to the production rate of 12 fps. Do not mix
    frame rates.
3.  Run §3.4 on the **raw full-grid** pose array, before any smoother,
    interpolation, or augmentation.
4.  Split accepted real clip UIDs into train/validation/test.
5.  Augment training clips only.
6.  Re-run §3.4 on every synthetic variant using the same thresholds
    expressed per frame at 12 fps. Drop a failed variant; do not repair
    it.
7.  Apply the identical accepted-array preprocessing contract to
    validation, test, and production.

The requested "same pass/fail bit in train, val, and test" is correct
for the real clips. A synthetic variant exists only in training. For a
clean sanity ablation, both arms must be evaluated on the **same frozen
real PASS validation and test set**; otherwise the test population
changes and the comparison no longer isolates the training filter. Keep
a separate report of the rejected real clips and production sanity
skips.

The sanity test should run on the actual array that the model would
consume, including `poses_full.npy` and its `valid_mask.npy` semantics.
If a clip is resampled to 12 fps, thresholds remain per-frame rules and
therefore apply after that conversion. Do not apply a 12-fps per-frame
threshold to a mixed-rate source.

### Q2. Profile grace

At 12 Hz, 16 frames is about 1.33 seconds. That is a plausible recovery
allowance for a front-to-side-to-front turn, and the anchor-step limit
of 0.32 torso lengths is a useful guard against accepting a large
instantaneous person displacement.

Keep the grace, but constrain its authority: it may waive the
orientation/keypoint discontinuities associated with a plausible profile
turn; it must **never waive a person-anchor teleport or a repeated
identity-break condition**. Log every grace episode, its anchor
displacement, and whether shoulder width recovered within the 16-frame
allowance.

The failure mode of an overly loose grace is a gradual track handoff or
a nearby-person switch in which the anchor remains locally close while
the torso orientation/width returns to a frontal-looking configuration
within the recovery window. Audit those events rather than simply
extending the grace. Do not increase the 0.32 limit or 16-frame window
without evidence from reviewed clips.

### Q3. Pose tensor

Use **`poses_full.npy` plus `valid_mask.npy`**, with explicit
missingness features. This preserves the frame-to-video alignment and is
closer to the production 96-frame buffer than compact `poses.npy`.

Do not let `NaN → 0` be the only representation of missingness. A zero
coordinate can be a real image location. For each of the eight joints,
provide `(x, y, joint_valid)`; also provide the frame-level `valid_mask`
bit. When a joint is invalid, set its coordinate and derived velocity to
a neutral fixed value and set its validity bit to zero. The network can
then distinguish "not observed" from "observed at coordinate zero." Use
the same convention in training and serving.

Keep the full time grid. Do not delete low-confidence/invalid frames as
`poses.npy` does. The brief does not provide confidence in the model
array, so do not invent a confidence channel.

### Q4. Time base

**Choose A for the first campaign:** full-clip resampling to
`seq_len=96`, with the same production preprocessing contract, because
the native 96-frame/8-second training experiment raised FP substantially
at matched recall. Historical evidence is strong enough not to repeat
that experiment unchanged.

This is still an acknowledged mismatch: a 4-second action and a
20-second browse can both be stretched/compressed to 96 frames in the
full-clip path, while production scores rolling 8-second buffers. Track
clip duration and report performance by duration; do not interpret a
good aggregate score as proof that temporal scale is solved.

A new window experiment becomes informative only when it changes the
**label/data regime**, not merely the crop operation: use real
store/session streams with verified event timing or a documented
multiple-instance policy, realistic negative buffers, and no second
temporal resize. Do not combine that experiment with a new architecture,
new sanity thresholds, and a new augmentation policy. Without those
labels/data, defer it.

### Q5. Five variants

Five variants per clip is not the first choice. With about 15,800
training clips, five variants plus the original can produce roughly
80,000--95,000 highly correlated rows. That increases optimizer exposure
but does not create equivalent independent evidence.

For the first augmented campaign, use **three accepted stochastic
variants plus the original** for ordinary training clips. Keep category
6 at **one or two accepted variants plus the original** initially;
retain all category-14 examples. This makes the positive class less
dominated by the large staged category 6 pool while preserving the
smaller category 14 mode. Rebalance the batch sampler rather than
manufacturing many near-duplicates.

Use conservative mirror, small rotation, scale, shift, and low-amplitude
coordinate noise only when the transformed pose remains plausible and
passes sanity. Mirror is acceptable only if it also swaps left/right
joint identities correctly (0↔1, 2↔3, 4↔5, 6↔7). Do not mirror without
that permutation. Do not use speed augmentation in the first run: it
changes gesture timing and complicates the already material
temporal-scale issue. Reject any transform that creates a teleport-sized
jump or implausible limb geometry.

**The first sanity-on/off ablation must have augmentation OFF.**
Otherwise the two effects are confounded. Re-check each accepted
synthetic variant after augmentation; a parent's PASS does not certify a
transformed child.

### Q6. Class balance

Use a **20% positive share per training batch** as the initial target
(approximately one positive to four negatives), close to the brief's
baseline 4:1 plan. Do not train at the curated 21.2% prior and then
interpret a 0.50 threshold as a store operating threshold. The store
prior is far below 1%; the curated set is deliberately enriched.

Use class-aware sampling and/or a weighted loss, but report the
natural-prior validation metrics. Do not rebalance validation or test.
Choose the alarm threshold on real validation data against the required
recall floor and FP/session objective, not by assuming 0.50 is
meaningful. If store prevalence differs materially, calibrate/adjust the
operating threshold using a representative store validation set; do not
"correct" the test set after seeing its results.

### Q7. Architectures already in the catalog

Keep a small set with distinct error profiles:

-   **49 (TCN-GRU, 3 TCN layers): keep as anchor.** It is a strong
    deployed model and the more capable of the two historical deployed
    variants.
-   **48 (TCN-GRU, 2 TCN layers): keep only as a
    reproduction/comparator.** It is not an independent family, but
    reproducing the deployed mean gives a useful historical baseline.
-   **53 (conformer-style): keep.** It is the most useful already-tested
    diverse partner; the historical 49+53 mean had 84.6% recall and
    2.09% clip FP on the reported test.
-   **11 (dilated TCN): keep as one temporal-convolution challenger.**
    It is a different receptive-field design, but its previous AND
    result was below the new recall floor, so do not privilege that
    ensemble rule.
-   **13 (residual TCN): keep as a lower-cost architecture challenger.**

Drop 50 (another TCN-GRU copy), 40/41 (TCN-LSTM copies), 5 (plain TCN),
12 (second dilated TCN), 37 (joint attention), and 57 (multi-stage TCN)
from the first wave. The goal is not to maximize the catalog count; it
is to compare a strong anchor with genuinely different temporal
inductive biases.

### Q8. New architectures

  -----------------------------------------------------------------------
  Family not in the       Decision                Reason
  existing shortlist                              
  ----------------------- ----------------------- -----------------------
  Two-stream position +   **Try now, one run only It directly fixes the
  velocity, with velocity if the preprocessing    known physical
  computed **after**      ablation supports it**  inconsistency in the
  temporal resize                                 current pipeline:
                                                  velocity is currently
                                                  computed before
                                                  resampling. Keep the
                                                  same backbone/parameter
                                                  budget so the
                                                  experiment tests
                                                  representation, not a
                                                  simultaneous
                                                  architecture change.

  Spatial-temporal graph  **Later**               The 8-joint topology
  convolution over the                            gives a clear spatial
  8-joint skeleton                                prior, but it adds
                                                  implementation and
                                                  tuning work. First
                                                  establish that sanity,
                                                  masks, and realistic
                                                  hard negatives are the
                                                  dominant issues.

  Lightweight masked      **Later**               Potentially useful for
  temporal convolution                            temporal scales, but
  with multi-scale                                overlaps the TCN family
  receptive fields                                and should wait until
                                                  the full-grid baseline
                                                  and time-base problem
                                                  are understood.

  Large transformer /     **Never for this        Transformer variants
  generic attention stack campaign**              were already part of
                                                  the weak tail, and the
                                                  data/compute budget
                                                  does not justify
                                                  another broad attention
                                                  sweep.

  A second                **Never for this        Too much model
  graph/attention hybrid  campaign**              complexity for eight
                                                  joints and the current
                                                  one-GPU evidence
                                                  budget.
  -----------------------------------------------------------------------

Make room by dropping 50, 40/41, 5, 12, 37, and 57. Do not preserve all
12 catalog entries and add new models on top.

### Q9. Epochs and optimization

Use AdamW, initial learning rate **3e-4**, weight decay **1e-4**, global
gradient-norm clipping at **1.0**, and a short warm-up followed by
cosine decay. These are starting hyperparameters for the new campaign,
not measured optima from the brief. Cap at **25 epochs** for the first
wave.

Early-stop after five consecutive epochs without improvement in the
validation selection metric. Select by the best validation recall
subject to the predeclared FP constraint; use PR-AUC as a tie-breaker,
not validation accuracy. Save the full recall/FP curve at every
checkpoint.

Thirty epochs are too many when the training objective continues
improving only on correlated augmented copies while validation recall at
the FP constraint is flat or worsening. The effective number of
independent examples is the real clip count, not the augmented-row
count. Do not extend training merely because five variants create more
rows.

### Q10. Ensembles

For "high recall first, then minimize FP," rank the rules:

1.  **Mean of calibrated scores** --- best default because it can retain
    recall while averaging complementary errors.
2.  **Cascade** --- worth testing only if the first stage is
    deliberately recall-oriented and the second stage reduces false
    alarms without rejecting too many true events.
3.  **2-of-3 majority** --- a bounded secondary experiment; it may
    improve robustness but can lose true positives when two members
    share a blind spot.
4.  **AND** --- not the default. The historical low-FP AND points (49+53
    and 11+49) were below 75% recall.

Default candidate: **49 + 53 mean**, compared against the historical
**48 + 49 mean**. Choose thresholds jointly on validation under the
recall floor. Do not choose members only because their standalone F1 is
high; measure error overlap and the change in FP at matched recall.

Use one seed per architecture in the first wave. Re-run the best two
members with three seeds only after the first wave establishes that the
architecture and preprocessing are worth the compute. Searching hundreds
of triplets on one validation set will overfit it.

### Q11. Calibration

**Yes, temperature-scale each member on validation before score
averaging**, provided the calibration is fit only on the real validation
clips and frozen before test. Use one scalar temperature per model; do
not use flexible isotonic calibration on this validation-set size.
Temperature scaling aligns score sharpness but does not create new
ranking information, so also report uncalibrated mean results. Do not
fit calibration or thresholds on test.

### Q12. Hard negatives

After sanity, the next likely FP lever is **mining real store false
alarms**, not another architecture family. The curated negative
categories are useful look-alikes, especially 2, 3, and 4, but they
cannot represent all camera, shopper, staff, occlusion, and tracking
conditions in deployment.

A practical trigger for changing the plan is a first audited tranche of
roughly **200--500 distinct, human-verified false-alarm
sessions/windows** from real store operation, spanning cameras and days.
That is a proposed operational threshold, not a count established by the
brief. Deduplicate near-identical overlapping buffers, retain
session/camera metadata, and label whether each event is genuinely
benign. Mine those examples into training only after the frozen
evaluation set is protected. A few repeated windows from one incident
are not hundreds of independent hard negatives.

### Q13. Leakage

Three concrete ways to fool ourselves:

1.  **Augmentation leakage:** generate variants before splitting, or let
    a parent clip and its variants enter different splits. Split by real
    clip UID first; variants remain train-only with their parent.
2.  **Validation/test overuse:** repeatedly search thresholds,
    ensembles, and checkpoints against the same validation set, then
    report a tuned test result or revisit test after failure. Predeclare
    a bounded search; open the final test once.
3.  **Correlated source/session leakage:** different action clips from
    the same person or camera/source recording can land in train and
    test. The owner has explicitly chosen clip-level splitting, so keep
    it, but report the accepted residual risk and, where metadata
    permits, a secondary grouped audit by source/person/camera. Do not
    silently change the primary split unit.

A further operational risk is fitting normalization or preprocessing
statistics on all splits. Any learned preprocessing parameters must be
fit on training only and frozen.

### Q14. Operating points

The hard requirement is **recall ≥75%**. The historical 49+53 mean is
the strongest cited research reference: 84.6% recall at 2.09%
curated-clip FP. The historical 48+49 mean reached 81.8% recall at 2.19%
clip FP. These are reference results, not guaranteed results for the new
sanity-filtered campaign.

-   **Research point:** target approximately **85% recall** and report
    the resulting clip FP rate and precision. The historical 49+53
    result shows that this region is plausible on the old curated test,
    but the new campaign must re-measure it.
-   **Deploy candidate:** choose the **lowest-FP threshold on validation
    that still has at least 75% recall**, then confirm that single
    frozen point once on test. Use **2.1% clip FP as an initial
    ceiling**, not as a promised result, because it is approximately the
    best historical diverse-pair reference. If the new model cannot meet
    75% recall under that ceiling, report the actual trade-off and do
    not deploy below the recall floor.

Session translation matters. Assuming **k = 5** overlapping decisions
per interaction, independent per-decision FP of 2.1% gives:

`1 − (1 − 0.021)^5 ≈ 10.1%` session FP.

At 2.0% per decision, the illustration is about 9.6%. These are
illustrative upper-style calculations; decisions are correlated and only
a store/session audit gives the real rate. The owner's working budget is
on the order of 10 false sessions per 1,000 interactions (about 1%), so
the curated-clip ceiling alone is not sufficient for deployment. Measure
false alarms per 1,000 real interactions and recall per theft session.
The old 0.01% clip-FP aspiration is not a current achieved result and
must not be pursued at the cost of falling below 75% recall.

### Q15. Ablations

Run these three before any broad architecture sweep:

1.  **Sanity OFF vs ON:** same full-pose pipeline, same architecture
    (49), same frozen split, no augmentation, same real PASS
    validation/test. This directly tests the stated "glitch ⇒ theft"
    hypothesis.
2.  **Missingness/velocity correction:** compare legacy NaN handling and
    pre-resize velocity against explicit joint/frame masks and velocity
    computed after the 96-frame resize. Keep architecture and split
    fixed.
3.  **Baseline vs redefined FP hardening:** same pose source, same
    category inclusion, same augmentation, same architecture; change
    only negative sampling/loss and hard-negative mining.

Ablation 1 is the first gate. If it produces no useful FP reduction at
matched recall, do not spend the remaining budget on a large
architecture sweep before auditing store false alarms.

Waste of GPU: multiclass cells; the full four-cell Cartesian grid;
filtered-pose cells as a primary path; another unchanged native-8-second
window run; five-variant augmentation in the sanity ablation; redundant
TCN-GRU copies; hundreds of ensemble/threshold combinations; and
smoothing before its order and production parity are established.

### Q16. Falsifier

If sanity ON does not reduce FP at fixed recall on the same frozen real
PASS test set, the next hypothesis is that **geometric track glitches
are not the dominant source of live false alarms**. The likely
alternatives are label ambiguity (especially category 6's ownership
ambiguity), missing object/ownership context in XY-only skeletons, and a
curated-to-store domain mismatch.

Next action: audit real store false-alarm sessions, classify their
motion patterns, and mine verified benign examples. Also check whether
the sanity gate is actually active in production and whether the same
raw-before-smoothing preprocessing is used. Do not respond to a null
result by arbitrarily tightening thresholds until real profile/reach
gestures are lost.

### Q17. Category mix

The §3.2 prior is a valid **curated usable-pool description**, not a
store prior. Category 6 is 91% of positives and approximately 19.3% of
all usable clips; category 14 is only 365 clips. Category 6 should be
subsampled modestly, not deleted.

Initial recipe:

-   Keep **all category 14** clips.
-   Keep **75% of category 6** clips for the first training sample,
    stratified across its available subgroups/source conditions if
    metadata supports it. Keep the held-out validation and test
    distributions unchanged.
-   Construct training batches at **20% positive share**. If the reduced
    positive pool cannot support that without excessive duplication,
    retain more category 6 rather than repeatedly copying the same
    examples.
-   Sample negatives with deliberate representation of **2, 3, and 4**
    (the closest product-interaction look-alikes); retain substantial
    coverage of 0 and 5 (large walking bins), 1 and 9
    (browse/no-purchase), and staff categories 7 and 13.
-   Do not attempt to learn rare negative modes separately from 8, 10,
    11, and 12. Pool them into the binary negative class if retained,
    but do not force one clip into validation/test or let their presence
    determine the split. Category 11 has no sanity-PASS examples in the
    preflight.
-   Keep category 7 despite its 48.1% fail rate, but use only its PASS
    clips and audit the unusually high rejection rate. Do not "recover"
    failed staff clips.

If category 6 is cut in half, the available positive examples fall by
roughly 1,904 clips before category 14 is added back; that reduces
positive diversity and could lower recall, but the brief cannot quantify
the effect. The 75% category-6 retention is a conservative first step.
If validation recall approaches or falls below 75%, restore category 6
to 100% before changing the model. The purpose is to reduce redundant
staged positives, not to discard rare theft variations.

### Q18. The run list

Pin the split and preprocessing manifest first. The exact initial
campaign is:

  ----------------------------------------------------------------------------------------------------------------------------
  Priority      Cell                           Architecture   `seq_len`  Epoch cap      Seeds Augmentation   Purpose
  ------------- ---------------------------- -------------- ----------- ---------- ---------- -------------- -----------------
  Must train 1  `bin_full` sanity OFF                    49          96         20          1 Off            Control arm;
                (ablation control)                                                                           training may
                                                                                                             include raw
                                                                                                             sanity-fail
                                                                                                             clips, but
                                                                                                             validation/test
                                                                                                             remain the same
                                                                                                             real PASS set

  Must train 2  New `bin_full_sanity` (same              49          96         20          1 Off            Isolate the
                binary map as `bin_full`,                                                                    sanity effect
                §3.4 gate ON)                                                                                

  Must train 3  Redefined                                49          96         25          1 3 variants     Test
                `bin_full_hardened_sanity`                                                    ordinary       sampling/loss
                                                                                              clips; 1--2    hardening after
                                                                                              category-6     sanity; same
                                                                                              variants       categories as
                                                                                                             baseline

  Must train 4  Same hardened sanity cell                53          96         25          1 Same as run 3  Diverse partner

  Must train 5  Same hardened sanity cell                11          96         25          1 Same as run 3  Dilated temporal
                                                                                                             challenger

  Must train 6  Same hardened sanity cell                13          96         25          1 Same as run 3  Residual temporal
                                                                                                             challenger

  Conditional   Same hardened sanity cell                48          96         20          1 Same as run 3  Reproduce
                                                                                                             historical
                                                                                                             deployed member
                                                                                                             if time permits;
                                                                                                             compare 48+49

  Conditional   Same hardened sanity cell      49, best two          96         25    3 total Same as run 3  Estimate seed
                                                      seeds                             seeds                variance for
                                                                                                             final candidate

  Conditional   Two-stream position/velocity             96          25          1    Same as Test only if   
                variant                                                                 run 3 post-resize    
                                                                                              velocity       
                                                                                              ablation is    
                                                                                              positive       
  ----------------------------------------------------------------------------------------------------------------------------

All real validation and test clips are unaugmented. The control arm is
not a proposal to deploy without sanity; it exists only to measure the
training-filter effect. For the primary campaign, use the same
`drop_below_50` negative-category inclusion rule in every cell:
categories 8, 10, 11, and 12 are excluded from the training sample
consistently; categories 0--7, 9, 13, 14 and positive category 6 remain
subject to the stated sampling rules. Do not let "hardened" secretly
change the category map.

### Q19. Binary cells

  -------------------------------------------------------------------------
  Existing cell             Decision                Reason / required
                                                    correction
  ------------------------- ----------------------- -----------------------
  `bin_full`                **Keep as               Full timeline, binary
                            anchor/control**        head, `drop_below_50`,
                                                    baseline 4:1 plan. Add
                                                    the new sanity-OFF/ON
                                                    paired experiment
                                                    rather than pretending
                                                    the existing trainer
                                                    already filters.

  `bin_full_hardened`       **Fix, then keep as the Change its class map to
                            hardened variant**      the same
                                                    `drop_below_50` as
                                                    `bin_full`. Hardening
                                                    may change negative
                                                    ratio, asymmetric loss,
                                                    and hard-negative
                                                    mining only. Remove the
                                                    hidden "keep tiny
                                                    categories" difference.

  `bin_filtered`            **Drop from the primary `poses.npy` deletes
                            GPU plan**              gaps and changes the
                                                    time base. It is less
                                                    like the production
                                                    buffer and is not worth
                                                    a first-wave GPU
                                                    allocation.

  `bin_filtered_hardened`   **Drop**                Same timeline mismatch,
                                                    plus it does not
                                                    provide a useful
                                                    primary ablation.
  -------------------------------------------------------------------------

The missing essential cell is **`bin_full_sanity`**, a full-pose,
binary, same-map cell whose only difference from its control is the §3.4
training-data gate. A later native-window cell is not justified until
the label policy and store-stream data change. A redefined hardened cell
is also needed, but it must not change category inclusion, pose source,
sanity, or augmentation at the same time as the loss/sampling factor
being tested.

### Q20. Anything else

**Recommendations not explicitly requested**

-   **Version and hash the split manifest and preprocessing config.**
    Why: every architecture and ablation must see the same clip
    identities and tensor contract. Wrong if reruns with the same
    manifest/config do not reproduce the same evaluation inputs.
-   **Log the sanity rejection rate by category and reason, plus the
    number of rejected synthetic variants.** Why: a global pass rate can
    hide class-specific gesture loss. Wrong if reviewed samples show the
    filter is rejecting genuine stable concealment actions at an
    unacceptable rate.
-   **Maintain a store-session evaluation table alongside clip
    metrics.** Why: the owner's FP budget is in sessions/interactions,
    and overlapping decisions compound. Wrong if session-level
    aggregation shows no relation to the clip/window metrics; that would
    mean the aggregation and unit definition need redesign.

**Questions for the owner only if they change the recipe**

-   What is the exact production session aggregation rule (number of
    scored buffers, alarm cooldown, and deduplication)? This changes the
    session FP translation and acceptance metric.
-   Can a representative, consented store/session set with verified
    benign alarms and theft outcomes be frozen for evaluation? Without
    it, deployment FP cannot be certified.
-   Are all source clips truly 12 fps, or which metadata field provides
    the actual frame rate? This changes the resampling implementation
    and sanity ordering.

**What not to spend time on**

-   Multiclass training, a full four-cell grid, 12-architecture sweeps,
    redundant GRU copies, another unchanged 8-second window run, and
    smoothing before a controlled offline test.

### Q21. Skeleton smoothing

**Do not smooth every array in the next campaign.** Run sanity on raw
coordinates first and leave the remaining detector jitter for the model
to learn as a realistic nuisance.

The brief identifies two risks directly relevant to the target gesture:
low-pass filtering can attenuate fast concealments, and smoothing before
sanity can hide a teleport. Applying smoothing after raw sanity would
avoid the second problem, but it would still add a new
train/validation/test/production preprocessing dependency and could
alter wrist timing. The current evidence does not justify that extra
variable in the first campaign.

If later tested, make it a separate ablation: raw sanity first, then
**Method A median window 3 without stabilization** as the conservative
fast-gesture candidate. Apply the exact same smoother to train,
validation, test, and production for that experiment. Do not smooth
synthetic variants twice: if the experiment smooths after augmentation,
document that order and compare it with smoothing the parent before
augmentation. Do not wire this into production HAR v3.

## 3. Campaign you would actually run

### Fixed data and tensor contract

-   Binary positive: categories 6 and 14. All other retained folders are
    negative.
-   Source: `poses_full.npy` and `valid_mask.npy`; preserve the full
    timeline.
-   Rate: resample to 12 fps before per-frame sanity checks. Reject or
    separately repair malformed rate metadata; never mix rates.
-   Sanity: §3.4 on raw full-grid poses before augmentation; re-check
    every synthetic variant.
-   Missingness: eight `(x, y, joint_valid)` triplets plus frame-level
    validity. No silent NaN-to-zero-only representation.
-   Velocity: compute after temporal resize to 96 so position and
    velocity share the same time base.
-   Sequence: full clip resized to 96 for the first campaign. This
    follows the stronger historical curated-clip evidence, while
    explicitly retaining the known duration mismatch risk.
-   Split: **75% train / 12.5% validation / 12.5% test**, stratified by
    category at clip-UID level. Freeze the manifest. Split before
    augmentation. Validation and test contain real clips only.
-   Rare categories: exclude 8, 10, 11, and 12 consistently under
    `drop_below_50`; do not force a rare clip into validation/test. Keep
    13 (81 directories) subject to sanity PASS.
-   Batch sampling: 20% positive share; initially sample 75% of category
    6 and all category 14. Increase category-6 retention if recall is
    threatened.
-   Augmentation: OFF for the sanity ablation. Thereafter three accepted
    variants plus original for ordinary training clips, one or two
    accepted variants plus original for category 6; category 14
    retained. No speed transform in wave one. Mirror only with correct
    left/right index swapping.
-   Optimizer: AdamW, LR 3e-4, weight decay 1e-4, gradient clipping 1.0,
    warm-up then cosine decay, maximum 20 epochs for the first paired
    ablation and 25 for hardened/architecture runs. Early stop after
    five epochs without improvement in validation recall under the FP
    constraint.

### Run table

  ------------------------------------------------------------------------------------------------------------------
  Run     Cell                         Architecture     `seq_len`  Epoch cap Early stop    Augmentation        Seeds
  ------- ---------------------------- -------------- ----------- ---------- ------------- -------------- ----------
  1       `bin_full`, sanity OFF       49                      96         20 5-epoch       Off                     1
                                                                             patience on                  
                                                                             constrained                  
                                                                             validation                   
                                                                             recall                       

  2       `bin_full_sanity`            49                      96         20 Same          Off                     1

  3       `bin_full_hardened_sanity`   49                      96         25 Same          3 ordinary /            1
                                                                                           1--2           
                                                                                           category-6     
                                                                                           variants;      
                                                                                           category 14    
                                                                                           retained       

  4       Same hardened sanity cell    53                      96         25 Same          Same                    1

  5       Same hardened sanity cell    11                      96         25 Same          Same                    1

  6       Same hardened sanity cell    13                      96         25 Same          Same                    1
  ------------------------------------------------------------------------------------------------------------------

**Only if the first wave is stuck or a specific ablation supports it:**
reproduce 48; run three-seed confirmation for the best two models; test
the two-stream post-resize velocity architecture; test median-window-3
smoothing as a fully matched preprocessing ablation.

### Do not run

-   Any multiclass cell.
-   `bin_filtered` or `bin_filtered_hardened` in the first campaign.
-   `bin_full_hardened` with its current inconsistent `full` class map;
    fix it to match `drop_below_50`.
-   TCN-GRU 50, TCN-LSTM 40/41, plain TCN 5, dilated TCN 12, joint
    attention 37, multi-stage TCN 57, or a broad transformer sweep.
-   Fifteen-variant mass augmentation, five variants in the sanity
    ablation, or speed augmentation in wave one.
-   An unchanged native 96-frame/8-second window campaign.
-   Smoothing before sanity or smoothing only in training.

## 4. What you would change relative to today

-   **Sanity:** wire §3.4 into the trainer; run it on raw 12-fps full
    poses before augmentation and on every synthetic variant. Keep the
    current thresholds and audit class-specific rejection.
-   **Smoothing:** leave it off. A smoother can attenuate the
    concealment gesture and can hide teleports if applied before sanity.
-   **Checkpoint metric:** replace validation accuracy with maximum
    recall subject to a predeclared FP constraint; use PR-AUC only as a
    tie-breaker.
-   **Threshold protocol:** choose thresholds on real validation only,
    with recall constrained to at least 75%; freeze the selected
    threshold before one final test evaluation.
-   **Ensemble:** begin with 49+53 mean; compare against 48+49 mean.
    Prefer mean over AND because the historical AND points fell below
    the recall floor.
-   **Class balance:** target 20% positive share in training batches;
    keep natural class distribution in validation/test.
-   **Category 6:** initially retain 75% of category 6 and all category
    14; restore category 6 to 100% if recall is threatened.
-   **Pose source:** use full-grid poses plus validity masks, not
    compact filtered poses.
-   **Velocity:** compute after temporal resize to 96; the existing
    pre-resize calculation makes position and velocity inconsistent
    after resampling.
-   **Hardening:** define it as loss/sampling/mining only, with
    identical class inclusion and pose source to the baseline.
-   **Split:** pin 75/12.5/12.5 at clip-UID level and use the exact same
    manifest for every run.

## 5. Execution plan --- about six weeks, one GPU, two jobs at a time

  ----------------------------------------------------------------------------
  Step              Size              Work                   Gate / output
  ----------------- ----------------- ---------------------- -----------------
  1                 **S**             Freeze the             Same real clips
                                      75/12.5/12.5 clip-UID  and preprocessing
                                      split, category map,   contract for
                                      12-fps conversion,     every run; no
                                      sanity implementation, variant can cross
                                      and                    splits.
                                      tensor/preprocessing   
                                      manifest. Unit-test    
                                      NaNs, validity masks,  
                                      mirror index swaps,    
                                      and post-augmentation  
                                      sanity.                

  2                 **M**             Train runs 1 and 2     Compare
                                      concurrently:          validation recall
                                      architecture 49,       and FP at matched
                                      sanity OFF vs ON, no   recall on the
                                      augmentation.          same PASS set.

  3                 **S**             Audit sanity failures  If the gate
                                      and grace episodes by  rejects real
                                      category/reason;       gestures
                                      inspect whether any    incorrectly, fix
                                      genuine                implementation or
                                      concealment/profile    review the
                                      reach is being         specific rule
                                      rejected.              before
                                                             continuing; do
                                                             not restore all
                                                             failures.

  4                 **L**             Train runs 3 and 4     Compare
                                      concurrently: hardened standalone curves
                                      sanity 49 and 53, with and 49+53 mean;
                                      the fixed sampling and keep recall ≥75%.
                                      augmentation recipe.   

  5                 **L**             Train runs 5 and 6     Determine whether
                                      concurrently: hardened either adds
                                      sanity 11 and 13.      complementary
                                                             errors/FP
                                                             reduction at
                                                             matched recall.

  6                 **M**             Bounded validation     One frozen
                                      ensemble/calibration   candidate and
                                      search: 49+53 mean,    threshold; no
                                      48+49 only if          exhaustive
                                      reproduced, and at     triplet search.
                                      most one 2-of-3        
                                      candidate if three     
                                      members are clearly    
                                      complementary.         

  7                 **M**             If the candidate       Store/session FP
                                      passes curated         per 1,000
                                      evaluation, collect    interactions and
                                      and audit real store   theft-session
                                      false-alarm sessions;  recall.
                                      deduplicate            
                                      overlapping buffers    
                                      and mine verified      
                                      benign examples.       

  8                 **S**             One-time final test    No retuning or
                                      evaluation using the   second look after
                                      frozen candidate,      reporting the
                                      threshold, and         test result.
                                      aggregation policy.    
  ----------------------------------------------------------------------------

**Stop metric:** stop the architecture/ensemble expansion if sanity ON
does not improve FP at matched recall on the frozen PASS test, or if the
best validation operating point cannot reach **75% recall**. In the
first case, prioritize real-store hard-negative collection and
label/domain audit. In the second, restore category 6 to 100% and
inspect positive coverage before spending GPU on more architectures. A
model below the recall floor is not accepted merely because its FP is
low.

## 6. Acceptance

The campaign is successful only if it meets all of these:

1.  **Recall floor:** the frozen test operating point has at least 75%
    robbery recall. Report category-6 and category-14 recall separately
    as diagnostics, while the decision metric remains binary.
2.  **Clip FP:** report FP count/rate, precision, support, and recall on
    the real sanity-PASS test set. Use the historical 2.1% clip-FP
    region only as an initial comparison ceiling, not a guaranteed
    result.
3.  **Sanity hypothesis:** compare sanity ON vs OFF at matched recall on
    exactly the same PASS validation/test clips. A useful result is a
    reproducible reduction in FP without dropping below 75% recall. Also
    report the number and category distribution of real clips removed by
    sanity.
4.  **Ensemble:** demonstrate that 49+53 improves the recall/FP frontier
    over the best single member or historical 48+49 reference. Do not
    accept an ensemble solely because its F1 is higher.
5.  **Session/interaction units:** evaluate actual store sessions. Until
    that is available, show the explicit illustration. At `k=5`
    overlapping decisions, a per-decision clip/window FP of 2.1%
    translates to approximately 10.1% session FP under the independence
    illustration; correlation means the real value must be measured.
6.  **Operational FP budget:** the owner's working target is about 10
    false sessions per 1,000 interactions. A curated-clip result around
    2% does not prove that budget is met. Deployment acceptance requires
    measured store/session FP and theft-session recall under the actual
    aggregation/cooldown policy.
7.  **No test tuning:** validation determines checkpoint, calibration,
    threshold, and ensemble. The test is evaluated once after all
    choices are frozen.

## 7. Risks and assumptions

-   The preflight summary reports 19,717 PASS, while category pass
    counts sum to 19,714. Preserve both reported facts; do not silently
    reconcile the three-clip difference. Resolve the accounting
    discrepancy in the data manifest before training.
-   The 21.2% positive rate is the usable curated-pool prior, not the
    store prior. A 20% training batch share is a training choice, not a
    deployment probability.
-   Category 6 contains some own-phone/own-item actions that skeleton XY
    cannot disambiguate. This imposes a label/precision ceiling that
    architecture changes cannot remove.
-   Clip-level splitting is the owner's chosen unit. Different action
    clips from the same person/camera/source recording may cross splits;
    this residual correlation is accepted for the primary experiment and
    should be disclosed.
-   Full-clip-to-96 has historically beaten the tested native-window
    setup on curated clips, but it may encode clip duration and does not
    perfectly reproduce rolling production buffers.
-   The session calculation assumes `k=5` overlapping decisions and
    independence only for illustration. Real decisions are correlated;
    actual session aggregation and cooldown can materially change the FP
    rate.
-   The suggested optimizer settings, 75% category-6 retention,
    three-variant augmentation, and 200--500 hard-negative audit tranche
    are starting recommendations, not measured optima in the brief.
    Validate them against the frozen evaluation protocol.
-   The sanity-on/off experiment isolates the training filter only if
    both arms use the same real PASS validation/test set and all other
    preprocessing, labels, splits, and model settings remain fixed.
-   The recommendation not to smooth may be wrong if raw jitter is so
    severe that it dominates the gesture signal. The correct evidence
    would be a matched raw-vs-smoothed ablation showing improved
    recall/FP at the same operating constraint, with identical smoothing
    in train, validation, test, and production.
-   A failure to reach 75% recall may reflect insufficient positive
    diversity rather than model capacity. The owner can record on the
    order of 10,000 additional category-6 clips; add them only after
    checking whether the misses are genuine unseen gesture variants or
    label ambiguity.
-   The most important missing evidence for deployment is a frozen,
    representative store/session evaluation set with verified outcomes.
    Until it exists, no curated-clip FP figure can certify the store's
    false-alarm budget.
