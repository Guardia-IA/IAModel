# Kanvis Stage-1 | Binary training campaign

## 1. Executive summary

- Train catalog model 49 on full, timestamped upper-body poses. First compare training with and without the December raw-pose sanity gate. Score both models on exactly the same real, gate-passing clips. Keep production gates active for both in session replay.
- Pin 80/10/10 by clip UID. Keep categories 6 and 14 positive. Sample 20% positive parents during training. Preserve the observed mix in curated evaluation and the natural interaction mix in store evaluation.
- Keep full-clip training as the reference. The previous native-window run raised model 49's FP rate from about 2.6% to 11.9% at 80.7% recall. Test native windows again only with a policy that identifies which windows contain the gesture.
- The expected gain from sanity is fewer alarms on tracking artifacts. Its direction on overall recall is uncertain. Count thefts lost before scoring, especially fast reaches and turns.
- Select the lowest false-alarm rate compatible with at least 75% theft recall. Release depends on measured session outcomes. The historical 48+49 mean achieved 81.8% recall and 2.19% FP on curated clips while store alarms remained around one interaction in ten.

## 2. Answers to Q1–Q21

### Q1. Adopt the December sanity gate?

**Accept the numeric specification.** The current trainer skips this gate. Apply quality checks, verify the clock, then evaluate the raw 12 Hz array with NaNs intact. Of 23,737 quality-eligible candidates, 19,717 passed and 4,020 failed (16.94%). Category 6 retained 3,808 and lost 384 (9.2%). That is sufficient to start training. Audit rejected positives against the gesture and track identity before claiming adequate coverage. Category 14 retained 365 and lost 36.

Apply the frozen gate to real examples in all splits of the candidate and recheck each transformed sequence before feature extraction. Discard failed variants and log acceptance by operation and category. Keep failed real clips in a separate coverage ledger. Only the isolated gate-off research control may draw training parents from those failures. It cannot become the release candidate.

### Q2. Profile-turn grace

At 12 Hz, 16 frames allow about 1.33 s for shoulders to reopen. Keep that recovery interval and the 0.32-torso anchor bound initially. They protect a shopper who turns sideways and reaches across their chest. Two shoppers crossing at the same image position can have similar hip centers and shoulder widths. A switch between them may satisfy both conditions. Review examples with a second person entering and examples near the grace limits. Verify that the live scorer has actually observed the recovery before granting grace. Log the resulting detection delay.

### Q3. Input tensor and time base

Use full poses with the frame mask **and per-joint finite flags** in the network. One valid frame can still lack a wrist. Preserve the 12 Hz grid, normalize finite coordinates identically offline and live, then zero-fill missing features with their validity bits alongside. Never interpret a missing wrist as position (0,0). Compact poses delete time and manufacture adjacency.

Verify source timestamps or trustworthy FPS metadata. Convert other rates to 12 Hz using timestamps, retaining gaps and track boundaries. Preserve discontinuities and audit conversions for jumps hidden by downsampling. Quarantine unknown-rate sequences pending verification. Run the gate on the resulting 12 Hz physical timeline, before any resize to 96. Its step bounds and recovery counts retain their original meaning there. Record revised counts separately if conversion changes eligibility.

After selecting/resizing positions, compute velocity only between valid observations on contiguous source support, dividing by their actual elapsed time. Mark padding, gaps and undefined differences invalid. Mark repeated end padding explicitly. Use precisely the same feature builder in replay and live inference. The deployed 48+49 stays on its own legacy preprocessing for benchmarking.

### Q4. Full clips or eight-second windows?

Use whole labeled clips resized to 96 as the supervised reference. Replay on native 96-frame buffers to measure the duration mismatch. For a conditional retry, mark the decisive concealment interval in positive clips. A native window is positive only if it contains that interval, ambiguous or partial positive-parent windows receive no training label, and windows from negative clips remain negative. Flag gestures that span a window boundary or exceed eight seconds. Take native slices at stride 48 without resizing them again.

Compare two native arms on the **same annotated parent subset**, identical slices, positive draw share, update budget and real replay set. Change only inherited versus interval-based labels and the eligibility those labels imply. That comparison isolates weak labels. A comparison against the whole-clip arm measures the combined change in supervision and time scale.

### Q5. Five variants

Five fixed variants per parent are premature. At the pinned split, about 15,774 originals plus five each would make about 94,644 rows before rejection, with the same number of independent parents. Turn augmentation off for the gate comparison. In its own trial, keep each original available and allow up to two variants for categories 2, 3, 4 and 14, one for other well-represented bins, and zero for 6 and the pooled tiny bins. Sample a parent first, then uniformly sample its original or one accepted variant. This preserves the parent and category budgets.

Use a whole-sequence horizontal reflection with all left/right shoulder, elbow, wrist and hip identities exchanged. Validate the coordinate transform against mirrored examples and audit camera-specific handedness. The second variant may use a single small translation or uniform scale applied across the sequence. Reject out-of-frame joints, preserve NaNs and rerun sanity. Skip framewise jitter, speed changes, independent joint transforms and clipping coordinates to the image border.

### Q6. Class balance

Use **20% positives** per training epoch, approximately the baseline 4:1 negative-to-positive ratio, with ordinary binary cross-entropy. The observed 21.2% is close enough that aggressive reweighting has little justification. An alarm score of 0.50 has no privileged meaning at a store theft prior far below 1%. Choose an operating threshold on labeled validation, verify it on natural store traffic, and report alarms per 1,000 interactions. Estimating store theft probabilities additionally requires representative prevalence and labels.

### Q7. Catalog architectures

Keep 49 as the reference (three TCN layers and a 128-unit GRU) and 53 as the complementary Conformer candidate. Historically the 49+53 mean achieved 84.6% recall and 2.09% clip FP, enough to justify a paired comparison. Retain 48 as a frozen deployed reference with 49. Skip fresh 48/50 copies, plain TCN, dilated and residual TCN, TCN-LSTM, standalone joint attention and multi-stage TCN in this budget. Candidate diversity earns its cost only if paired predictions remove false alarms while retaining different true positives. Section 3 budgets at most ten training jobs.

### Q8. New architecture

**Try now after the ablations:** one small spatial-temporal graph convolutional network. Connect each shoulder to its elbow, each elbow to its wrist, shoulders to corresponding hips, and the shoulder and hip pairs across the torso. Mask missing endpoints during message aggregation and pool only valid observations. This tests whether explicit arm geometry distinguishes a basket placement from concealment. It takes the slot of another TCN-GRU copy. **Later:** separate position and velocity encoders with late fusion, conditional on a reproducible motion-specific error pattern. No additional family is needed this cycle.

### Q9. Optimization

Proposed common recipe: AdamW, peak learning rate 0.001, weight decay 0.0001, global gradient-norm clip 1, batch 64; warm up over the first epoch, then cosine decay over a common 20-epoch ceiling. Keep catalog dropout for 49 and 53. Define an epoch as the same fixed number of parent draws across arms, using the gate-on train count to set the budget. Evaluate each epoch, retain the best feasible checkpoint under Q10 and stop after four epochs without improvement. If none qualifies, report failure. Thirty passes over six materialized rows per parent would allow roughly nine times as many updates as twenty parent-budget epochs. Stop on validation progress rather than exhausting synthetic rows.

### Q10. Ensemble and threshold

Rank **equal-weight mean**, then 2-of-3, AND, cascade. The mean retains evidence seen by only one member. Voting requires three individually credible members. AND historically traded away thefts (49+53 at 0.92 reached only 67.2% recall). Consider a cascade only under a measured latency constraint.

Default to 49+53. Compare the best single and at most two predefined equal means (49+53 and 49+graph), with matched training recipes. Use one common development seed, then two extra seeds of the selected anchor configuration to check stability; do not select the luckiest seed. For each epoch use the empirical score thresholds on development validation, minimizing clip FPR subject to recall ≥75%; break ties by higher recall, then earlier epoch. Use a fixed stratified subdivision of validation for final threshold setting, separate from epoch and architecture comparison. Report threshold sensitivity and the complete support on each subdivision. Freeze members, temperatures, threshold and session aggregation before the single test readout.

### Q11. Calibration

Yes for unlike members: fit one positive scalar temperature per member on its real development-validation logits by binary log loss before averaging. Never fit on test. Temperature does not change a single member's ranking and cannot correct store prevalence by itself. Keep equal ensemble weights and use the separate threshold subset from Q10.

### Q12. Store false alarms

Prioritize mining after the gate ablation. Proposed trigger: 500 distinct, human-confirmed, sanity-passing false-alarm interactions from several cameras and days would displace further architecture work. Keep at most one training example per mined interaction per epoch. Label employee actions, cart/basket placements, carried goods and own-item gestures separately for analysis. Exclude ambiguous ownership from verified negatives. Reserve separate store days for evaluation and collect representative unalerted interactions and independently ascertained thefts. An alarm-only sample cannot estimate recall or session FPR.

### Q13. Three leakage checks

1. Hash original parents and assign each UID once before making windows or variants. Check exact duplicates across splits.
2. Respect the chosen clip split even where adjacent actions share a recording. Measure performance by camera/person where available and validate generalization on fresh store days.
3. Keep mining, epoch choice, threshold fitting and final replay on their assigned data. Repeatedly trying ensembles against reported test errors turns that test into development data.

### Q14. Operating points

These are proposed ceilings, not measured results. Require at least 75% recall at both points. Illustrate five decisions per interaction, treating the clip FP as a hypothetical per-decision probability. Independence gives 1 − (1 − p)⁵. Overlap creates dependence, and native decisions can have a different marginal FP rate.

| Point | Maximum curated clip FP | Illustrative false interactions per 1,000 | Decision |
|---|---:|---:|---|
| Research | 1.00% | 49.0 | Continue if paired gains persist on replay. |
| Deployment | 0.20% | 9.96 | Require measured store FP ≤10/1,000 and measured end-to-end theft recall ≥75%. |

For context, 2.19% gives about 105/1,000 under those assumptions. The old 0.01% target would produce only 0.16 expected false clips among about 1,555 negatives. Even zero observed gives an approximate one-sided 95% upper limit of 3/1,555 ≈ 0.19%. Do not use this test set to certify 0.01%.

### Q15. Three mandatory ablations

Compare raw sanity on/off without augmentation; bounded augmentation on/off with sanity on; and mined versus ordinary negative draws with sanity on and augmentation off. All three use 49 and the same reference arm. The third waits for verified store negatives. Measure false-alarm overlap and thefts lost as well as aggregate rates. A four-cell catalog sweep and a five-copy expansion before these comparisons consume compute without resolving the cause of errors.

### Q16. If sanity fails to reduce FP

At matched recall on identical passing inputs, a null result redirects attention to legitimate shopping movements resembling concealment. Examine paired discordant alarms on 2, 3 and 4 and on real sessions. If both models fire on clean basket placements, prioritize the mined-negative arm. If alarms cluster on ordinary windows far from the labeled gesture, prioritize interval supervision. Retain the geometric gate for input quality pending its separate coverage audit.

### Q17. Category mix

Use the preflight prior to describe curated data. Of 4,173 positives, 3,808 are category 6 (about 91%). Retain every accepted category-6 parent, and target **85% of positive draws from 6 and 15% from 14**, rotating shuffled parents across epochs. This modestly reduces staged-gesture dominance. Halving unique category-6 parents discards roughly 1,904 examples; the effect on recall is unknown, with greatest risk on uncommon viewpoints. Additional staged clips are justified only if a learning curve on distinct actors/cameras shows continued gains.

Within negative draws, assign 50% to pooled 2/3/4 and 50% to the remainder, sampling in proportion to real train-parent counts within each pool. This raises look-alike exposure from roughly 35% of passing negatives. Keep staff 7/10/13, cap walking 0/5 through this pool allocation, and retain 8/10/11/12 in a pooled rare-negative stratum with no oversampling or per-ID performance claim. ID 11 has zero passing examples. In the mining arm replace one fifth of ordinary negative draws with verified store negatives, drawn within the same broad pools where labels permit. Log realized category counts. Expand real examples of 2/3/4 and staff activities before making extra staged positives.

### Q18. Exact runs and seeds

Section 3 is the run manifest. Jobs 1–5 share an anchor and one seed; job 6 is a controlled architecture comparison. Jobs 7–8 are conditional on annotated gestures and unresolved window errors. Jobs 9–10 audit seed sensitivity for the chosen 49 recipe. New seeds verify a decision and do not increase ensemble size.

### Q19. Binary cells

| Existing cell | Decision |
|---|---|
| bin_full | Run a revised baseline using the full category map everywhere. Preserve the 4:1 parent draw ratio. |
| bin_full_hardened | Replace its bundled 6:1 ratio, asymmetric loss and augmentation boosts with a mining-only comparison at 4:1, ordinary binary loss and identical class map. |
| bin_filtered | Drop. Deleting gaps misrepresents the live clock. |
| bin_filtered_hardened | Drop. Its rare-category exclusion also makes the old hardened comparison uninterpretable. |

Add explicit factors for training gate, bounded augmentation and window-label policy. A gate comparison cannot change the loss, split membership of common parents, features, category map, draw quotas or update budget. A mined-negative comparison cannot also change augmentation. Never promote a combination of individually successful factors without testing that combination.

### Q20. Other decisions

**Additional recommendation**

- Replay a saved live buffer through both feature builders intended for the candidate and compare timestamps, masks, velocities and scores. A mismatch invalidates the offline benchmark. If all outputs agree within recorded numerical tolerances, this explanation for a replay discrepancy loses support.

**Owner inputs that affect execution**

- Are independently confirmed thefts and all interaction denominators available on held-out store days? Without them, stop at shadow evaluation.
- Can reviewers mark the decisive interval reliably? If independent reviewers disagree on whether windows contain it, defer jobs 7–8.

**Skip**

- A 15-way head, tuning the second stage and probability claims based on enriched clips.

### Q21. Smoothing

Leave smoothing off for originals and variants. Let the loss see the small wrist and elbow jitter that survives the raw gate and is present in live buffers. A fast concealment can occupy the same temporal band. The offline HAR smoother has no matching live Stage-1 implementation. Applying it before sanity could hide identity switches; smoothing synthetic noise would also obscure what the augmentation trial measures.

## 3. Campaign you would actually run

All jobs use 96 time steps, a 20-parent-epoch ceiling, four-epoch patience under Q10, and the same pinned 80/10/10 clip split. Seed identifiers below are proposed reproducibility settings. Whole-clip arms share the Q17 sampler and all-category map. Separate rows represent separate jobs.

| Job | Priority | Cell / changed factor | Architecture | Augmentation per parent | Seed |
|---:|---|---|---|---|---:|
| 1 | Must | Full, gate off in training only | 49 | Off | 1 |
| 2 | Must | Full, gate on; common reference | 49 | Off | 1 |
| 3 | Must | Job 2 + augmentation | 49 | Q5 caps of 0–2 | 1 |
| 4 | Must when mining data qualify | Job 2 + mined negatives | 49 | Off | 1 |
| 5 | Must | Job 2, architecture only | 53 | Off | 1 |
| 6 | After ablations | Job 2, architecture only | Eight-joint graph network | Off | 1 |
| 7 | Only if stalled | Native windows, inherited labels | 49 | Off | 1 |
| 8 | Only if stalled | Job 7, interval-based labels | 49 | Off | 1 |
| 9 | Finalist verification | Repeat selected gate-on 49 recipe | 49 | As selected | 2 |
| 10 | Finalist verification | Same as job 9 | 49 | As selected | 3 |

Only job 2 pairs with 5 or 6 for the planned ensemble comparison. Jobs 3 and 4 may win as singles. If a window candidate wins, nominate its seed-1 model by the same rule and audit it with jobs 9–10. Preserve the actual deployed pair as a frozen comparator throughout.

**Do not run**

- Multiclass, compact-pose cells, the historical hardened bundle, production smoothing or a catalog-wide sweep.
- Fifteen fixed augmentations, five copies as independent evidence, or synthetic validation/test examples.
- A fresh seed sweep for every ensemble or a low-recall AND threshold.

## 4. What changes relative to today

| Component | Change and reason |
|---|---|
| Sanity | Wire §3.4 into the candidate trainer, unchanged numerically, on raw real and transformed poses. Today only the offline preflight provides these counts. |
| Smoothing | Keep raw passing motion in Stage-1. Fast gestures and live parity take priority. |
| Features | Use the full grid, finite flags and elapsed-time-aware differences after temporal sampling. This removes velocity artifacts at padding and gaps. |
| Checkpoint | Replace validation accuracy with minimum validation FPR at recall ≥75%. |
| Threshold | Use separate real validation data to choose the final threshold and freeze it before replay/test. |
| Ensemble | Compare the deployed 48+49 against a small prespecified search led by 49+53; retain a single if averaging offers no gain. |
| Balance | Set positive parent draws to 20% in every arm; keep observed prevalence for evaluation. |
| Category 6 | Keep all passing parents available and allot 85% of positive draws to 6. Expand hard shopping negatives through actual store events. |

## 5. Execution plan

S/M/L indicate relative effort. The schedule assumes up to two concurrent jobs and access to labeled store interactions; runtime has not been benchmarked.

| Week | Effort | Work and decision |
|---|---|---|
| 1 | M | Freeze manifest, real-only splits, mask/time preprocessing and store interaction definition. Begin independent store collection. Pin passing UIDs first and assign additional failing UIDs to folds independently so job 1 cannot alter anyone else's evaluation set. |
| 2 | M | Run 1 and 2 together. Review gate reachability, validation error pairs and camera strata. Replay frozen 48+49 on the same sessions. |
| 3 | L | Run 3 and 4 when mining labels qualify. If they are delayed, run 5 alongside 3 and hold the mining decision open. |
| 4 | M | Finish 5 and, after the three ablations, run 6. Compare predefined candidates and their false-alarm overlap. |
| 5 | L | Run 7 and 8 only if native replay is the bottleneck and annotations exist. Otherwise use the week for independent store labeling. |
| 6 | M | Verify finalist across seeds, freeze its threshold, then open the final curated test and held-out session replay once. |

**Stop metric:** if no candidate reaches 75% measured end-to-end theft recall on development replay at ≤10 false sessions per 1,000 legitimate interactions, stop promotion. Continue data collection or the targeted conditional experiment. If store labels are missing, the release decision remains open.

## 6. Acceptance

1. **Curated paired readout.** Lock the gate-on/off checkpoints and validation thresholds before testing. For the fixed-recall scientific comparison, also prespecify a descriptive paired ROC readout at 75% recall on the common frozen test. Never deploy a threshold inferred from that curve. Report each model's realized recall, FPR, precision, TP/FP/FN/TN and interval at its locked threshold. Plot both curves and paired uncertainty for the FPR difference. Claim a gate benefit only if a paired 95% interval supports a reduction; otherwise call the result inconclusive or adverse.
2. **Coverage.** Report eligible, passed, scored and alerted counts per category. Raw candidate positives retained are 4,173/4,593 ≈ 90.9%. If each clip were one theft and every failed positive were missed, 75% recall among passing positives would yield only about 68.1% overall. Under that illustration the passing-set requirement becomes about 82.6%. Real sessions can have multiple buffers: measure actual end-to-end recall separately, including gates and abstentions.
3. **Store readout.** Freeze the actual production stride, gating, alert de-duplication and session boundaries. Count each legitimate interaction with any alarm once and each independently verified theft detected once. Report by camera/day, plus pooled counts, precision at observed prevalence, windows per session and uncertainty clustered by store day. Use representative traffic and a separately enumerated theft cohort if thefts are scarce; never derive prevalence from an enriched cohort.
4. **Release.** Require curated recall ≥75% and curated FPR ≤0.20% at the locked threshold. For the store, require the one-sided 95% lower recall bound ≥75% and upper false-session bound ≤10/1,000. A point estimate passing on a small cohort warrants more shadow traffic. The five-decision illustration in Q14 is a planning calculation only. A failed locked test closes this campaign; a revised model needs fresh confirmation.

## 7. Risks and assumptions

- The summary lists 19,717 passing clips; category rows sum to 19,714. Keep 4,173 positives and the reported 15,544 negatives for planning. Reconcile the three UIDs against the manifest before freezing assignments. Never manufacture rows to match totals.
- The code heuristic at this size is 75/12.5/12.5. Pinning 80/10/10 follows owner intent and leaves roughly 417 positives and 1,555 negatives per held-out split. Subdividing validation increases threshold uncertainty. Pool tiny negative categories for stratification and report actual support, including zero.
- Whole-clip duration, staged actors, shared camera views and single-person selection can all inflate curated results. A store with frequent occlusion can have lower coverage even if conditional accuracy rises.
- Categories 3 and 14 can produce near-identical bag motions with opposite labels. Ownership is absent from skeleton XY. If blinded review finds the remaining alarms indistinguishable from verified thefts in pose space, the requested operating point may be unattainable within Stage-1.
- Rates, dates and historical comparisons above come from the supplied brief. Sampling quotas, decision budgets, seeds, statistical gates and schedules are proposed settings. No new training or store result has been measured.
