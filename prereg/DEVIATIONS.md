# Deviations after the timestamp of PREREGISTRATION.md

Each entry: date, what changed, why, and which results it can affect.

- **2026-11-13 (before any D1 run finished; no D2 run started). Added, exploratory:** D4 convergence
  check — the best family (rule D1) trained for 4 × the D2 budget (20 GPU-h), seed 0, sampled and
  analysed exactly like a D2 cache. Purpose: test whether identity (rSIPR per tier) changes with 4×
  more training. Reported as exploratory; it does not enter any confirmatory test or selection rule.

- **2026-11-13 (before any D1 run finished). Added, exploratory:** D5 class-count check (R3 #1: class
  count vs per-class scarcity). The best family, same LR, same step budget as D2, 3 seeds, trained on
  only K classes: K = the rule-E scarcity species alone, and K = 150 (those species + a fixed random
  draw, rng seed 0, of the others). rSIPR on the scarcity species vs the 459-class D2 models
  (`scar_full`), same sampling seeds, same test code as H2 (`spl.eval.scarcity --prefix kcls_K`),
  reported two-sided as estimates with CIs. Known confound, stated in advance: at fixed total steps a
  smaller K means more updates per class; a null (no change) is therefore the more informative outcome.
- **2026-11-13. Added, exploratory:** D6 guidance sweep (R1.1: hyperparameters). If the best family uses
  classifier-free guidance, its D2 seed-0 model is also sampled at cfg_w ∈ {1, 1.5, 3, 4} (D2 default 2)
  and analysed like any cache. Not used for any selection; the D2 default stays the confirmatory setting.
- **2026-11-13. Bug fix, no result affected:** the generator probe assumed its classes in fixed tier order;
  with a class subset it would crash. Tiers are now looked up per class (identical for full-class runs).

- **2026-11-13 (before any stage-H model). Stage H data source corrected:** the selection rule is
  unchanged, but it is now applied to the metadata CSVs of the Zenodo record itself (10.5281/zenodo.15043893,
  v1.0), the only version whose segment file names match the released audio (`Split recordings.zip`). The
  counts in §3 (84 taxa, 26,176 segments) came from a different metadata version with no matching audio.
  616 of 29,606 segments have no public audio (the encrypted, unlicensed sub-archive) and are dropped before
  the rule is applied. Result: 74 taxa, 18,309 segments (train 10,947 / val 3,632 / test 3,730), 174×
  imbalance. Licences are mixed (CC BY 4.0, CC BY-NC 4.0, CC BY-NC-ND 4.0); derived features of
  NC-ND audio are not redistributed, and the paper states the licences per subset.

- **2026-11-13 ~17:20 IST — competence gate made operational; definition pinned AFTER seeing OT-CFM's screen.**
  The prereg defines the gate as "probe SIPR(T1) < ½ the probe judge's real T1 accuracy" but does not say
  over which T1 species the real accuracy is taken, and `spl/select.py` did not yet compute it. Pinned
  definition (primary): the probe judge's (EffNetV2-S s2) real Validation accuracy on the SAME 15 T1 probe
  species, species-weighted — the rSIPR convention of §4 (numerator and denominator over the same species
  mix). Threshold 0.329. Secondary, reported alongside: chunk accuracy over all T1 species, threshold 0.348.
  **Disclosure:** this was fixed after the three OT-CFM screen runs had finished (best probe SIPR(T1) =
  0.340), which passes the primary and fails the secondary definition; the diffusion, GAN and CVAE screens
  had not finished. Both outcomes are reported for every family. The gate is a reporting label only; it
  enters no selection rule (rule D1 picks LRs and the best family by probe SIPR, unchanged). The screen is
  1 GPU-h per run; the same gate is also reported, as a secondary record, on the 5 GPU-h D2 runs.

- **2026-11-13 ~18:00 IST (before any stage-H model finished). Stage H recording unit:** EcoSoundSet field
  recordings can contain several taxa (one taxon per selected segment), which the recording-level metrics
  (one label per recording) cannot score. The recording-level unit on EcoSoundSet is therefore a *taxon track*
  — one taxon's segments within one recording (train 1,501 / val 516 / test 619 tracks from 1,318 / 431 / 582
  recordings). Everything that must keep data apart uses the PHYSICAL recording: the official splits are
  disjoint by recording (verified: no shared recording), control half A and reference half B are split by
  physical recording, balanced per taxon (no shared recording), and fidelity's reference excludes the
  physical source recordings. InsectSet459 (one species per recording) is unaffected. Consequences: controls
  cover the 60 taxa with ≥ 2 validation recordings; 12 Tier-1 taxa meet the H scarcity rule (≥ 30 train
  recordings). The first H judge runs crashed on the mixed-label check before producing any result.
- **2026-11-13. Infrastructure, no result affected:** GPU jobs from concurrent queues ran the GPU out of
  memory (one D1 CVAE screen run, LR 1e-4, crashed at start-up). The queues now share a VRAM reservation
  ledger; the crashed run is re-run unchanged from scratch.

- **2026-11-14 (after the D1 screen; before any D2 CVAE run). Added, exploratory:** CVAE conditioning
  diagnostic (`spl/eval/cvae_diag.py`, R1.1 "implementation failure or inherent limitation?"). All three CVAE
  screen runs had probe identity exactly 0. On the LR 1e-4 screen checkpoint (80 species, 10 real chunks
  each): real 0.52, reconstruction decode(μ(x,y), y) 0.12, reconstruction with a WRONG label 0.09, prior
  sample 0.00 (EffNetV2-S s0; ConvNeXt-T 0.54 / 0.13 / 0.08 / 0.00); changing only the label changes the
  output by 12%. Reading: identity is carried by the latent, not the label — the decoder largely ignores its
  conditioning (a known CVAE failure mode), not a broken pipeline. Caveat: the 1 GPU-h screen ends before the
  20,000-step KL warm-up does (β = 0.41 at the end). The same diagnostic runs on the three D2 CVAE runs
  (warm-up complete) and is reported as exploratory; no selection depends on it.

- **2026-11-16. Infrastructure, no result affected:** the server rebooted (all processes stopped around
  2026-11-15 06:30 IST, discovered 2026-11-16). The jobs running then left no result and are re-run
  unchanged from scratch. Generator checkpoints did not hold optimiser state, so the two interrupted training
  runs (D4 diffusion 4× budget, at step 10,623; D5 K = 36 seed 0, at step 39,825) restart from step 0.
  Generator training is now resumable (`spl/gen/train.py`): `last.pt` also stores the optimiser
  states, EMA counter, step and the data-order and torch/CUDA RNG states, and a relaunched run with identical
  arguments continues from it. Checked: a run killed at step 20 and resumed matches an uninterrupted run to
  ≈ 3·10⁻⁶ in every weight (GPU kernel nondeterminism). Every resume is listed in the run record ("resumed").

- **2026-11-22 (AFTER seeing the D4 seed-0 result). Added, exploratory:** D4b convergence replication.
  The D4 run (diffusion, 4× the D2 step budget, seed 0) had rare-tier identity at the real-data level
  (T4 rSIPR 1.09 [0.95, 1.26] EffNet, 1.05 ConvNeXt, 1.03 kNN, against 0.37–0.46 for the three D2 seeds),
  while every fidelity metric was unchanged or slightly worse (FD all 12.0 vs 9.8–10.3; T4 MMD² 0.0099 vs
  0.0088–0.0107; discriminator AUC 0.89 vs 0.90–0.91). Because this changes how H1 is interpreted (the tier
  gap at the matched budget is recoverable with compute), and rests on one seed, we add 4× runs for seeds
  1 and 2 and a 2× run for seed 0 (same steps rule, same sampling seeds as the paired D2 samples). This
  addition was chosen after the result was seen and is reported as such; the pre-registered H1 test
  (matched budget) is unchanged.

- **2026-11-22 (after the D4 seed-0 result). Added, exploratory:** G2L, the downstream test with the
  4×-budget models. Question: do samples from a generator whose tail identity recovered (D4) help the tail
  classifier more than samples from the matched-budget generator, which fidelity metrics cannot tell apart?
  Design is G2 with only the bank's source changed: 500 samples per T3/T4 species from D4 4× seed c
  (same sampling seed 1000 + c as G2's bank c), the same filter judge, strategies, doses, the rule-g1
  configurations, 4 classifier seeds and run settings; paired with G2 by (cache, classifier seed,
  configuration). Non-generative baselines are shared with G2.

- **2026-11-29. Corrections to entries above (original text left in place):**
  (a) 2026-11-22 D4b/G2L: "every fidelity metric unchanged or slightly worse" / "fidelity metrics cannot tell
  apart" is too strong. Across 3 seeds each, pooled FD is consistently worse at 4× (12.0–12.7 vs 9.8–10.3) and
  MMD² too (0.0111–0.0120 vs 0.0088–0.0089); recall, precision and discriminator AUC are about the same. Correct
  statement: fidelity does not improve while rare-tier identity does. (b) T4 rSIPR reaches ≈ 1 at 4×, but the
  tier interaction remains significant for most judges (T1 ≈ 1.27 vs T4 ≈ 1.04); the gap narrows, it does not
  vanish. (c) 2026-11-16: the stop time "around 06:30" is inferred from the last log write; the exact time
  of the reboot/stop is not known. The ≈ 3·10⁻⁶ resume comparison was made for diffusion only; GAN, CVAE and
  OT-CFM were only checked to resume and finish. (d) 2026-11-23, not logged then: the D2__gan__s1 entry in the
  shared VRAM ledger was lowered by hand from 17.49 to 16.4 GB so a third job could start. Scheduling only.
- **2026-11-29. Added, exploratory (after seeing D4/D4b):** tier-wise memorisation check, nearest own-species
  train chunk in SSL space. InsectSet T4 share below the real 1st percentile: 0.07% (1×), 0.09–0.21% (4×), but
  the median distance falls below held-out real (0.133–0.142 vs 0.151; 1× 0.180) and within-class diversity
  falls (0.299 → 0.239–0.256). EcoSoundSet T4: 12–13% below the real 1st percentile, i.e. near-copying there.

- **2026-11-30 (AFTER seeing the H2 result and D4/D4b). Added, exploratory:** two scarcity controls. Reason: the
  generators sample the corpus at natural frequency, so cutting the 36 species to n = 10 recordings also cut their
  training exposure about 12.7× (mean, over the fixed number of steps), and D4 showed that rare-tier identity depends on compute. H2 as pre-registered
  therefore does not separate fewer recordings from fewer exposures.
  (i) **E2, exposure-matched:** n = 10, each reduced species' chunks repeated to its full chunk count, 1× steps,
  3 seeds; paired with `scar_full`. (ii) **E3, 4× budget:** n = 10, natural sampling, 4× steps, 3 seeds, paired with
  the existing 4× full-data runs on the same species (`scarL_full`). Same test code as H2
  (`spl.eval.scarcity --prefix`), same judges, two-sided estimates with CIs. Readings fixed in advance: if the E2
  loss stays near H2's (−0.56 to −0.74 rSIPR), recordings rather than exposures drive it; if E2 removes most of it, the loss
  is an exposure effect and the paper says so, and H2's headline is stated as "at matched budget and natural sampling".
  E3 says whether the loss survives 4× compute. All outcomes are reported; the pre-registered H2 test is unchanged.
- **2026-11-30. Added, exploratory (after seeing F1 CAS):** F2, CAS with the recipe of F1 for the three 4× diffusion
  models and for diffusion seed 0 sampled at guidance w = 1. Reason: rSIPR and CAS disagree across families. Diffusion
  has the higher rSIPR (T1 ≈ 1.2) but the lower CAS (T1 recording F1 ≈ 0.21–0.22 vs OT-CFM ≈ 0.49–0.52, matched-n real ≈
  0.66–0.68), so a high rSIPR does not by itself mean samples are useful for training. All four runs are reported.
- **2026-11-30. Infrastructure, no result affected:** the E2/E3 queue is started with `--vram-budget 52`, because
  classifiers reserve 12 GB but use about 7; the check on actually free GPU memory stays on. Scheduling only.
- **2026-12-01 (before running it). Added, exploratory:** classifier-free acoustic identity check (R2 ¶3; no human expert is
  available). Features per chunk, fixed here, no learning: time-mean and time-std of the log-mel (128 + 128) and, for the per-frame mean
  energy, its log modulation spectrum up to the frame Nyquist (64 log-power values, mean removed). Each block is z-scored per
  dimension on the train split (block-weight 1/sqrt(dim)). "Species centroid" = mean over ≤ 300 train chunks (rng 0); score = own species
  in the 10 nearest of 459 centroids (Euclidean), also top-1. Reported per tier as rate(synthetic)/rate(real Validation), same
  species weights as rSIPR, species-bootstrap CI. Sources: OT-CFM and diffusion (3 seeds, k0), diffusion 4× (3 seeds), scar_full and scar_n10
  (3 seeds), plus a label-shuffled copy of diffusion s0 as the null. Read: whether the tier gap and the n = 10 drop also appear without
  a learned judge. A weak feature set (low real accuracy) is a reported outcome, not a reason to change the features.
- **2026-12-11. Result, E3 (exploratory, 4× budget, natural sampling, 3 seeds, paired with scarL_full):** n = 10 − full rSIPR
  EffNet s0 −0.33 [−0.46, −0.20], s1 −0.35, s2 −0.33; ConvNeXt −0.32 [−0.45, −0.19]; kNN −0.43 [−0.59, −0.28]; all p = 5e-5.
  Compared with H2 at 1× (−0.56 to −0.74) the loss shrinks at 4× compute but persists. Read with E2 (loss removed when
  exposure is matched): the loss is one of training exposure, which more compute reduces but does not remove.
- **2026-12-12 (AFTER the test split was opened; before running it). Added, exploratory, validation only:** G2O, the
  downstream study with OT-CFM instead of diffusion. Reason: the preregistered rule chose diffusion (higher probe identity),
  but OT-CFM has the higher CAS (F1), so a reader will ask whether the family that trains better classifiers helps
  downstream. Design: OT-CFM 1× generators, seeds 0–2, banks of 500 per Tier-3/4 species sampled exactly as for diffusion;
  the preregistered winner configuration only (soft weighting, dose 0.25, filter judge effv2s_s1); 3 caches × 4 classifier
  seeds; same classifier recipe; analysed with `spl.eval.downstream` against SpecAugment and paired with G2's diffusion soft.
  Reading fixed now: if OT-CFM soft beats SpecAugment on validation after Holm, the paper says so and the identity ≠ utility
  claim is narrowed to "identity does not predict which family helps"; otherwise it is reported as agreeing with H5.
  The test split is not used (it was opened once, 2026-12-11).
- **2026-12-12 (post hoc, after the test split was opened; validation only; before computing). Added, exploratory:**
  species-level identity vs downstream gain. For each Tier-4 species: identity of its bank samples (SIPR and rSIPR by
  effv2s_s0, mean of the three diffusion banks) and its downstream gain (validation recording F1, mean of the 12
  G2 soft-weighting classifiers minus the mean of the 4 SpecAugment classifiers). Statistic: Spearman ρ over species,
  95% CI by species bootstrap (10,000). Reading fixed now: a CI that excludes 0 with ρ > 0 means identity predicts
  which species benefit, and the paper will say so; otherwise the paper reports that identity does not predict the gain.
  Code: scripts/species_identity_gain.py → results/v2/analysis/species_identity_gain.json.
- **2026-12-12 (before any run). Added, exploratory, validation only: D8, class-balanced generator training.** Reason: E2
  showed the H2 loss is a training-exposure effect; under natural sampling a Tier-4 species is drawn 0.21× as often as under
  uniform species sampling and a Tier-1 species 3.29×, so the mechanism predicts that balancing exposure closes the tier gap at
  the matched budget. Design: the preregistered best family (diffusion), its screened LR, the D2 step budget, 3 seeds, with
  species drawn ∝ n_chunks^α (new `--balance-alpha`, chunks with replacement): α = 0 (uniform over species; primary) and
  α = 0.5 (square-root; secondary). Everything else as D2. Each run: 50 samples per species (cache k0) through the same
  identity / fidelity / memorisation / discriminator analysis as D2, plus CAS. Readouts fixed now: (1) Tier-1 and Tier-4
  rSIPR (EfficientNet s0, mean of 3 seeds, species-bootstrap CI) and the GEE source×tier test, against D2 diffusion; the gap
  "closes" if Tier-4 rSIPR's CI overlaps Tier-1's. (2) Memorisation, co-primary: Tier-4 share of samples closer to a training
  chunk than the 1st percentile of real held-out chunks (scripts/memo_tier.py); above 1% means identity is partly copying
  and the paper says so. (3) CAS and fidelity, descriptive. Follow-up rule fixed now: the arm with the higher mean Tier-4
  rSIPR gets the downstream study on validation (soft weighting, dose 0.25, 3 caches × 4 classifier seeds, as G2O). The test
  split is not used.
- **2026-12-17. Result, D8 (exploratory).** Tier-1 / Tier-4 rSIPR (EffNet s0, seeds 0–2): natural 1.16–1.20 / 0.38–0.41;
  α = 0.5: 1.11–1.14 / 1.04–1.17, GEE source×tier p = 0.49, 0.13, 0.55 (gap closed); α = 0: 0.97–1.00 / 1.64–1.68 (gap
  reversed). Memorisation (co-primary): Tier-4 share closer than the real p1 ≤ 0.03% (α = 0.5), ≤ 0.28% (α = 0), below
  the 1% rule; but Tier-4 median NN distance 0.13–0.14 (α = 0.5) and 0.11 (α = 0) vs 0.151 real, diversity 0.22–0.24 and
  0.20–0.21 vs 0.30 (natural): closer to the training data, as at 4×. Tier-4 CAS 0.14 (α = 0.5), 0.17 (α = 0) vs 0.08.
  By the rule fixed 2026-12-12, α = 0 (higher Tier-4 rSIPR) gets the downstream study: stage G2B, launched now.
- **2026-12-17. Result, G2O (exploratory, validation).** OT-CFM soft − SpecAugment +0.013 [−0.001, +0.028], p_Holm 0.53;
  vs diffusion soft (same config) +0.008 [−0.002, +0.021]. Does not beat SpecAugment; agrees with H5.
- **2026-12-19. Result, G2B (exploratory, validation).** Balanced (α = 0) diffusion, soft weighting − SpecAugment +0.007
  [−0.002, +0.014], p_Holm 0.52. Does not beat SpecAugment, although its Tier-4 rSIPR is the highest of all models.
- **2026-12-19. Analysis bug fixed after the freeze (`spl.eval.stats.compare`).** When both conditions had several synthetic
  caches, the reference side kept only its last cache. Affected: only the "same condition, other generator" comparisons
  (G2L − G2, G2O − G2, G2B − G2), none of which is in the paper or letter. All comparisons with SpecAugment or no
  augmentation (single-cache references, including H5) are bit-identical after the fix. Corrected validation values:
  G2L − G2 soft −0.005, hard −0.001, random +0.010 [−0.002, +0.021] (n.s.); G2O − G2 soft +0.005 [−0.009, +0.022]
  (replaces +0.008 above); G2B − G2 soft −0.001 [−0.010, +0.009]. Test: G2L − G2 all n.s. Regression test added.
- **2026-12-19. Bug fixed, found by the independent checker of the public kit (`verify.py`):** the round trip (WS2c)
  stored unsorted validation row numbers while the loader sorts them, so the "same chunks unmodified" baseline was read
  from other chunks. Samples, labels and judge agreement are unchanged; only the baseline changes: EffNet s0, Tier 1
  0.60 → 0.69, Tier 4 0.64 → 0.53. The earlier reading (the generator's texture costs rare species more) was wrong: at 90% kept,
  agreement is within 0.03 of the unmodified chunks in every tier, for four judges and both families. Fixed in
  `spl/gen/sample.py`; `spl/eval/roundtrip.py` now asserts the row–species match.
- **2026-12-19. Reporting completed before submission.** The paper now also states: the gate read on the full-budget runs (all
  three GAN runs reach the threshold but collapse; OT-CFM well clear); that uniform sampling was the primary balancing variant and
  square-root the secondary one; that EfficientNet s1 (filter) and s2 (generator probe) are also identity judges; and the acoustic
  check for diffusion as well as OT-CFM. No result changed.
- **2026-12-19. Interpretation corrected in the text.** An earlier draft credited synthetic data with the +0.022 test gain of
  "synthetic + SpecAugment" over no augmentation. SpecAugment alone gives +0.044. The paper now reports the matched contrast, synthetic
  data without SpecAugment against real data alone: +0.004 [−0.003, +0.011], equivalent within ±0.01.
- **2026-12-21. Reporting corrected after a check of the letter against the supplement (no result changed).** (1) The bound on the tier
  interaction over all judges is p ≤ 6.0e-12 (kNN, diffusion), not 2.8e-12, which was the OT-CFM maximum. (2) Rule G1 picks one
  configuration, the best of six strategies × three doses in the G1 screen; the unfiltered and hard top-1 rows are its fixed controls.
  The text had said that all three were chosen; the screen is now in the supplement. (3) Diversity of real validation chunks added
  (`scripts/memo_tier.py`). (4) The equivalence of synthetic and real-only training now shows its 90% CI, [−0.0018, +0.0096].
