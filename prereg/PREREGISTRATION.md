# Preregistration — Identity of synthetic samples under extreme long-tail generation (InsectSet459)

*Draft for OSF. Post before running GPU_PLAN stage D (generators). Fill in date and link.*
**Date posted:** ____ **OSF link:** ____ **Code commit at posting:** ____

## 1. What has already been seen (disclosure)
- Every v1 result in the rejected SPL submission (SPL-48836-2026), including SIPR by tier on the
  v1 OT-CFM cache and the v1 downstream table (Validation split).
- One v2 analysis of the **v1** synthetic cache with the **v1** oracle seeds: judge-normalised
  identity rSIPR ≈ 0.92–0.98 (Tier 1) vs 0.38–0.48 (Tier 4) (`results/analysis/v1_reproduce.json`;
  computed with chunk-pooled real accuracy, i.e. before the species-weighted definition in §4).
- Results of stages A–C (benchmarks, judges, instrument controls), posted after them: four
  supervised judges at Validation recording macro-F1 0.570–0.579; instrument controls built from
  one half of the Validation recordings (split within species) with the other half as the
  fidelity reference; label-swap rSIPR ≈ 1 − p on all five judges; pooled MMD²/FD/PRDC identical
  across all label swaps and shuffles. The EcoSoundSet (stage H) metadata was inspected to fix
  the selection rule below. EcoSoundSet judges and instrument controls (the analogue of stages
  B–C) may have been run before posting; no EcoSoundSet generator has been trained. No v2
  generator, no scarcity run, no v2 downstream run, and **no test-split data** has been seen.

## 2. Hypotheses
| ID | Hypothesis | Primary measure |
|---|---|---|
| H1 | Judge-normalised identity of synthetic samples is lower in data-poor tiers | rSIPR_T (Tier 4 vs Tier 1), GEE source × tier interaction |
| H2 | **On the same species, reducing per-species training data reduces synthetic identity** (controlled scarcity) | rSIPR on the scarcity species (rule E: Tier-1 species with ≥ 100 train recordings, up to 60; 36 qualify) at n ∈ {full, 100, 30, 10} recordings |
| H3 | Pooled fidelity metrics are insensitive to identity loss | MMD²/FD/PRDC on label-swap controls vs identity metrics |
| H4 | Class-adaptive selection removes the tail starvation caused by global confidence filtering | species with zero used samples; Tier-4 recording F1 |
| H5 | Generative augmentation does not exceed SpecAugment on Tier-4 recording-level macro-F1 | Δ F1 (best generative config − SpecAugment) |

## 3. Design (fixed)
- Data: InsectSet459 official splits; 48 kHz, 128 mel bands 0–24 kHz, 5 s windows, 50% overlap.
  Normalisation chosen by rule B1 (`spl/select.py`). **Test split opened once**, after the freeze.
- Tiers: v1 thresholds on training chunk counts (≤118 / ≤250 / ≤600 / >600) → 115/145/126/73
  species. Equal-size quartiles reported as a robustness check.
- Judges and roles: EfficientNetV2-S seeds 0/1/2 (s0 = SIPR, s1 = filter, s2 = generator probe),
  ConvNeXt-T (SIPR, 2nd architecture), kNN on a label-free BYOL encoder (SIPR). Filtering never uses
  a SIPR-only judge; downstream classifiers are separate models.
- Generators: one shared U-Net (width by rule A); families OT-CFM (minibatch OT), v-prediction
  diffusion (DDIM), CVAE, GAN; matched GPU-hours; LR by rule D1; 3 seeds each.
  **Competence gate:** a family whose best screen run has probe SIPR(T1) < ½ the probe judge's real
  T1 accuracy is reported as "failed to train", not as identity collapse.
- Scarcity (H2): species, levels and nesting by rule E; everything else in the corpus unchanged.
- Downstream: EfficientNetV2-S, 20 epochs, selection by Validation recording macro-F1; conditions
  and dose grid in `spl/jobs.py`; G2 configurations by rule G1.

- **Replication (stage H):** EcoSoundSet (Zenodo 10.5281/zenodo.15043893), single-taxon insect
  segments (Orthoptera, Hemiptera), taxa with ≥ 4 train / ≥ 1 val / ≥ 1 test segments (84 taxa),
  official splits; same front end (hop 816 → 4 s = 235 frames); tiers = train-count quartiles. All
  decisions carried over from InsectSet459 unchanged (width, normalisation, best family and LR).
  Judges: EffNetV2-S ×3, ConvNeXt-T, kNN-SSL. Best family × 2 seeds × 3 caches. Scarcity: Tier-1
  taxa with ≥ 30 train recordings, n ∈ {10, 3}, 2 seeds; same primary test as H2, reported as
  replication (not a separate confirmatory claim).

## 4. Analysis plan
- **Definitions.** For judge J and tier T: SIPR_T = Σ_c correct_syn(c) / Σ_c n_syn(c);
  Acc_T = Σ_c n_syn(c)·acc_real(c) / Σ_c n_syn(c), i.e. real Validation accuracy per species,
  averaged with the same species weights as SIPR (chunk-pooled accuracy is reported alongside);
  rSIPR_T = SIPR_T / Acc_T. Correct = top-1 argmax over all 459 classes.
- **Primary test for H2:** paired difference in rSIPR (judge s0) between n=10 and full, over the scarcity
  species and 3 generator seeds; hierarchical bootstrap (generator seed → species), two-sided,
  α = 0.05. Reported for every SIPR judge; the claim is made only if it holds for at least 2 of 3
  judge families (EffNet, ConvNeXt, kNN).
- **H1:** rSIPR per tier with species-cluster bootstrap CIs; GEE logistic, correct ~ source × tier,
  clustered by species, Wald test of the interaction terms.
- **H3:** controls table (`spl/eval/controls.py`); prediction: pooled MMD² and FD unchanged within
  their real-vs-real floor across swap_p ∈ {10…50}%, identity metrics decreasing ≈ linearly in p.
- **H5 (primary downstream):** Tier-4 recording macro-F1, best generative config − SpecAugment,
  paired by classifier seed, hierarchical bootstrap over 3 synthetic caches × 4 seeds; TOST margin
  ±0.01 F1 (≈ one seed-to-seed SD in v1). Secondary comparisons Holm-corrected.
- Texture vs identity (WS2c): partial-noise round-trip curves and CAS (train-on-synthetic, test on
  real Validation vs matched-n real) are reported descriptively with CIs.
- Real-vs-synthetic discriminator AUC per tier (logistic probe on label-free embeddings, species-
  grouped 5-fold CV, real-vs-real floor), reported descriptively.
- Robustness: recordist-disjoint real subset; full-band subset (real recordings ≥ 48 kHz, since
  lower-rate recordings have an empty 22–24 kHz band and are over-represented in Tier 4: 64% vs
  43–52%); active-chunk subset; quartile tiers; second EfficientNet/ConvNeXt/kNN judges.

## 5. Pre-committed framing
- If H2 holds → "identity loss scales with per-species scarcity; fidelity metrics miss it."
- If H2 fails (flat rSIPR across n) → "a uniform identity deficit invisible to fidelity metrics;
  tail harm comes from filtering/starvation." Both are reported; neither branch is tuned toward.

## 6. Deviations
Any change after posting is logged here with date and reason, and reported in the paper.

- **2026-11-13, D1 (before any screen run finished).** Matched compute is enforced by step count:
  each family trains for budget ÷ its solo step time (from the bench) steps. The wall-clock cap,
  previously 1.3 × budget, was binding when three jobs shared the GPU (≈ 0.94 s/step vs the solo
  rate), which would have made compute depend on job scheduling. The cap is now 4 × budget, a
  hang guard only. The three affected runs (OT-CFM screen, stopped at ≈ 1,000 steps, no
  selection made) were discarded and re-run from scratch; their partial logs are kept as
  `results/v2/logs/D1__*.aborted_contention.log`.

*This file is frozen as timestamped (OpenTimestamps proof `prereg/PREREGISTRATION.md.ots`). Every
later deviation is logged, dated, in `prereg/DEVIATIONS.md`; this file is never edited again.*
