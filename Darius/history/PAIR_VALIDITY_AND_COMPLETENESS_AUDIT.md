# JOVIS pair validity, radiation, and completeness audit

Audit date: 2026-11-24 (Europe/Bucharest)

## Verdict

The 176-pair strict catalogue is exactly reproducible from the current official
PDS archive and is the largest catalogue under its declared rules:

- physical JunoCam `M` methane and `C` RGB RDR products;
- target `JUPITER`;
- perijove 1 through 46 only;
- spacecraft altitude below 60,000 km;
- nearest same-orbit RGB acquisition within 180 seconds;
- no `content free` observations; and
- highest product version/newest archive copy after deduplication.

All 176 released keys exactly match an independent recomputation from all 36
official JunoCam index volumes. There are no missing or unexpected strict-core
pairs.

This does **not** mean all 176 are already training-ready. The correct status is:

- 176 metadata-valid, radiation-conservative source pairs;
- 170 passed raw calibrated-pixel QC;
- six quarantined for 2.9–5.9% methane saturation; and
- the 170 raw-pass pairs still require completed projection, overlap, and
  cross-spectral registration review.

## Archive completeness

The official PDS directory available on the audit date ends at
`JNOJNC_0036`, archived on 2026-11-11. The audit scanned indexes 1–36:

- 42,849 RDR index rows;
- 41,971 products after version/volume deduplication;
- 10,193 Jupiter-targeted physical methane (`M`) products; and
- 16,032 Jupiter-targeted color (`C`) products.

The strict 176-pair set contains 176 unique methane products, 162 unique RGB
partners, and 42 independent orbits between PJ1 and PJ46.

## Identity and integrity checks

For the strict core:

- every pair has the correct target, orbit, and physical filter identity;
- every recomputed time gap agrees with official label times;
- all 176 pair records have `pair_status=validated`;
- all 176 methane and RGB pixel audits have status `measured`;
- all 338 unique downloaded RDR payloads are verified against official PDS
  byte counts and MD5 values; and
- the 170-pass plus six-quarantine raw-QC partition exactly covers all 176
  strict pairs.

The products are therefore authentic and internally consistent. Actual spatial
correspondence is a separate Phase 4 test because RGB and methane are nearby,
not simultaneous, acquisitions.

## Radiation finding

PJ1–PJ46 is a defensible **no-documented-damage core**, not proof that the
detector experienced literally zero accumulated radiation effects. NASA states
that JunoCam operated normally through the first 34 orbits and began showing
hints of radiation damage during orbit 47; by orbit 56 nearly all images were
corrupted. Therefore:

- all 176 strict pairs precede the first documented symptoms;
- 42 otherwise pairable PJ47–PJ56 observations remain excluded;
- 90 post-anneal PJ57–PJ73 observations remain outside the core because the
  camera had already experienced damage, even when individual images look
  restored; and
- the six strict-core quarantines are saturation cases, not radiation-era
  cases.

Use the phrase `pre-documented-damage` or `no documented JunoCam degradation`,
not an absolute claim of `radiation-free`.

## Is 176 the largest possible number?

### Under the current strict scientific definition: yes

The audit independently recomputed exactly 176 pairs. Increasing the time gap
beyond 180 seconds does not add another sub-60,000 km methane observation; the
limiting choice is the altitude/resolution cutoff, not the time window.

### In the radiation-safe archive overall: no

Nearest same-orbit RGB pairs within 180 seconds are available in these counts:

| Methane altitude limit | Independent methane/RGB pairs | Approximate best-case nadir scale at limit |
|---:|---:|---:|
| 20,000 km | 69 | 13.5 km/pixel |
| 40,000 km | 128 | 26.9 km/pixel |
| 60,000 km | **176** | 40.4 km/pixel |
| 100,000 km | **213** | 67.3 km/pixel |
| 200,000 km | **363** | 134.5 km/pixel |
| No altitude limit | **4,157** | unbounded/usually unsuitable |

The scale estimates use JunoCam's center-field IFOV of 672.7 microradians and
are optimistic nadir values; off-nadir sampling is worse. At 100,000 km, a
1,800 km vortex is approximately 27 pixels across at nadir. At 200,000 km it is
only approximately 13 pixels. The unrestricted 4,157-pair universe contains
many distant context observations and should not be called a high-resolution
vortex-detection dataset.

Recommended interpretation:

- retain the 60,000 km set as the high-resolution supervised core;
- audit the additional 37 pairs between 60,000 and 100,000 km as a separate
  medium-resolution supervised/robustness tier; and
- use the additional pairs up to 200,000 km primarily for cross-modal
  self-supervision or large-vortex experiments unless empirical resolution
  tests justify more.

## Alternative RGB partners

The strict core contains 312 time-eligible RGB/methane combinations for 176
unique methane observations. Of the 176 methane observations, 118 have multiple
RGB candidates within 180 seconds.

The released catalogue chooses the nearest RGB frame in time. This is
reproducible but does not prove it is the partner with the greatest projected
overlap or smallest registration residual. Phase 4 should therefore test
alternate RGB partners for any primary pair that fails overlap or registration.
This can salvage observations, but it cannot increase the number of independent
strict methane observations beyond 176.

The 45 pre-damage `H`/`P` map-product pairs are derived maps, not 45 additional
independent physical observations. They may be useful as projection references
but must be deduplicated against their source `M`/`C` observations.

## Phase 4 caveat

At the audit snapshot, 31 of 170 raw-pass primary pairs had terminal geometry
results: three `pass` and 28 `review`. That review count is provisional:

- 21/31 pass the primary overlap plus phase-correlation gate;
- only 3/31 pass the unconstrained ECC gate; and
- 18/31 are held solely because ECC diverged despite a primary shift of at most
  two pixels.

Because RGB and methane appearance differs physically, unconstrained ECC can
converge to an unrelated optimum. It should remain a diagnostic, not the sole
hard rejection reason, until checked against bounded mutual-information or
feature-based registration and visual controls. The pipeline was changed to
retain a compact four-band product for both pass and review outcomes so these
cases can be re-audited without repeating ISIS projection. Earlier review cases
will need one reprocessing pass because their temporary mosaics were cleaned
before this preservation change.

## Required next actions

1. Finish Phase 4 for the 170 raw-pass primary pairs.
2. Reclassify ECC-only reviews using a bounded cross-modal estimator and visual
   controls; do not treat the current 28 reviews as unusable yet.
3. For genuine overlap/registration failures, process alternate RGB partners
   from `phase4_alternate_rgb_candidates.csv`.
4. Raw-QC and project the 37 additional pre-damage pairs below 100,000 km as a
   separate medium-resolution tier.
5. Freeze the final usable-pair manifest before orbit-grouped splitting or
   model training.

## Machine-readable outputs

- `phase4_pair_completeness_audit.json`
- `phase4_pair_threshold_sensitivity.csv`
- `phase4_pre_damage_pair_universe.csv`
- `phase4_alternate_rgb_candidates.csv`
