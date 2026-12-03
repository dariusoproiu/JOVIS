# Phase 3B — mission-wide safe-core expansion and validation

Date: 2026-11-23

## Outcome

The inherited 101-pair CSV was not the full usable archive. The official JunoCam
PDS indexes were scanned across all 36 published volumes, deduplicated, paired,
and split by radiation era.

The conservative training core now contains **176 methane/RGB pairs from
perijoves 1–46**, before the documented onset of the radiation-related camera
problem at perijove 47. All referenced calibrated RDR products were downloaded
and checksum-verified.

This core is valid source data, but a pair is only promoted to final model input
after projection/overlap/registration QC. The manifests intentionally preserve
that distinction.

## Mission-wide selection

| Stage | Count |
|---|---:|
| Raw official RDR index rows | 42,849 |
| Deduplicated RDR products | 41,971 |
| Close methane/RGB candidate pairs | 308 |
| Core: perijove 1–46 | 176 |
| Excluded radiation-damage interval: 47–56 | 42 |
| Post-anneal review-only interval: 57–73 | 90 |
| Qualifying candidates at 74+ under current filters | 0 |

The core spans 42 independent perijoves and contains 162 unique RGB products.
The selection requires a Jupiter methane observation below 60,000 km, rejects
products described as content-free, and chooses the nearest RGB observation in
the same perijove within 180 seconds.

## Archive integrity

| Check | Result |
|---|---:|
| Candidate pair metadata/labels validated | 176 / 176 |
| Unique RDR images downloaded | 338 / 338 |
| Official size and MD5 verification | 338 / 338 |
| Partial downloads remaining | 0 |
| Verified image bytes | 9,682,075,648 (9.02 GiB) |
| Invalid calibrated values above 32,767 | 0 products |

The downloader is resumable and writes a manifest. A file becomes final only
after its PDS size and MD5 both match; incomplete transfers retain a `.part`
suffix.

## Raw-pixel QC

| Classification | Pairs | Meaning |
|---|---:|---|
| Raw pass | 170 | No impossible values, gross darkness, or excessive saturation |
| Conditional | 6 | Methane saturation between 2% and 10%; quarantine for crop/projection review |
| Hard fail | 0 | No pair met the current hard-failure rules |

The six conditional pairs are one perijove-6 observation and five perijove-27
observations. Their methane saturation ranges from 2.93% to 5.91%.

Twenty-five methane products contain at least one near-saturated pixel. Fifteen
show the known bottom-edge artifact signature. The processing pilot masks values
at or above 30,000 as no-data before projection, retaining the good pixels in the
same rows. This is safer than deleting the bottom rows wholesale.

The raw thresholds are screening rules, not scientific truth. They are stored in
`scripts/qc_phase3b_core.py` and can be versioned as the team gains more evidence.

## Projection usability pilots

Both pilots use calibrated RDR input, official reconstructed SPICE navigation,
one shared equirectangular map definition, camera-range strip projection, and
four equal-bound mosaics.

### Perijove 27 control — pass

Products:

- methane: `JNCR_2020154_27M00022_V01`
- RGB: `JNCR_2020154_27C00023_V01`

Results:

| Check | Result |
|---|---:|
| Output grid | 5,414 × 2,678 at 15.149 km/pixel |
| Grid transform/CRS equal across M/R/G/B | Yes |
| Methane covered by four-channel overlap | 83.24% |
| RGB covered by four-channel overlap | 91.37% |
| Fourier residual translation | 0.00 pixels |
| Independent ECC residual translation | 0.49 pixels |
| Geometric status | **Pass** |

ISIS 10.0.0 looped indefinitely on framelet 12 for methane and red. That single
framelet was preserved but quarantined; the remaining geometry completed. The
final mosaics contain 35 methane, 35 red, 38 green, and 37 blue projected
framelets.

The compact `defaultrange=camera` method used 498 MB of projection output, not
the roughly 10 GB observed when every strip was allocated at full-map size.

### Perijove 3 lossless control — review

Products:

- methane: `JNCR_2016346_03M00115_V03`
- RGB: `JNCR_2016346_03C00114_V03`

Results:

| Check | Result |
|---|---:|
| Output grid | 1,684 × 2,397 at 30.200 km/pixel |
| Grid transform/CRS equal across M/R/G/B | Yes |
| Methane covered by four-channel overlap | 73.17% |
| RGB covered by four-channel overlap | 89.84% |
| Fourier residual translation | 2.04 pixels |
| Other cross-band estimators | Low confidence / disagreement |
| Geometric status | **Review; do not train yet** |

This proves why metadata validity and a shared grid are necessary but not
sufficient. Difficult pairs must remain quarantined until registration is
measured and, if appropriate, corrected.

## Dataset gates

A pair is training-ready only when it passes all of these gates:

1. Perijove 1–46 safe core.
2. Official RDR label/image integrity and PDS MD5.
3. Raw calibrated-value and saturation QC.
4. Saturation-artifact masking where required.
5. Successful navigation and projection for all four filters.
6. Sufficient four-channel overlap.
7. Identical output grid, transform, and coordinate system.
8. Measured residual registration within the accepted limit.
9. Orbit-grouped train/validation/test split to prevent leakage.

The 170 raw-pass rows are candidates for bulk projection, not a claim that 170
final training samples already exist. The PJ27 row is the first fully measured
geometry pass; the PJ3 row demonstrates the review path.

## Important outputs

- `phase3b_mission_candidates.csv` — all 308 close-pair candidates and era flags.
- `phase3b_core_pre_damage_candidates.csv` — the 176-pair conservative core.
- `phase3b_core_catalog_audit.csv` — normalized metadata and archive audit.
- `phase3b_core_product_inventory.csv` — all EDR/RDR products and checksums.
- `data/phase3b/download_manifest.csv` — local download verification.
- `phase3b_core_pixel_metrics.csv` — product-level pixel metrics.
- `phase3b_core_pair_qc.csv` — pair-level QC and dataset state.
- `phase3b_training_candidates.csv` — raw-pass projection queue.
- `phase3b_quarantine.csv` — conditional/review queue.
- `phase3b_pilot_pj03_alignment.json` and `phase3b_pilot_pj27_alignment.json` — measured pilot geometry.

## Next implementation phase

Bulk processing should use the verified 170-pair projection queue, retain
per-framelet failure logs, mask saturation before map projection, crop only the
four-channel overlap, measure registration automatically, and keep failed or
ambiguous pairs in quarantine. Only then should patch extraction and the small
U-Net baseline begin.
