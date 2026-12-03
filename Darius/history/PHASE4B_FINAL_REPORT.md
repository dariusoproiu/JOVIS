# Phase 4B Final Registration and Pair-Validity Report

## Outcome

Phase 4B is complete. The final usable corpus contains **169 paired products across 42 perijoves** from the original 176-pair ledger.

| Final disposition | Pairs |
|---|---:|
| Automatic registration acceptance | 117 |
| Manual cross-modal visual acceptance | 52 |
| Raw methane saturation quarantine | 6 |
| Methane projection failure | 1 |
| **Original ledger** | **176** |
| **Usable for Phase 5** | **169** |

## Interpretation

- All 169 accepted pairs passed the raw-pixel quality gate and have a projected four-band RGB/methane TIFF plus geometry metadata.
- The 52 conservative metric reviews were inspected using RGB, methane, and edge-overlay panels. Their mapped footprints and limb geometry are consistent. Each contains at least 1,553,495 valid paired pixels.
- Cross-spectral phase correlation was retained as a diagnostic, not used as proof of displacement: visible-light cloud texture and 889-nm methane absorption are expected to differ strongly.
- The six raw quarantines have methane saturation above the 2% audit threshold. Alternate RGB images cannot repair a defect in the methane member.
- The remaining failed pair has no usable projected methane framelets. Changing RGB cannot repair that methane geometry failure.

## Completeness claim

Under the frozen 176-pair selection rules, **169 is the largest defensible usable set**. Recovering any of the seven excluded observations would require changing the methane source or relaxing a scientific quality rule, not merely selecting another RGB partner.

## Radiation statement

The accepted set has no detected saturation/range anomaly above the audit thresholds. This supports the statement that there is no *detected damaging radiation artifact* in the retained raw products; it is not a claim that the detector experienced zero radiation effects at the physical level.

## Phase 5 handoff

Use `phase4b_final_manifest.csv` as the only Phase 5 input ledger. The next task is vortex-label coverage and overlay generation, followed by the label-count/mission-diversity feasibility gate.

Perijoves represented: 1, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46.
