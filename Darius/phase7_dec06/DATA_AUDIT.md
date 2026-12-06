# JOVIS Phase 7 dataset review

Training is on hold. The sequential RGB photo review has reached sheet 179 of 525. A separate 30-minute batch reviewed another 1,200 test and validation images. Paired RGB plus measured methane data preparation is complete for the verified local sample.

| Experiment | Candidate | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| RGB vortex detection | RGB scenes | 10,697 | 1,829 | 2,356 |
| Matched RGB and RGB with measured methane | Paired windows | 43 | 8 | 30 |
| Ellipse shape | Higher-agreement RGB ellipses | 4,612 | 880 | 1,008 |
| RGB to measured methane | Reconstruction windows | 487 | 77 | 131 |
| Methane gap filling | Windows | 354 | 55 | 156 |

## RGB and ellipse review

- The latest candidate quarantines 858 of the 15,740 original RGB scenes. Reasons include stitching seams, isolated colour defects, exact duplicates, concentric outlines, conflicting detector target cells, and uncertain vortex-like features inside scoring regions. The higher-agreement ellipse set has 6,500 apparent outlines. The sources and exclusions remain available.
- The sequential visual review covered 5,370 source images. Priority reviews separately inspected 442 earlier selections, 288 rotated seam priorities and 215 archived-detector proposals. These reviews overlap with the sequential atlas. The archived detector ran inference for triage only. The rotated seam score often responded to natural cloud texture, so exclusion decisions relied on the photos.
- Six revised RGB candidates underwent full duplicate, geometry, and artifact-priority scans. The latest candidate returned zero exact duplicates, outline conflicts, and structural findings under those checks. The full photo review is still open, with additional seams found during it. A zero count in the structural scan certifies its tested rules.
- The 30-minute held-out batch covered 240 images each from PJ24, PJ33, and PJ34 (test) and PJ25 and PJ31 (validation). It quarantined 231 previously retained images, including 117 visible stitching joins, 112 suspected isolated colour defects, and two unresolved ellipse placements. It retained 969 from the batch. The decisions are conservative where the visible defect is ambiguous.
- Held-out review index — archive path `data/phase7_clean_2026-12-06/rgb_heldout_30min_review/index.csv`
- Held-out quarantine decisions — archive path `data/phase7_clean_2026-12-06/rgb_heldout_30min_review/decisions.csv`
- Full-resolution examples — archive path `data/phase7_clean_2026-12-06/rgb_heldout_30min_review/full_resolution_examples.png`
- Current RGB candidate counts — archive path `data/phase7_clean_2026-12-06/rgb_candidate_v9/summary.json`
- Quarantined RGB scenes — archive path `data/phase7_clean_2026-12-06/rgb_candidate_v9/quarantined.csv`
- RGB atlas and subject index — archive path `data/phase7_clean_2026-12-06/rgb_complete_review/index.csv`
- Sequential and targeted review progress — archive path `data/phase7_clean_2026-12-06/visual_progress.csv`
- Latest RGB structural findings — archive path `data/phase7_clean_2026-12-06/rgb_pass_7/structural_findings.csv`

## Paired detector

Paired dataset preparation is complete for the verified local sample. The release includes 81 distinct input windows from 18 RGB–methane acquisition pairs across nine flybys. It contains 72 vortex ellipses and 11 reviewed background regions. Ten background regions are on independent windows. The remaining background and one separately reviewed vortex share a measured image and retain two disjoint scoring regions in a single window.

- The fixed benchmark retains the established flyby assignment and has 39 training, 6 validation, and 27 test vortices. Test scoring covers PJ33 and PJ34. The original 37-region measured, hidden-strip and filled comparison remains reproducible.
- The four grouped folds assign every window to test once. Each run holds out complete flybys and has separate validation flybys. The pooled evaluation covers all nine verified flybys and all 72 labelled vortices. Fold training starts from scratch or uses a fold-specific RGB checkpoint that excludes both the validation and test flybys. The data are ready for a paired comparison on these flybys.
- I screened 4,161 registered windows, visually reviewed 382 location candidates, traced 50 additional candidate outlines, and retained 44 new ellipses after cross-checking photos and masks. I also reviewed the 81 export windows with their exact scoring regions and annotations. On the six later flybys with 18 near-time windows I tried 432 additional recrops. None of those later views passed both the established registration and outline coverage rules for inclusion.
- The final verifier found 81 distinct measured tensors. It checked the packaged measurements against source windows, ellipse coverage, target cells, matching RGB inputs, and identical score masks and labels in the RGB and RGB-plus-methane modes. It also checked that no source exposure or flyby crosses the split boundaries within each fold.
- Fixed paired benchmark — archive path `data/phase7_clean_2026-12-06/paired_expanded_verified_v2/candidate_summary.json`
- Verified four-fold flyby evaluation — archive path `data/phase7_clean_2026-12-06/paired_flyby_folds/summary.json`
- Final paired photos, score masks and ellipse index — archive path `data/phase7_clean_2026-12-06/paired_verified_atlas/index.csv`
- New outline audit — archive path `data/phase7_clean_2026-12-06/paired_full_expansion_review/release_overlays/adjudication.csv`
- Later flyby recenter audit — archive path `data/phase7_clean_2026-12-06/paired_later_flyby_review/recentered_summary.json`
- Merged positive and background scoring regions — archive path `data/phase7_clean_2026-12-06/paired_full_expansion_review/X0065_A061_combined.png`

## Methane reconstruction and gap filling

- The third visual pass included all 711 reconstruction windows from the preceding candidate and all 565 retained gap windows. The revised reconstruction set retains 695 windows and withholds 58 total. Sixteen exclusions are overlapping views of the same acquisition or alternate RGB observations of the same methane projection. There are also exclusions for colour artifacts and one repeated RGB input paired with two measured methane exposures.
- Two reconstruction windows had 361 unreliable methane edge pixels removed from the target masks. All raw methane measurements stayed intact. The retained RGB inputs have 2,059 masked pixels, including one isolated blue-channel spike found in the last multichannel scan. That spike was outside the methane target mask. Reconstruction normalization uses retained training measurements. The final rescans found zero remaining candidates under the tested compact RGB defect and low methane value rules.
- The gap-filling candidate retains 4,881 synthetic holdouts and six examples of real missing methane. Measured values and synthetic holdout masks were preserved. Cyan in review sheets marks estimates. The actual values in naturally missing areas are unknown.
- Reconstruction test coverage spans seven acquisition pairs and three flybys. Gap-filling test coverage spans eleven acquisition pairs and two flybys. Multiple windows can represent one acquisition.
- Measured methane and mask verification — archive path `data/phase7_clean_2026-12-06/spectral_verification_v6/verification_summary.json`
- RGB-to-methane photo index — archive path `data/phase7_clean_2026-12-06/spectral_final_review/rgb_to_methane/index.csv`
- Gap-filling photo index — archive path `data/phase7_clean_2026-12-06/spectral_final_review/gap_data/index.csv`
- Overlapping reconstruction views — archive path `data/phase7_clean_2026-12-06/reconstruction_near_duplicate_review/proposed_exclusions.csv`
- Methane target-mask repairs — archive path `data/phase7_clean_2026-12-06/methane_candidate_v6/rgb_to_methane/target_mask_repairs.csv`
- Blue-channel repair — archive path `data/phase7_clean_2026-12-06/methane_candidate_v6/rgb_to_methane/single_blue_spike_repair.json`
- Final compact RGB defect rescan — archive path `data/phase7_clean_2026-12-06/spectral_multichannel_rescan/findings.csv`
- Final low methane value rescan — archive path `data/phase7_clean_2026-12-06/methane_low_value_rescan_v6/findings.csv`

## Training gate

No new model training was run. The data audit leaves the full RGB photo and ellipse review open. The paired evaluation measures performance on the verified flybys and scoring regions. These candidates have no newly trained performance metrics.
