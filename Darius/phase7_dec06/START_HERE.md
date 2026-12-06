# JOVIS Phase 7 handoff

The main experiment compares vortex detection using RGB alone with vortex detection using RGB plus **measured** JunoCam methane on identical observations. RGB-to-methane reconstruction and methane gap filling are separate experiments. Ellipse geometry is part of the vortex work.

## Get started

1. Copy `JOVIS_COLLEAGUE_HANDOFF_2026-12-06.zip` and its `.sha256` file to the destination drive. The ZIP is ZIP64. Use a drive formatted as exFAT, NTFS, or another filesystem that supports files above 4 GB. Allow room for both the ZIP and its extracted contents.
2. On Windows, use `Get-FileHash -Algorithm SHA256 .\JOVIS_COLLEAGUE_HANDOFF_2026-12-06.zip` and compare the hash against the sidecar. Extract the ZIP, then open a terminal in the extracted `JOVIS` directory. The archive already includes the repository code required for the handoff.
3. Set up Python and run the checks and experiments in [RUNBOOK.md](RUNBOOK.md). See [REMAINING_WORK.md](REMAINING_WORK.md) for the annotation and evaluation decisions that still need to be made.

## Data to load

Paths below are relative to the extracted `JOVIS` directory. Start with `data/phase7_clean_2026-12-06/`.

| Task | Directory under Phase 7 | Train / validation / test | State |
| --- | --- | --- | --- |
| RGB vortex detection | `rgb_candidate_v9/rgb_geometry` | 10,697 / 1,829 / 2,356 scenes | Candidate. Full image review is open. |
| Ellipse geometry | `rgb_candidate_v9/rgb_precise_consensus` | 4,612 / 880 / 1,008 annotated ellipses | Higher-agreement subset. Full visual audit is open. `rgb_shape_quality` retains the broader shape cohort. |
| Matched RGB vs RGB plus measured methane | `paired_expanded_verified_v2` and `paired_flyby_folds` | 43 / 8 / 30 windows on the fixed split | 81 distinct windows, 72 vortex ellipses, 18 acquisition pairs, nine flybys. Four grouped folds are ready to run. |
| RGB to measured methane | `methane_candidate_v6/rgb_to_methane` | 487 / 77 / 131 windows | 695 reviewed windows, with masks and train-set normalization. |
| Methane gap filling | `methane_candidate_v6/gap_data` | 354 / 55 / 156 windows | 565 reviewed windows, 4,881 synthetic holdouts and six real-gap examples. Measured values and synthetic masks are retained. |

RGB uses PNGs and separate score masks. Paired detection and the methane tasks use NPZ tensors. The detector JSONL manifests contain split, annotation geometry and masks or tensor paths. The reconstruction CSV contains the tensor path and split. Keep each manifest with its assets and preserve the mask conventions.

## Where the pairs are

The original [170-pair ledger](../../phase3b_training_candidates.csv) lists two physical JunoCam exposures per pair. Its `methane_path` and `rgb_path` columns are relative to the extracted repository. The archive includes the raw calibrated products. [Phase 4B](../../phase4b_final_manifest.csv) accepted 169 projected products. Each one can be opened from `data/phase4/products/<pair>/observed_rgb_methane.tif`. Use the pair ID to construct this relative path because the historical manifest contains machine-specific absolute paths. The excluded PJ14 methane projection produced zero valid framelets.

The paired detector uses 18 of those original acquisition pairs. Reconstruction uses 65 pairing IDs overall, 38 from the original list. Gap filling uses 56 overall, 28 from the original list. Several crops can come from the same observation. See the [earlier paired-image gallery](../pairs/README.md) for historical images and the `paired_verified_atlas` directory in the archive for the current overlay views.

## Evidence and code

- [Review status and audit counts](DATA_AUDIT.md), [RGB quarantine decisions](rgb_quarantine.csv), [paired flyby splits](paired_folds.json), and [spectral verification](spectral_verification.json)
- [Project processing and training code](../../scripts)
- [Phase 4B source acceptance](../../PHASE4B_FINAL_REPORT.md)
- [Original scientific proposal](../history/original/jovis.md)

The December 3 handoff in this repository is historical. Phase 7 model performance on the December 6 candidates remains to be measured.
