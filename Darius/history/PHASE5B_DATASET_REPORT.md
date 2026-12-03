# Phase 5B Model-Ready Dataset Report

## Outcome

Phase 5B converted the conservative public-filter ledger into fixed-scale model-ready patches.

| Measure | Result |
|---|---:|
| Input vortex candidates | 2,665 |
| Accepted patches | 2,402 |
| Rejected by patch QC | 263 |
| Patch tensor shape | 4 x 256 x 256 |
| Physical context | 7.0 x 7.0 thousand km |
| Minimum valid four-band coverage | 80% |

Each compressed NPZ stores `observed` in band order methane, red, green, blue, a four-band `valid_mask`, and a `vortex_mask`. Invalid samples are zero-filled but excluded by the mask.

## Leakage-safe split

| Split | Patches | Perijoves |
|---|---:|---|
| Train | 1,683 | 13, 15, 16, 18, 20, 21, 22, 23, 26, 27, 28, 29, 30, 32, 35, 36 |
| Validation | 371 | 17, 25, 31 |
| Test | 348 | 14, 24, 33, 34 |

No perijove appears in more than one split. This prevents adjacent or overlapping observations from the same encounter leaking across evaluation boundaries. Normalization statistics were computed from valid pixels in the training split only.

## Visual tensor QC

Twelve deterministic examples spanning train, validation, and test were rendered as RGB, methane, and vortex-ROI panels. The saved tensors are centered correctly, the validity masks follow the projected footprint, the vortex masks enclose the catalogue targets, and the methane arrays retain real spatial structure and expected framelet seams. No channel-order or centering error was found.

## Files

- `phase5_patch_qc.csv`: every candidate and its patch-level disposition.
- `phase5_dataset_manifest.csv`: accepted model-ready examples with split assignment.
- `phase5_split_summary.json`: split counts, perijoves, and color distributions.
- `phase5_train_normalization.json`: train-only band means and standard deviations.
- `data/phase5/patches/records/`: compressed patch tensors.
