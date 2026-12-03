# JOVIS GPU handoff, 26 November 2026

## Project status

Use this handoff in place of the earlier GPU prompt. The completed Phase 6 experiment is a small RGB-to-observed-methane reconstruction baseline on the 59 locally checked 128 by 128 native windows in `data/phase6_checked_experiment`. The older 2,402-crop and 2,005-crop manifests are historical and retain their original filenames. Neither has a geometry release for paired training.

The instrument-label correction applied to 46 of 53 candidate source pairs, including three development pilots. The other seven lacked the same explicit setting. The frozen crop checks retained 32 training, six validation and seven test crops with adequate crop and vortex coverage and at least one measurable window passing the two-native-pixel threshold. This only checks the measured locations. Fifty-nine windows survived the subsequent four-band check, including 38 training, nine validation and 12 test windows. Neighbouring windows can overlap. The split remains flyby-disjoint.

The integrity check reproduced the revised 128-pixel methane windows from source framelets and the withheld-crop registration field before masking. Each target mask keeps an interior region from a single methane framelet and filters strong local intensity outliers. This conservative cut can discard genuine cloud structure and leave weak artifacts. The RGB input remains whole. Training and scoring use the mask only for the target. In the review sheets blue-grey marks excluded samples. Independent percentile stretches aid visual review. They do not measure methane abundance.

## Result

The existing small U-Net completed ten CPU epochs. Validation selected epoch six. On 12 test windows from PJ33 and PJ34 it achieved mean absolute error 42.92 RDR units. The training-mean constant scored 88.23, the training-median constant 87.24, and a per-pixel linear RGB model fitted on training scored 37.66. On the 1,953 retained vortex-region pixel contributions the U-Net scored 43.70 and linear RGB 33.36. The two test flybys were used in earlier project evaluations. Count window overlap and the small flyby sample when interpreting these figures.

The Phase 7 paired vortex detector remains on hold. Across the union of accepted methane pixels, the current catalogue footprint check found two training ellipses, three validation ellipses and zero test ellipses with at least 95% coverage. The footprint check uses the project's axis-aligned catalogue reference. The detector still needs independently checked complete oriented labels, useful coverage on held-out flybys and controlled background tiles. The transfer contains a runnable reconstruction experiment. A score on that experiment does not validate a detector.

## Second PC

Extract the ZIP so that the JOVIS directory is at `D:\Work\Development\ROSPIN\JOVIS`. The compact pilot ZIP can also be extracted to an empty folder for a standalone reproduction. It contains every training and evaluation tensor for this experiment. The full archive includes the historical GPU transfer and the additional audit and geometry products.

Use a project environment under `D:\Work\Development\Tools\Environments`. Keep tools, caches and installers under the matching `D:\Work\Development\Tools` subdirectories. Respect the existing machine's installation layout. The checked experiment requires Python 3.11 or newer, NumPy, Pillow and a GPU-compatible PyTorch. ISIS and WSL are unnecessary for this checkpoint and dataset. The archived projection scripts document a separate WSL/ISIS workflow. No tool or driver is installed by the verification command.

From the extracted JOVIS directory with the intended Python environment active, run:

```powershell
python scripts/check_portable_phase6.py --device cuda
```

The command checks file hashes and performs checkpoint inference on the GPU. To reproduce the ten-epoch reconstruction run on the GPU, use a fresh output directory:

```powershell
python scripts/run_phase6_checked_pilot.py data/phase6_checked_experiment gpu_replay
```

The program automatically selects CUDA when available and records the device in training_history.json. A replay is optional. The CPU checkpoint and frozen metrics are included. Start the detector only after a paired detection dataset has been independently validated.

## Evidence

The experiment folder contains relative-path manifest.csv, normalization.json, windows, checksums.csv, detector_ellipse_support.csv and cpu_run. The full archive also includes the 169-product preview verification ledger, the crop decision ledger, native framelet projections used for the batch, and the original phase reports. Read the current release state alongside historical reports. Keep the original upload as a backup.
