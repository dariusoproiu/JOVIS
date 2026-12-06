# Running the December 6 handoff

Work from the extracted `JOVIS` directory and run experiments in new output folders. The data are usable directly from the archive and do not require re-running ISIS projections.

## Environment

Use Python 3.12 in a clean environment. Install PyTorch for the destination machine's CUDA version or a CPU build for loading and inspection. The local loader environment used PyTorch 2.12.0 CPU, NumPy 2.4.3, Pillow 12.2.0, SciPy 1.17.1 and OpenCV 5.1.0. Use a cuDNN-enabled installation for GPU training if available.

```powershell
python -m pip install numpy pillow scipy opencv-python requests
python -c "import torch,numpy,PIL,scipy,cv2; print(torch.__version__, torch.cuda.is_available())"
```

See the [historical environment files](../../environment) and [Phase 2 setup](../../PHASE2_QUICKSTART.md) for ISIS and projection dependencies. Some historical reprojection scripts require the original archive caches, local ISIS kernels and spacecraft pointing. Use the already projected products for downstream work.

## Model commands

Run the following PowerShell commands from the archive root after following the review requirements in [REMAINING_WORK.md](REMAINING_WORK.md). The paths also work on other platforms with the equivalent shell variables.

```powershell
$d = 'data/phase7_clean_2026-12-06'
New-Item -ItemType Directory -Force runs | Out-Null
python scripts/train_phase7_detector.py "$d/rgb_candidate_v9/rgb_geometry" runs/rgb_box --mode rgb
python scripts/train_phase7_ellipse_detector.py "$d/rgb_candidate_v9/rgb_precise_consensus" runs/rgb_ellipse --mode rgb
```

For the main experiment, run both modes on each grouped flyby fold. The names below point to the same data, masks and labels within each fold. Train the modes from scratch for the first comparison. For an initialization experiment, use the same compatible checkpoint for both modes and exclude the fold's validation and test flybys from pretraining.

```powershell
foreach ($i in 1..4) {
    $fold = "$d/paired_flyby_folds/fold_$i"
    python scripts/train_phase7_detector.py $fold "runs/fold_${i}_rgb" --mode rgb --paired-stretch
    if ($LASTEXITCODE -ne 0) { throw "RGB fold $i failed" }
    python scripts/train_phase7_detector.py $fold "runs/fold_${i}_rgb_methane" --mode rgb-methane --paired-stretch
    if ($LASTEXITCODE -ne 0) { throw "RGB plus methane fold $i failed" }
}
```

For oriented detection on the same folds, use `train_phase7_ellipse_detector.py` with the same mode flags and new output paths. Record epochs, seed and hyperparameters. Select operating thresholds on validation and retain test predictions for reporting.

```powershell
python scripts/train_phase7_reconstruction.py "$d/methane_candidate_v6/rgb_to_methane" runs/rgb_to_methane
Copy-Item -Recurse "$d/methane_candidate_v6/gap_data" runs/gap_data
python scripts/train_phase7_methane_gap.py runs/gap_data --variant mixed
```

Always start from a fresh `runs/gap_data` copy when retraining. The gap script builds the scratch feature banks from the frozen holdouts, then writes checkpoints and metrics into its dataset directory. The current gap trainer runs on CPU. Existing gap checkpoints and historical metrics in the handoff are references tied to their documented data and evaluation protocols.

## RGB review and processing

- Start at `rgb_complete_review/0180.png` and use its `index.csv` to map scene IDs. Cross-reference `rgb_heldout_30min_review/index.csv` and the first 40 reviewed sheets to avoid double review. The holdout ledger and seam PNGs are kept in that review directory.
- Record new exclusions as `id,decision,finding`. Preserve the original source images. Check the overlays directly for the ellipse workflow.
- To rebuild the candidate from the December 5 frozen RGB source, reuse its base adjudication, the December 6 `pass_1` scan, and the decision ledgers. Reproduce v9 first and compare counts. Add a new ledger as a separate argument to build a new candidate.

```powershell
$frozen = 'data/phase7_sources/training_ready_2026-12-05'
python scripts/build_phase7_clean_candidate.py $frozen "$frozen/final_photo_audit_2026-12-05" "$d/pass_1" runs/rgb_rebuilt --visual-decisions "$d/rgb_priority_decisions.csv" "$d/rgb_sequential_decisions.csv" "$d/rgb_heldout_30min_review/decisions.csv"
python scripts/scan_phase7_clean_photos.py runs/rgb_rebuilt runs/rgb_rebuilt_audit
```

For further measured-pair exploration, start with the [existing archive census](../pairs/mission/audit/archive_pair_dispositions.csv), the [near-time shortlist](../pairs/priority_eight_near_time.csv) and `data/phase7_sources/mission_search`. Use the pair screening, registration and annotation scripts in [scripts](../../scripts). A new source enters the paired detector only after registration, RGB and methane coverage, independent vortex annotation, and split checks pass.

## Verify the spectral data

Compare candidate v6 against the original frozen measurements. Candidate v5 is retained as review history and already includes target-mask edits.

```powershell
$original = 'data/phase7_sources/training_ready_2026-12-05/gap_methane_2026-12-05/portable_verification'
python scripts/verify_phase7_clean_spectral_data.py $original "$d/methane_candidate_v6" runs/spectral_recheck
```
