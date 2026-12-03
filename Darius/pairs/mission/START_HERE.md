# JOVIS Phase 7 measured RGB–methane pairs

The main JOVIS experiment detects Jovian vortices in whole scenes and compares a custom RGB model against the same model with measured JunoCam methane imagery. This package provides 69 additional source pairs and 148 reviewed 128×128 windows. Of those pairs, 22 have start-time gaps of at most 180 seconds and 47 have gaps of 180–600 seconds. Keep the 47 wider-gap pairs in sensitivity analyses.

## Measured windows

Each row in `pair_windows.csv` records the two official RDR product IDs, acquisition gap, scene centre, scale, correction and retained pixel count. Multiple windows may come from the same observation pair.

`paired_windows/` contains tensors in methane, red, green, blue order. Use `valid_mask` to select measured pixels. The files retain the contributing framelet index for each channel in `source_frames` and the regions that passed independent local alignment in `aligned_quadrants`. Pixels outside the joint quality mask are zero. Dark gray in the review sheets marks excluded pixels. Retained measurements still have finite sensor noise and registration uncertainty.

Admission required archival RDR file size and MD5 matching, shared calibrated coverage, independent local registration in disjoint regions, framelet provenance, saturation and seam masking, minimum valid area and usable local context. The contact sheets were reviewed for conspicuous RGB chroma noise and block dropout. The review exclusions are recorded in `audit/visual_exclusions.csv`.

## Vortex detection

These measured scene pairs contain no new verified bounding boxes or catalogue backgrounds. Four near-time scenes from one pair met the initial background coverage test. The independent landmark check could not establish transfer to their original Jovian Vortex Hunter reference images. Their candidate labels were excluded. The main paired detection pilot remains in the previous Phase 7 release and its label localization still needs independent verification.

## RGB → methane reconstruction

The separate reconstruction dataset contains 754 windows. This package adds 29 near-time training windows from 15 source pairs. The validation and test tensors are byte-for-byte identical to the previous Phase 7 follow-up, including the frozen 12-window comparison set. New training tensors contain no vortex-region masks. The training entry point completed a smoke test with the final masks and frozen evaluation set.

Run from the extracted archive with Python, NumPy and PyTorch.

```powershell
python scripts/train_phase7_reconstruction.py reconstruction runs/mission_rgb_to_methane
```

## Archive search coverage

`audit/archive_pair_dispositions.csv` lists all 8,762 RGB–methane index combinations within 600 seconds across 36 archived volumes. This includes 7,035 within 180 seconds. The cached-image sweep evaluated all 542 newly overlapping combinations with checksum-verified images and available pointing. The expanded pointing pass found sampled overlap for 301 additional pairs, eight of them within 180 seconds. Those pairs still need verified detector data. The geometry stage uses sampled framelet footprints. A pending candidate requires data or pointing to establish usable overlap. The official raw image and pointing downloads repeatedly stalled, so the audit remains incomplete outside the available sources. The wider-gap subset and the pending archive queue do not enter the main near-time release.

- [NASA JunoCam calibrated instrument archive](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JUNO-J-JUNOCAM-3-RDR-L1A-V1.0)
- [Juno reconstructed SPICE kernels](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JNO-J%2FE%2FSS-SPICE-6-V1.0)
- [Jovian Vortex Hunter catalogue](https://zenodo.org/records/11659728)

