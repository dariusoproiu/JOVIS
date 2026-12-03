# JOVIS Phase 7

The primary experiment detects Jovian vortices in whole scenes. It compares RGB with RGB plus the real JunoCam 889 nm methane-filter image using the same scenes, labels, score masks, architecture and flyby splits. The auxiliary experiment predicts measured methane-filter brightness from RGB.

## Run the detectors

From the extracted archive root, use a Python environment with NumPy, Pillow and PyTorch. The scripts use CUDA when PyTorch can see a GPU.

```powershell
python scripts/train_phase7_detector.py detection_rgb runs/rgb --mode rgb
python scripts/train_phase7_detector.py detection_paired runs/matched_rgb --mode rgb
python scripts/train_phase7_detector.py detection_paired runs/matched_rgb_methane --mode rgb-methane
```

The matched runs use a dual-stream convolutional detector with a gated methane branch and multiscale centre and box heads. The RGB run receives a constant zero fourth channel and uses the same model definition. The score mask is used for training targets and scoring. It stays out of the model inputs. The paired image-valid mask supplies the same missing-pixel treatment for both runs. The benchmark reports AP50, precision, recall and false positives per scene, including metrics by held-out flyby. The confidence threshold and checkpoint are selected on validation.

The paired release is a pilot with limited independent flybys and repeated observations of some catalogue objects. Read `detection_paired/summary.json` for scene, pair, flyby and unique catalogue-ID counts. The default matched experiment uses the original maximum 180-second acquisition gap. Use `--include-extended` on both matched commands to include the separately identified 180–300 second sensitivity views.

The 384 × 384 RGB-only scenes come from the original JVH Zooniverse subjects. The exact subject ID is embedded in the published image path. All 68,322 IDs and all three shared consensus fields agreed with the Zenodo release. The 128 × 128 paired scenes come from archived JunoCam observations and fixed grids in regions with measured alignment. Grey in the review images denotes masked input or scoring regions. The paired manifest records how each background was supported and lists excluded catalogue outlines. Vortex boxes use the public aggregation filter and trace the published rotated outlines. The volunteer consensus and the visual screening leave uncertainty about faint or ambiguous additional vortices.

## Run reconstruction

```powershell
python scripts/train_phase7_reconstruction.py reconstruction runs/reconstruction
```

The channel order in the four-band arrays is methane, red, green, blue. The reconstruction model receives only RGB pixels. Its loss uses the measured methane target where `valid_mask` is true. The release includes the original 12 held-out files byte-for-byte, a screened supplemental benchmark, training-only normalization, and fitted linear and quadratic reference scores. See `reconstruction/summary.json` and `reconstruction/quality_exclusions.csv` for the pixel-mask correction, newly admitted views and exclusions.

## Completed runs

Both matched detector arms ran for 15 epochs on the identical 90-scene main cohort. The held-out 18 scenes from PJ33 and PJ34 had 16 labelled instances, including repeated views. RGB scored 0.041 AP50 and 25% recall. RGB plus methane scored 0.144 AP50 and 50% recall. The arms returned 5.11 and 3.94 false positives per scene respectively at their validation-selected thresholds. This is a pilot result. The validation set has three scenes and two labelled vortices from PJ31. Independent image-to-image localization back to the original JVH photos was inconclusive for all 82 paired positive scenes. Box positions rely on the catalogue geometry and the overlay screening. The full RGB-only corpus passed a training and evaluation smoke test.

The 10-epoch reconstruction U-Net scored 39.24 MAE in RDR units on the screened test set and 42.55 on the original frozen 12. The refitted quadratic baseline scored 39.10 and 39.42 on those same cohorts. The earlier quadratic fit scored 36.82 on the frozen 12, so the stricter quality selection did not improve that benchmark. The audit includes the run metrics and checkpoints.

## Audit

```powershell
python scripts/verify_phase7_release.py
```

`VERIFICATION.json` records split and asset checks. The `audit` directory records the covered source populations, matching and artifact decisions, and run results. The inspection sheets show measured samples; the pipeline masks unsupported pixels and excludes windows with excessive noise or incomplete context. Registration can still be uncertain in some retained regions and source-frame noise remains in the measured methane product. Tracking across observations would require identities and its own evaluation.

The native search checked the 630 cached shared-coverage combinations from PJ13 to PJ36. It attempted all 14,243 resolved catalogue associations in the 371 higher-resolution pairs, grid-screened the remaining 259 pairs for reconstruction, audited 46 calibrated source-provenance pairs with multiple grid offsets, and separately checked the 99 resolved pairs found in the 180–300 second search. Dense passes targeted independently registered image regions. All source pairs remain grouped by flyby. The auxiliary sources surveyed were the PDS global mosaics, the archived machine-learning calibrated mosaic bundle, Hubble OPAL and Juno JIRAM. These products differ in processing, observation time, instrument or bandpass. The release uses JunoCam RDR methane-filter measurements for the matched comparison and reconstruction target.

Sources

- [NASA JunoCam RDR archive](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JUNO-J-JUNOCAM-3-RDR-L1A-V1.0)
- [JunoCam instrument and data product documentation](https://planetarydata.jpl.nasa.gov/img/data/juno/JNOJNC_0031/DOCUMENT/JUNO_JNC_EDR_RDR_DPSIS.PDF)
- [Jovian Vortex Hunter catalogue and consensus](https://zenodo.org/records/11659728)
- [Original JVH subject images, pinned release](https://huggingface.co/datasets/ramanakumars/JovianVortexHunter/tree/1301325b18bc5bd77dc57c15ee0db60a2e5e668d)
- [JVH survey paper](https://doi.org/10.3847/PSJ/ad6e75)
- [PDS JunoCam global maps](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=JUNO-J-JUNOCAM-4-RDR-L1B-V1.0)
- [PDS JunoCam machine-learning calibration bundle](https://doi.org/10.17189/ryea-mj65)
- [Hubble OPAL filter documentation](https://ntrs.nasa.gov/api/citations/20240014130/downloads/SimonZonalSTI.pdf)
- [PDS JIRAM instrument description](https://pdsatmospheres.nmsu.edu/data_and_services/atmospheres_data/JUNO/jiram.html)
