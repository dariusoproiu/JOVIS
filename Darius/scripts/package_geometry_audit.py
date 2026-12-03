"""Ship auditable QC fixes and diagnostics separately from the original GPU archive."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import os
from revise_observed_corpus import OUT,ROOT,rows,checksum

def main():
    manifest=rows(OUT/"phase5_dataset_manifest.csv")
    report=OUT/"READ_FIRST_GEOMETRY_HOLD.md"
    report.write_text("""# JOVIS geometry audit and GPU transfer

This addendum supersedes the dataset-readiness statements in the original GPU prompt. Extract the original archive, then merge this ZIP's JOVIS directory with the extracted JOVIS folder. Preserve both archives. The upload of the original can finish independently.

## Decision for the second PC

Keep Phase 6 final training and Phase 7 paired detection on hold. The 2,005 records passed the new radiometry and coverage screen. They are candidates for geometry validation. The previous 2,402-crop baseline and the interrupted three-epoch experiment are historical diagnostics. This addendum contains no checkpoint.

From the extracted JOVIS directory, run `python scripts/restore_revised_patches.py` to reconstruct the radiometric revision and check its tensor hashes. The current `geometry_decision.json` blocks the revised training and final-model packaging entry points. The compact source masks describe only the intensity and shared coverage screens.

## Measured findings

All 169 Phase 4 products were screened. A native PJ27 framelet reproduced the negative methane values with cubic interpolation. Bilinear resampling removed the overshoot on that framelet. The versioned corpus contains 1,813 retained crops and 192 alternate-observation replacements, with 1,374 training, 318 validation, and 313 test records on 20 flybys. Cutoffs are conservative operating choices. Their checks do not establish absence of radiation damage or that every physical bright feature is spurious.

The wider search found repeatable offsets on PJ27 and PJ30. The PDS labels for these observations specify methane DISTORTION_Y 405.48. The default camera configuration uses 315.48. The 90-detector-line change applies only to products with the corresponding metadata. For five strong PJ30 matches it reduced a 44?48-patch-pixel offset to about 8. The physically referenced re-projections and spatially held-out controls are documented in the pilot tables. The mission's global maps list both exact observation identifiers for 5 of 53 parents. The other maps need independent coverage and texture checks.

PJ27 raw limb pointing was estimated separately for methane and green. The limb-adjusted pilot still missed the project alignment target on independently screened interior cloud features. See the spatial validation and control tables. Raw detector pixels, native projected pixels and resampled 256-pixel crop coordinates have different scales.

On PJ27 the first limb-adjusted solution put 2 of 11 strong interior controls within two native pixels. The median residual was 4.1. A second model allowed the apparent limb radius to differ by filter. It reduced held-out limb residuals but put 0 of 16 interior controls within tolerance. The mission's exact-source subset contains 135 train, one validation and zero test crops under the frozen split. It cannot validate a final baseline by itself.

The native check on the uncorrected projections screened 1,121 nonoverlapping, fully masked-in windows inside retained crops. None met the local confidence and uniqueness thresholds within the 32-native-pixel search radius. This records a lack of affirmative evidence. It does not imply that every window has a measurable displacement. Eight development-only review panels and a blank control-point table are in landmark_review. In panel 27M00022_01, the curved vortex rim appears in both filters and a diagonal strip boundary crosses the methane image, making a precise center difficult to establish.

The existing project criterion is under about 1?2 native pixels across reliable local windows. A new release requires independent interior landmarks across the retained product footprints and applicable flybys. Low-texture regions have unknown registration. Maintain the recorded flyby split. Repeat crop and mask generation after any change to the native grid or eligibility footprint. Run the final baseline once after signoff.
""",encoding="utf-8")
    files={report,OUT/"corrected_patch_examples.png",OUT/"geometry_pilot_comparison.png",*OUT.glob("*.csv"),*OUT.glob("*.json"),*(OUT/"masks").glob("*.npz"),*(OUT/"source_masks").glob("*.tif"),*(OUT/"previews").glob("*.png")}
    files.update(Path(r["patch_path"]) for r in manifest if r["original_sha256"]=="new_source")
    for folder in ("geometry_pilot","geometry_products","limbs_pj27","limb_adjusted_pj27","limb_radius_pj27","reference_maps"):
        for ext in ("*.csv","*.json","*.LBL","*.png"):
            files.update((OUT/folder).rglob(ext))
    for name in ("revise_observed_corpus","recover_revised_overlaps","restore_revised_patches","export_revised_source_masks","check_revised_corpus","check_wide_alignment","check_revision_pilot","revision_geometry_gate","run_revised_phase6","package_revised_baseline","project_labelled_pj27","validate_labelled_pj27","reproject_methane_geometry","get_geometry_references","check_mission_maps","audit_reference_coverage","validate_spatial_controls","project_pilot_limbs","check_detector_limb","project_limb_adjustment","mosaic_limb_pilot","package_geometry_audit"):
        files.add(ROOT/"scripts"/(name+".py"))
    files.add(ROOT/"scripts/render_geometry_comparison.py")
    files.update((OUT/"landmark_review").glob("*"))
    files.update([ROOT/"scripts/export_landmark_review.py",ROOT/"scripts/screen_retained_native_controls.py"])
    out=ROOT.parent/"JOVIS_QC_GEOMETRY_AUDIT.zip"
    tmp=out.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(files):z.write(p,"JOVIS/"+p.relative_to(ROOT).as_posix())
    with ZipFile(tmp) as z:
        if z.testzip() or any(n.endswith(".pt") for n in z.namelist()):raise ValueError("Package validation failed")
    os.replace(tmp,out)
    print(out,out.stat().st_size,checksum(out),flush=True)
if __name__=="__main__":main()
