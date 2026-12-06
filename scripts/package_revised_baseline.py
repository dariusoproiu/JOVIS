"""Package the completed correction relative to the original GPU transfer."""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile, ZIP_DEFLATED
import json
import os
from revise_observed_corpus import OUT,ROOT,rows,checksum

def main():
    from revision_geometry_gate import require_geometry_release
    require_geometry_release()
    verify=json.loads((OUT/"verification.json").read_text())
    if checksum(OUT/"phase5_dataset_manifest.csv")!=verify["manifest_sha256"]: raise ValueError("Manifest changed")
    folder=OUT/"phase6"
    history=json.loads((folder/"training_history.json").read_text())
    test=json.loads((folder/"test_metrics.json").read_text())
    comparison=json.loads((folder/"additional_baselines.json").read_text())
    pilot=json.loads((OUT/"pilot_result.json").read_text())
    rr=rows(OUT/"phase5_dataset_manifest.csv")
    if len(rr)!=verify["examples"] or len(history["history"])!=10 or test["test_examples"]!=verify["counts"]["test"]:raise ValueError("Incomplete baseline")
    pair_counts=Counter(p["status"] for p in rows(OUT/"pair_audit.csv"))
    result=test["overall"]
    metrics=[]
    for label,v in [("All valid pixels","overall"),("Vortex region","vortex_roi")]:
        prefix="" if v=="overall" else "vortex_roi_"
        metrics.append(f"| {label} | {result[prefix+'mae_rdr']:.2f} | {result[prefix+'constant_mean_mae_rdr']:.2f} | {comparison['overall'][v]['median_constant_mae']:.2f} | {comparison['overall'][v]['linear_rgb_mae']:.2f} |")
    report=f"""# JOVIS corrected baseline

This revision supersedes the Phase 4B, 5B and 6 blanket acceptance and model-readiness statements for the GPU handoff. Historical outputs document the original experiment. Use this revision's manifests, masks and checkpoint together.

## Source correction and scope

ISIS cubic projection of PJ27 methane framelet 10 turned a masked source minimum of 0 into -2027. A bilinear projection of the same strip on the same grid had a minimum of 0. On common export pixels that matched this strip, the largest absolute cubic/bilinear difference fell from {pilot['overlap_with_export']['absolute_difference_quantiles'][-1]:.0f} to {pilot['safe_mask_overlap']['absolute_difference_quantiles'][-1]:.0f} RDR units within the retained native mask. This pilot supports reuse of safe interiors. It is one strip and cannot establish a uniform interpolation uncertainty across the mission.

The original four-band TIFFs are the observed values. Use source_mask_manifest.csv to locate the corresponding native eligibility mask for any new tile. A missing mask excludes that observation in this revision. Red in the diagnostic preview indicates excluded pixels or a whole-pair hold. The native mask marks the shared footprint, checks plausible channel bounds, and excludes a 10-source-pixel neighborhood around extreme values. Tile resampling must also require valid support throughout the resampling footprint as implemented in revise_observed_corpus.py. Treat no-data as missing at every stage. Pair statuses: {dict(pair_counts)}.

The 4000-RDR methane ceiling and high-tail holds are conservative operating choices for this sample. They can exclude genuine bright information. A raw methane 99.9th percentile at least 4000 together with a maximum below 30000 triggers a whole-observation hold. The raw source for methane 21M00034 and 16M00007 already contains bright plateaus. Framelet seams, exposure variation, instrument noise and local geometric uncertainty can persist below intensity thresholds. Avoid physical methane abundance claims.

## Model inputs

{len(rr)} unique catalogue entries from {verify['parents']} products and {sum(len(s) for s in verify['orbits'].values())} flybys. Split counts: {verify['counts']}. Flyby memberships: {verify['orbits']}. Corrected support requires 80% safe patch coverage and 95% of the ellipse area, with no ellipse extending beyond the crop. Projected-coordinate patch width is 7000 km. Of the retained records, {sum(r['original_sha256']=='new_source' for r in rr)} use alternate overlapping observations. The other records are reproducible from original tensors and the new masks. Catalogue membership follows the documented conservative public filter.

Local texture displacement screen: {verify['alignment_samples']} sampled patch locations, {len(verify['repeatable_shift_flags'])} parents triggering the repeatable-shift rule. The band-to-band scores are weak. Local alignment remains uncertain; do not claim validated subpixel registration. For geometry-sensitive detection, validate landmark or vortex positions on identifiable cases and measure sensitivity to deliberate offsets. A zero flag count alone does not settle this question.

## Phase 6

One corrected 10-epoch run, checkpoint selected on validation at epoch {test['checkpoint_epoch']}. MAE in RDR units:

| Region | U-Net | Train mean | Rounded train median | Linear RGB |
|---|---:|---:|---:|---:|
{chr(10).join(metrics)}

The test flybys were previously used to report the historical baseline. This is a revised evaluation on those same designated flybys. Keep architecture selection on training and validation. Different retained patches and flyby representation limit comparisons to the old model's score.

## Continue on the second PC

1. Extract the original archive as planned. Extract this ZIP alongside the resulting JOVIS folder, merging its JOVIS directory. The correction uses new paths.
2. Follow the original environment-placement instructions. In the JOVIS directory run `python scripts/restore_revised_patches.py`. The utility verifies base file hashes, reconstructs the revised records, checks tensor hashes, and writes a local_manifest.csv with paths for that machine.
3. Use data/qc_revision_1/local_manifest.csv, phase5_train_normalization.json and phase6/best.pt from the revision directory. The checkpoint is for RGB-to-observed-methane reconstruction. Phase 7 detection still requires its own labelled detection tiles.
4. For Phase 7 use the revised source mask ledger, frozen flyby assignments, and the project detection design. Do not silently substitute the historical set of 2402 patches or its checkpoint. Run the local landmark and mask checks before a long geometry-sensitive training comparison.
"""
    (OUT/"CORRECTED_HANDOFF.md").write_text(report,encoding="utf-8")
    files=[*OUT.glob("*.csv"),*OUT.glob("*.json"),OUT/"CORRECTED_HANDOFF.md",*folder.rglob("*"),*(OUT/"masks").glob("*.npz"),*(OUT/"source_masks").glob("*.tif")]
    files.extend(Path(r["patch_path"]) for r in rr if r["original_sha256"]=="new_source")
    files.extend(ROOT/"scripts"/(s+".py") for s in ("revise_observed_corpus","check_revised_corpus","check_revision_pilot","export_revised_source_masks","recover_revised_overlaps","run_revised_phase6","restore_revised_patches","package_revised_baseline"))
    for key in ("27M00022","21M00034","16M00007","33M00023"):
        files.extend((OUT/"previews").glob("*"+key+"*.png"))
    out=ROOT.parent/"JOVIS_QC_REVISION_1_GPU_UPDATE.zip"
    tmp=out.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for f in files:
            if f.is_file():z.write(f,"JOVIS/"+f.relative_to(ROOT).as_posix())
    with ZipFile(tmp) as z:
        if z.testzip() is not None:raise IOError("Update CRC failure")
    os.replace(tmp,out)
    print(out,out.stat().st_size,checksum(out))
if __name__=="__main__":main()
