"""Build the portable gap-filling and RGB-to-methane data handoff."""
import hashlib
import json
import posixpath
import zipfile

from phase7_geometry import ROOT, SOURCES, rows
from train_phase7_detector import scene_records

BASE=SOURCES/"training_ready_2026-12-05"
WORK=BASE/"gap_methane_2026-12-05"
OUT=ROOT.parent/"JOVIS_METHANE_GAP_DATA_2026-12-05.zip"
SCRIPTS=("phase7_geometry.py","train_phase7_detector.py","train_phase7_ellipse_detector.py",
         "freeze_phase7_gap_holdouts.py","train_phase7_methane_gap.py","select_phase7_gap_model.py",
         "materialize_phase7_gap_inputs.py","render_phase7_gap_review.py","verify_phase7_gap_release.py",
          "train_phase7_reconstruction.py","train_phase6_unet_baseline.py","fit_phase7_rgb_methane_baselines.py",
         "reproduce_phase7_methane_handoff.py")
RUNS=("rgb","natural_measured","natural_filled","stress_measured","stress_filled")


def payload(path):
    return json.loads(path.read_bytes())


def metrics_table():
    names={
        "rgb":"RGB only, both cohorts",
        "natural_measured":"Natural missingness / measured methane",
        "natural_filled":"Natural missingness / measured + estimated",
        "stress_measured":"Hidden strip / measured methane",
        "stress_filled":"Hidden strip / measured + estimated",
    }
    cells=[]
    for run in RUNS:
        boxes=payload(WORK/f"paired_runs/box_{run}/metrics.json")["test"]
        shapes=payload(WORK/f"paired_runs/ellipse_{run}/metrics.json")
        cells.append(f'| {names[run]} | {boxes["ap50"]:.3f} | {boxes["tp"]}/7 | {boxes["fp"]} | '
                     f'{shapes["test_ap50"]["ellipse_ap"]:.3f} | {shapes["test_ap75"]["ellipse_ap"]:.3f} |')
    return "\n".join(cells)


def readme():
    source=payload(WORK/"source_summary.json")
    masked=payload(WORK/"gap_test_metrics.json")
    choice=masked["validation_selected_method"]
    test=masked["test"][choice]["all"]
    baseline=masked["test"]["spatial"]["all"]
    natural=payload(WORK/"materialized_summary.json")
    quality=payload(WORK/"quality_verification.json")
    rgb=payload(WORK/"rgb_to_methane_data/summary.json")
    reconstructed=payload(WORK/"rgb_to_methane_run/metrics.json")["test"]
    regression=payload(WORK/"rgb_to_methane_data/rgb_only_regression_baselines.json")
    closest=regression["selected"]
    simplest=regression["stats"]["test"][closest]["all"]["mae"]
    methods="\n".join(f'| {name} | {m["all"]["mae"]:.2f} | {m["all"]["rmse"]:.2f} | {m["all"]["mean_case_mae"]:.2f} |'
        for name,m in masked["test"].items())
    detectors=metrics_table()
    natural_scored=natural["source_predictions"]["test"]["detector_natural_fill_pixels_scored"]
    synthetic_scored=natural["source_predictions"]["test"]["detector_synthetic_filled_scored_pixels"]
    readme=f"""# JOVIS final methane data handoff

The archive can be unpacked in a new directory. It contains both methane experiments, the labelled detector inputs for a matched gap-fill comparison, measured data, masks, and reproducible baseline checkpoints. The original RGB detection and precision geometry archives are complementary.

## Gap-filling dataset and test

There are {source["windows"]} registered 128-by-128 source windows. The train, validation, and test splits contain {source["split_counts"]["train"]["windows"]}, {source["split_counts"]["validation"]["windows"]}, and {source["split_counts"]["test"]["windows"]} windows. Source products and flybys are disjoint between these splits. Validation is concentrated in PJ31 and the test windows are split across PJ33 and PJ34. The split manifests and original source receipts define their provenance.

The incomplete-methane model uses separately measured RGB, the surviving methane, and validity masks. It preserves screened measured methane bit-for-bit. It fills only where RGB is usable and the closest accepted methane is at most 12 pixels away. Unavailable pixels beyond that support remain masked. The data keeps source-coverage gaps, quality-screened areas, and estimated pixels identifiable. Estimates describe the methane-filter image signal in source RDR units.

The collection includes {natural["genuine_projected_examples"]} separate, locally checked projected examples with {natural["genuine_projected_pixels"]:,} estimated pixels where a methane framelet supplied no measurement. These examples are for visual review. Quantitative evaluation masks previously measured pixels, using compact holes, framelet-like strips and patterns drawn solely from the training split. Measured values outside the artificial holes are available to the estimator. Values hidden from input are the only targets scored. There are {quality["test"]["cases"]} such test cases on {quality["test"]["windows"]} windows from PJ33 and PJ34.

| Gap method | Held-out pooled MAE | Held-out pooled RMSE | Mean per-case MAE |
| --- | ---: | ---: | ---: |
{methods}

The validation-selected method was {choice}. It scored {test["mae"]:.2f} MAE across {test["pixels"]:,} hidden measured pixels. Spatial-only interpolation scored {baseline["mae"]:.2f}. The CSVs break down error by window, source pair and mask type. The independent verification also reports error versus distance to surviving measurements. This error is calibrated on fabricated holes in measured pixels. Exact values inside naturally absent regions remain unknown.

### Input contract

- `gap_data/windows/` stores original `raw_observed` in methane, red, green, blue order. `source_valid_mask` marks separately supported, in-range values. `band_valid_mask` marks independently quality-screened channel inputs. `joint_valid_mask` and `target_valid_mask` preserve the measurements approved for supervised comparisons. `alignment_mask` identifies regions used to support registration.
- `gap_data/estimates/` contains the derived methane arrays. `methane_completed` preserves accepted measurements and adds estimates through `methane_estimated_mask`. The two flags `source_missing_estimated_mask` and `quality_estimated_mask` separate physically missing coverage from screened values. `methane_completed_source_gaps_only` applies just the source-gap estimates. The distance array records how far each estimate is from the closest retained measured methane pixel. Always read the companion masks.
- `holdout_train.npz`, `holdout_validation.npz`, and `holdout_test.npz` specify artificial masks and measurement targets with packed bits in row-major order. See `mask_protocol.json`. Hidden measurements are supervised targets.
- `genuine_gap_examples.csv` links the unlabelled genuine-coverage examples to their source and estimate files. Framelet coverage verifies the missing measurement.

## Matched detector data

The two detector directories each have the same 37 reviewed regions with the same 26 ellipse labels, eleven reviewed background regions, and unchanged scoring masks. The natural version uses the recovered independent band masks. The hidden-strip version introduces a controlled methane-only strip intersecting each reviewed region, allowing a test of effects on vortex detection and geometry. Its measured truth is stored in a separate audit directory. RGB and score masks are identical across the three detector arms. Source methane and its normalization are also identical between the measured and filled arms wherever actual measurements are available. The only change is the filled values supplied in the missing areas.

| Detector input | Box AP50 | Box hits | Box false positives | Ellipse AP50 | Ellipse AP75 |
| --- | ---: | ---: | ---: | ---: | ---: |
{detectors}

These are pilot results on seven test vortices. The natural arm has {natural_scored} estimates inside its original scored test regions. Its estimates add surrounding context. The controlled hidden-strip arm places {synthetic_scored:,} estimates inside those same scored regions. Actual coverage holes in the additional source examples lack frozen vortex labels, so the hidden-strip arm is the direct test of ellipse fitting across an interrupted methane input.

Use the same manifest directory and initialization for all arms. The examples below show the ellipse baseline with controlled missingness. For the logged box baseline use the box trainer, the box initialization checkpoint and the additional `--augment` flag.

    python scripts/train_phase7_ellipse_detector.py gap_data/detector_hidden_strip runs_shape_rgb --mode rgb --paired-stretch --epochs 20 --batch-size 8 --threads 3 --init-checkpoint initialization/rgb_ellipse_first_epoch.pt
    python scripts/train_phase7_ellipse_detector.py gap_data/detector_hidden_strip runs_shape_observed --mode rgb-methane --paired-stretch --epochs 20 --batch-size 8 --threads 3 --init-checkpoint initialization/rgb_ellipse_first_epoch.pt
    python scripts/train_phase7_ellipse_detector.py gap_data/detector_hidden_strip runs_shape_filled --mode rgb-methane --methane-fill --paired-stretch --epochs 20 --batch-size 8 --threads 3 --init-checkpoint initialization/rgb_ellipse_first_epoch.pt

## Separate RGB-to-methane training data

The `rgb_to_methane` folder contains {sum(k["windows"] for k in rgb["splits"].values())} verified windows. Its splits contain {rgb["splits"]["train"]["windows"]} training, {rgb["splits"]["validation"]["windows"]} validation and {rgb["splits"]["test"]["windows"]} test windows. One older training crop was withheld under the 4,096-pixel gate and normalization was recomputed from training pixels. The frozen 12-window comparison is retained. The model sees only RGB. The measured methane channel is a supervision and evaluation target.

The RGB-only U-Net yielded {reconstructed["all_test"]["mae_rdr"]:.2f} MAE on its {rgb["splits"]["test"]["windows"]}-window test set. The validation-selected RGB-only {closest} regression scored {simplest:.2f} on those same windows. Coefficients and all alternate regressions are included. The RGB-only experiment and the masked gap-filling task use different information and evaluation cohorts. Each has its own model and metrics.

    python scripts/train_phase7_reconstruction.py rgb_to_methane runs_rgb_to_methane --epochs 7 --batch-size 12 --threads 4

Install Python with NumPy, SciPy, Pillow, PyTorch and OpenCV (headless works). Gap mask production, model training and selection are included under scripts. The model checkpoints, validation selection, tests, and derived data have already been built. Reproduce the released scores from the extracted archive with:

    python scripts/reproduce_phase7_methane_handoff.py . results_reproduced

## Other final JOVIS datasets

- `JOVIS_TRAINING_DATA_2026-12-05.zip` contains 15,740 RGB detector scenes, the full geometry annotations, and the original matched paired pilot.
- `JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip` contains the higher-agreement 6,640 RGB ellipse observations and the reviewed paired precision set. Extract alongside the main training-data archive for its source RGB images.
- `JOVIS_PRECISE_ELLIPSE_RESULTS_2026-12-05.zip` contains the fitted ellipse refiner and its results. The convolutional baselines can serve as controls for later architectures.
"""
    (WORK/"START_HERE.md").write_text(readme,encoding="utf-8")
    index="""# JOVIS data ready for training

| Experiment | Authoritative data directory | Archive |
| --- | --- | --- |
| Full RGB vortex detection | rgb_geometry | JOVIS_TRAINING_DATA_2026-12-05.zip |
| High-agreement ellipse fitting | rgb_precise_consensus | JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip with the original RGB image archive |
| Matched measured RGB and methane | paired_precision | JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip |
| Fill missing methane using RGB and surviving measurements | gap_data | JOVIS_METHANE_GAP_DATA_2026-12-05.zip |
| Detector comparison with measured and estimated channels | gap_data/detector_natural and gap_data/detector_hidden_strip | JOVIS_METHANE_GAP_DATA_2026-12-05.zip |
| Predict methane from RGB alone | rgb_to_methane | JOVIS_METHANE_GAP_DATA_2026-12-05.zip |

Ellipse-level and pixel-level tasks have separate score masks. Keep flyby splits fixed. Every estimated pixel is marked where it is supplied to a detector. Measured inputs and reference truth remain available.

The paired detector comparison supports a pilot with seven held-out vortices. A broader paired detector claim will need an independent expanded test. Genuinely absent pixel values have no measured truth in their source observation.
"""
    (ROOT/"DATA_READY_2026-12-05.md").write_text(index,encoding="utf-8")


def members():
    yield WORK/"START_HERE.md","START_HERE.md"
    yield ROOT/"DATA_READY_2026-12-05.md","DATA_READY_2026-12-05.md"
    names=("manifest.jsonl","source_summary.json","mask_protocol.json","holdout_train.npz",
           "holdout_validation.npz","holdout_test.npz","gap_selection.json","gap_test_metrics.json","mixed_validation.json",
            "quality_verification.json","validation_case_metrics.csv","test_case_metrics.csv","materialized_summary.json",
           "prior_archive_checks.json",
           "genuine_gap_examples.csv","real_manifest.csv","true_gap_search.json","unet_best.pt","unet_mixed_best.pt")
    for item in names:
        yield WORK/item,"gap_data/"+item
    for dataset in ("windows","estimates","detector_natural","detector_hidden_strip","stress_truth","review","paired_runs"):
        for path in sorted((WORK/dataset).rglob("*")):
            if path.is_file():
                yield path,"gap_data/"+path.relative_to(WORK).as_posix()
    for folder in (WORK,WORK/"survey",WORK/"masked_survey"):
        for r in rows(folder/"real_manifest.csv"):
            path=folder/r["tensor"]
            yield path,"gap_data/"+path.relative_to(WORK).as_posix()
    for r in rows(WORK/"genuine_gap_examples.csv"):
        yield WORK/r["estimates"],"gap_data/"+r["estimates"]
    for folder in ("survey","masked_survey"):
        for f in ("real_manifest.csv","true_gap_search.json"):
            yield WORK/folder/f,"gap_data/"+folder+"/"+f
    for path in sorted((WORK/"rgb_to_methane_data").rglob("*")):
        if path.is_file():
            yield path,"rgb_to_methane/"+path.relative_to(WORK/"rgb_to_methane_data").as_posix()
    for path in sorted((WORK/"rgb_to_methane_run").glob("*")):
        yield path,"rgb_to_methane_run/"+path.name
    for path in sorted((BASE/"cross_dataset_initialization").glob("*.pt")):
        yield path,"initialization/"+path.name
    for name in SCRIPTS:
        yield ROOT/"scripts"/name,"scripts/"+name


def verify(archive, wanted):
    if archive.testzip() is not None:
        raise ValueError("ZIP CRC check failed")
    names=set(archive.namelist())
    if len(names)!=len(wanted):
        raise ValueError("Duplicate or omitted archive entries")

    def get_lines(name):
        return [json.loads(line) for line in archive.read(name).splitlines()]

    for data in ("gap_data","gap_data/detector_natural","gap_data/detector_hidden_strip"):
        for row in get_lines(data+"/manifest.jsonl"):
            if posixpath.normpath(data+"/"+row["tensor"]) not in names:
                raise ValueError(f"{row['id']} is missing its input tensor")
            if data=="gap_data" and f"gap_data/estimates/{row['id']}.npz" not in names:
                raise ValueError(f"{row['id']} is missing its estimates")
    for row in rows(WORK/"genuine_gap_examples.csv"):
        for path in (row["tensor"],row["estimates"]):
            if "gap_data/"+path not in names:
                raise ValueError(f"{row['id']} is missing genuine gap provenance or estimates")
    for row in rows(WORK/"rgb_to_methane_data/manifest.csv"):
        if "rgb_to_methane/"+row["patch_path"] not in names:
            raise ValueError("Missing portable reconstruction patch")


def main():
    readme()
    pairs=list(members())
    partial=OUT.with_suffix(".partial")
    with zipfile.ZipFile(partial,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
        for path,member in pairs:
            archive.write(path,member,compress_type=zipfile.ZIP_STORED if path.suffix==".npz" else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(partial) as archive:
        verify(archive,pairs)
    partial.replace(OUT)
    with OUT.open("rb") as file:
        sha=hashlib.file_digest(file,"sha256").hexdigest()
    OUT.with_suffix(".zip.sha256").write_text(f"{sha}  {OUT.name}\n",encoding="ascii")
    print(OUT, len(pairs), OUT.stat().st_size, sha,flush=True)


if __name__=="__main__":
    main()
