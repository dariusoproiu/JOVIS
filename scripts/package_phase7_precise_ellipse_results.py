"""Package the final frozen configurations, refiner weights, metrics, and overlays."""
import hashlib
import json
import zipfile

from phase7_geometry import ROOT, SOURCES
from run_phase7_precision_ellipse_pipeline import FAMILIES

BASE = SOURCES / "training_ready_2026-12-05"
WORK = BASE / "ellipse_refinement"
OUTPUT = ROOT.parent / "JOVIS_PRECISE_ELLIPSE_RESULTS_2026-12-05.zip"

CODE = (
    "phase7_geometry.py", "train_phase7_detector.py", "train_phase7_ellipse_detector.py",
    "cache_phase7_ellipse_proposals.py", "build_phase7_ellipse_patches.py", "phase7_canonical_ellipse.py",
    "build_phase7_refinement_eval_bank.py", "build_phase7_refiner_proposal_training.py",
    "train_phase7_ellipse_refiner.py", "evaluate_phase7_ellipse_refiner.py", "phase7_rgb_rim_refinement.py",
    "run_phase7_precision_ellipse_pipeline.py", "run_phase7_paired_precision.py",
    "verify_phase7_precise_overlap.py", "reproduce_phase7_precision_ellipses.py",
)
SCORED = (
    ("Frozen RGB benchmark", "rgb_frozen_exact.json"),
    ("RGB filtered references", "rgb_filtered_exact.json"),
    ("RGB consensus references", "rgb_precise_exact.json"),
    ("Paired regions / RGB proposals", "paired_exact_rgb.json"),
    ("Paired regions / RGB + measured methane proposals", "paired_exact_methane.json"),
)


def read(name):
    return json.loads((WORK / name).read_bytes())


def fmt(value):
    return f"{value:.3f}"


def write_report(global_settings, paired_settings, results):
    rows = []
    for (name, _), result in zip(SCORED, results):
        old, new = result["original"], result["refined"]
        values = (name, result["scenes"], result["reference_objects"],
                  fmt(old["ap50"]), fmt(new["ap50"]), fmt(old["ap75"]), fmt(new["ap75"]),
                  fmt(old["ap85"]), fmt(new["ap85"]))
        rows.append("| " + " | ".join(map(str, values)) + " |")
    table = "\n".join(rows)
    frozen = results[0]["same_candidate_matches"]
    matched = frozen["instances"]
    old, new = frozen["original"], frozen["refined"]
    diagnostic = read("validation_localization_oracle.json")["results"]
    rgb = global_settings["selected"]
    fit_variants = {
        "crop48": "48-pixel isotropic RGB crops",
        "crop80": "80-pixel isotropic RGB crops",
        "affine72": "72-pixel rotated and scaled RGB crops",
    }
    sources = ", ".join(fit_variants[name] for name in rgb["members"])
    (WORK / "PRECISION_RESULTS.md").write_text(f"""# Phase 7 precision ellipse fitting

The refiner runs after the original oriented detector. It views a crop taken directly from the source image, estimates an updated centre, semiaxes and orientation, and checks the estimate against the scored area. We tried three crop designs and selected the configuration on the original RGB validation scenes. The chosen design uses {sources}. Its selected validation AP50 is {rgb["ap50"]:.3f} and its strict AP75 is {rgb["ap75"]:.3f}. The test run did not change those settings.

| Test reference set | Scenes or regions | Outlines | Original AP50 | Refined AP50 | Original AP75 | Refined AP75 | Original AP85 | Refined AP85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

The overlap check uses 96-point ellipse polygons and a separate polygon intersection library. Adjusted and original runs use the same test scenes and the same reference shapes within each row. The three RGB rows share test flybys and include partly overlapping references. The last two rows use the revised paired annotations and cover the same seven vortices in PJ33 and PJ34. These are reviewed-region pilot results. The paired refiner was selected once from the two input arms together and applies to both. Its local image input is RGB. The methane condition changes which first-stage proposals reach the refiner.

The validation error breakdown found that semiaxis estimates contributed the most to failing the 75% threshold. Among already matched validation proposals, substituting only the reference axes would raise the fraction passing 75% IoU from {diagnostic["raw"]["fraction_above_iou75"]:.1%} to {diagnostic["reference_axes"]["fraction_above_iou75"]:.1%}. Substituting only the centre gave {diagnostic["reference_centre"]["fraction_above_iou75"]:.1%}, and only the angle gave {diagnostic["reference_orientation"]["fraction_above_iou75"]:.1%}. Those substitutions use the known reference and serve as an error diagnostic.

The frozen RGB same-candidate audit examined {matched:,} test objects with an original detection of at least 0.50 IoU and 0.20 confidence. Comparing centre, axes and orientation before suppression preserves the same original candidate. Median overlap changed from {old["iou"]:.3f} to {new["iou"]:.3f}, centre error from {old["centre_error_original_px"]:.2f} to {new["centre_error_original_px"]:.2f} native pixels, major semiaxis error from {old["major_error_original_px"]:.2f} to {new["major_error_original_px"]:.2f} native pixels and minor semiaxis error from {old["minor_error_original_px"]:.2f} to {new["minor_error_original_px"]:.2f} native pixels. The angle comparison applies to reference aspect ratios of at least 1.15.

The separate precision data archive provides 6,640 RGB consensus labels and 26 twice-reviewed paired labels. The original frozen benchmark remains the reference for comparison with the first-phase results. The consensus subset favours well-supported outlines. For population morphology, use the cross-check of the published aggregate physical dimensions. The labels describe the apparent cloud boundary.

## Reproduce the test

Extract the original training-data, precision-data and precision-results archives into the same directory. Install NumPy, Pillow, SciPy, PyTorch, OpenCV and Shapely. From the extracted directory, run the following command using a new output directory.

    python scripts/reproduce_phase7_precision_ellipses.py . precision_models precision_reproduction --threads 5

The command rebuilds the test proposals and image crops and runs the supplied frozen configurations. Prediction arrays store confidence, centre, ordered semiaxes and clockwise radians on the inference grid. Multiply RGB grid coordinates and radii by 2 to express them on the 384-pixel source image. Paired coordinates are on the original 128-pixel grid. The RGB comparison overlay shows original outputs at score 0.2 and new outputs at the chosen validation cutoff of {rgb["cutoff"]:.2f}. The paired overlays use score 0.2 for both.

The paired shape evidence is preliminary given its seven test positives. The convolutional refiner and the existing baselines are packaged here. The proposed MGV-DETR remains a separate architecture experiment.
""", encoding="utf-8")


def members(global_settings, paired_settings):
    yield WORK / "PRECISION_RESULTS.md", "PRECISION_RESULTS.md"
    for file in ("global_validation.json", "paired_precision_validation.json", "rgb_test_metrics.json",
                 "paired_precision_test.json", "validation_refiner48.json", "validation_refiner80.json",
                  "validation_canonical.json", "validation_localization_oracle.json", *(x[1] for x in SCORED)):
        yield WORK / file, "precision_models/" + file
    for name in global_settings["selected"]["members"]:
        directory, _, _ = FAMILIES[name]
        file = f"{directory}/{global_settings['family_selections'][name]['checkpoint']}"
        yield WORK / file, "precision_models/" + file
    pair = paired_settings["selected"]["checkpoint"]
    if pair:
        yield WORK / pair, "precision_models/" + pair
    yield BASE / "rgb_ellipse_run/best.pt", "precision_models/initialization/rgb_ellipse_detector.pt"
    for mode in ("rgb", "methane"):
        yield BASE / f"transfer_ellipse_{mode}/best.pt", f"precision_models/initialization/paired_ellipse_{mode}.pt"
        yield WORK / f"paired_proposals_{mode}/test.npz", f"predictions/paired_original_{mode}.npz"
        yield WORK / f"paired_refined_{mode}.npz", f"predictions/paired_refined_{mode}.npz"
    for file, target in (("proposals_rgb/test.npz", "rgb_original.npz"),
                         ("test_refined.npz", "rgb_refined.npz"),
                         ("test_refined_unpruned.npz", "rgb_refined_original_order.npz")):
        yield WORK / file, f"predictions/{target}"
    for path in sorted((WORK / "precision_figures").glob("*.png")):
        yield path, "review/" + path.name
    for directory in ("refiner", "refiner_proposal_80", "refiner_canonical", "refiner_paired"):
        yield WORK / directory / "training.json", f"audit/{directory}_training.json"
    for script in CODE:
        yield ROOT / "scripts" / script, "scripts/" + script


def main():
    global_settings = read("global_validation.json")
    paired_settings = read("paired_precision_validation.json")
    results = [read(file) for _, file in SCORED]
    write_report(global_settings, paired_settings, results)
    payload = list(members(global_settings, paired_settings))
    provisional = OUTPUT.with_suffix(".partial")
    with zipfile.ZipFile(provisional, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for path, target in payload:
            archive.write(path, target)
    with zipfile.ZipFile(provisional) as archive:
        if archive.testzip() is not None or len(set(archive.namelist())) != len(payload):
            raise ValueError("The ellipse results ZIP failed verification")
    provisional.replace(OUTPUT)
    with OUTPUT.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    OUTPUT.with_suffix(".zip.sha256").write_text(f"{digest}  {OUTPUT.name}\n", encoding="ascii")
    print(f"{OUTPUT}  {len(payload)} files  {OUTPUT.stat().st_size} bytes  {digest}", flush=True)


if __name__ == "__main__":
    main()
