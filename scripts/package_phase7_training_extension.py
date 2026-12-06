"""Export the optional measured training expansion with the fixed paired holdout."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from build_phase7_rgb_geometry import DEST
from export_phase7_training_geometry import coco_export
from phase7_geometry import poly_mask
from train_phase7_detector import scene_records

TARGET = DEST / "paired_geometry_augmented_train"
ORIGINAL = DEST / "paired_geometry_expanded"


def main():
    original = scene_records(ORIGINAL)
    extended = scene_records(TARGET)
    key = {record["id"]: record for record in original}
    added = [record for record in extended if record["id"] not in key]
    if [record for record in extended if record["id"] in key] != original or not added:
        raise ValueError("This package must retain every original scene and add labelled training scenes")
    if any(record["split"] != "train" for record in added):
        raise ValueError("The fixed evaluation set cannot be extended")
    for record in extended:
        asset = record["tensor"]
        with np.load(TARGET / asset) as data:
            observed, valid, score = (data[key] for key in ("observed", "input_valid_mask", "score_mask"))
            if observed.shape != (4, 128, 128) or (score & ~valid).any() or (observed[:, ~valid] != 0).any():
                raise ValueError(f"{asset} contains invalid supervision")
            for label in record["objects"]:
                polygon = np.asarray(label["polygon"])
                pixels = poly_mask(polygon, 128, 128)
                if valid[pixels].mean() < .95 or np.any(pixels & valid & ~score):
                    raise ValueError(f"{asset} does not meet the coverage gate")
            if record["id"] in key:
                with np.load(ORIGINAL / asset) as prior:
                    if any(not np.array_equal(data[key], prior[key]) for key in data.files):
                        raise ValueError(f"{asset} changed from the benchmark")
    for split in ("train", "validation", "test"):
        cohort = [record for record in extended if record["split"] == split]
        (TARGET / f"instances_{split}.json").write_text(
            json.dumps(coco_export(TARGET, cohort), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (TARGET / "README.md").write_text(
        """# JOVIS paired training expansion

This is a full portable copy of the paired dataset with five additional directly drawn, coverage-checked training positives. There are 40 regions from 17 source pairs, with 29 reviewed ellipse annotations and 11 reviewed background regions. The training split has 22 regions, including 17 annotated vortices. The seven validation and eleven test regions are identical to the frozen paired benchmark, including labels and measured pixels. No predicted ellipses became targets.

The training loader in the main data ZIP can use this directory in place of its paired_geometry directory. The base benchmark and transfer results use the 35-region directory in the main ZIP. Extension runs are labelled separately. The windows are in methane, red, green, blue order. Use the common measured-pixel mask in both modalities and apply the score mask when training or evaluating. The COCO-style polygon files point to NPZ assets, which require the paired loader or an equivalent reader.

The train, validation and test flybys and source exposures are disjoint. The evaluation is restricted to the reviewed regions. The dark grey stripes in the previews indicate pixels outside common measured coverage.
""", encoding="utf-8")
    output = DEST.parents[3] / "JOVIS_PAIRED_TRAINING_EXPANSION_2026-12-05.zip"
    files = sorted(path for path in TARGET.rglob("*") if path.is_file())
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, f"paired_geometry_augmented_train/{path.relative_to(TARGET).as_posix()}")
        archive.write(DEST / "model_candidate_atlas/manual_outlines.csv", "candidate_review/manual_outlines.csv")
        archive.write(DEST / "model_candidate_atlas/index.csv", "candidate_review/index.csv")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or len(archive.infolist()) != len(files) + 2:
            raise ValueError("Extension ZIP failed verification")
        for record in extended:
            with np.load(archive.open("paired_geometry_augmented_train/" + record["tensor"])) as p:
                if p["observed"].shape != (4, 128, 128):
                    raise ValueError("ZIP tensor failed verification")
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output}  {len(extended)} regions  {len(added)} new ellipse labels  {digest}", flush=True)


if __name__ == "__main__":
    main()
