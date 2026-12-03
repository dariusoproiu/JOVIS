"""Require a release for the exact dataset before training or shipping trained weights."""
import json
from revise_observed_corpus import OUT, checksum


def require_geometry_release():
    decision = json.loads((OUT / "geometry_decision.json").read_text())
    manifest_hash = checksum(OUT / "phase5_dataset_manifest.csv")
    if decision.get("approved_for_pixel_supervision") is not True or decision.get("manifest_sha256") != manifest_hash:
        raise RuntimeError("RGB/methane geometry has not been released for this manifest")
