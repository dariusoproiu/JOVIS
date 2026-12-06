"""Reproduce the frozen precision benchmarks with the shipped model weights."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from run_phase7_precision_ellipse_pipeline import FAMILIES

CROP_SETTINGS = {
    "crop48": (48, False),
    "crop80": (80, False),
    "affine72": (72, True),
}


def command(script, *args):
    subprocess.run([sys.executable, Path(__file__).with_name(script), *map(str, args)], check=True)


def copy_checkpoint(root, out, item):
    target = out / item
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / item, target)


def rgb(data, bundle, out, threads):
    settings = bundle / "global_validation.json"
    frozen = json.loads(settings.read_bytes())
    for name in frozen["selected"]["members"]:
        weights, _, _ = FAMILIES[name]
        copy_checkpoint(bundle, out, f"{weights}/{frozen['family_selections'][name]['checkpoint']}")
    command("cache_phase7_ellipse_proposals.py", data / "rgb_geometry", out / "proposals_rgb",
            bundle / "initialization/rgb_ellipse_detector.pt", "--side", 192, "--threads", threads, "--split", "test")
    for name in frozen["selected"]["members"]:
        side, affine = CROP_SETTINGS[name]
        _, suffix, _ = FAMILIES[name]
        extra = ["--canonical"] if affine else []
        command("build_phase7_refinement_eval_bank.py", data / "rgb_geometry", out / "proposals_rgb/test.npz",
                out / f"test_bank{suffix}", "--size", side, "--split", "test", *extra)
    command("run_phase7_precision_ellipse_pipeline.py", data / "rgb_geometry", out, out / "rgb_test_metrics.json",
            "--threads", threads, "--frozen", settings)
    for folder in ("rgb_geometry", "rgb_shape_quality", "rgb_precise_consensus"):
        command("verify_phase7_precise_overlap.py", data / folder, out / "proposals_rgb/test.npz",
                out / "test_refined.npz", out / f"{folder}_exact.json",
                "--same-candidate", out / "test_refined_unpruned.npz")


def paired(data, bundle, out, threads):
    settings = bundle / "paired_precision_validation.json"
    selected = json.loads(settings.read_bytes())["selected"]
    if selected["checkpoint"] is not None:
        copy_checkpoint(bundle, out, selected["checkpoint"])
    for arm in ("rgb", "methane"):
        extras = ("--methane",) if arm == "methane" else ()
        proposal_set = out / f"paired_proposals_{arm}"
        command("cache_phase7_ellipse_proposals.py", data / "paired_precision", proposal_set,
                bundle / f"initialization/paired_ellipse_{arm}.pt", "--split", "test", "--threads", threads,
                "--paired-stretch", *extras)
        command("build_phase7_refinement_eval_bank.py", data / "paired_precision", proposal_set / "test.npz",
                out / f"paired_{arm}_test_bank", "--split", "test", "--size", 80)
    command("run_phase7_paired_precision.py", data / "paired_precision", out, out / "paired_test_metrics.json",
            "--frozen", settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory with the original and precision data extracted")
    parser.add_argument("bundle", type=Path, help="directory containing the supplied validation settings and weights")
    parser.add_argument("output", type=Path, help="new directory for reproduced metrics and predictions")
    parser.add_argument("--task", choices=("rgb", "paired", "both"), default="both")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.task in ("rgb", "both"):
        rgb(args.data, args.bundle, args.output, args.threads)
    if args.task in ("paired", "both"):
        paired(args.data, args.bundle, args.output, args.threads)


if __name__ == "__main__":
    main()
