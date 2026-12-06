"""Package the Dec 6 data handoff and validate its portable dataset paths."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
AUDIT = Path("data/phase7_clean_2026-12-06")
SOURCES = Path("data/phase7_sources")
FROZEN = SOURCES / "training_ready_2026-12-05"
COHORTS = {
    "rgb_candidate_v9/rgb_geometry": 14882,
    "rgb_candidate_v9/rgb_precise_consensus": 9624,
    "rgb_candidate_v9/rgb_shape_quality": 12028,
    "paired_expanded_verified_v2": 81,
    "methane_candidate_v6/rgb_to_methane": 695,
    "methane_candidate_v6/gap_data": 565,
    **{f"paired_flyby_folds/fold_{number}": 81 for number in range(1, 5)},
}
DATA_ROOTS = [
    AUDIT / name
    for name in (
        "rgb_candidate_v9", "rgb_complete_review", "rgb_heldout_30min_review",
        "rgb_priority_review", "rgb_projected_priority_review", "rgb_unlabelled_review",
        "rgb_pass_7", "pass_1", "paired_expanded_verified_v2", "paired_flyby_folds",
        "paired_verified_atlas", "paired_full_expansion_review", "paired_later_flyby_review",
        "methane_candidate_v5", "methane_candidate_v6", "spectral_final_review",
        "spectral_verification_v6", "spectral_multichannel_rescan", "methane_low_value_rescan_v6",
        "reconstruction_near_duplicate_review",
    )
] + [
    FROZEN / "rgb_geometry", FROZEN / "rgb_shape_quality", FROZEN / "rgb_precise_consensus",
    FROZEN / "final_photo_audit_2026-12-05" / "photo_adjudication.csv",
    FROZEN / "final_photo_audit_2026-12-05" / "concentric_annotation_candidates.csv",
    FROZEN / "gap_methane_2026-12-05" / "portable_verification" / "rgb_to_methane",
    FROZEN / "gap_methane_2026-12-05" / "portable_verification" / "gap_data",
    SOURCES / "mission_search", SOURCES / "jvh_upstream", Path("data/phase5/catalog"),
    Path("data/phase3b/rdr"), Path("data/phase3b_core/labels"), Path("data/phase4/labels"),
]
ALREADY_COMPRESSED = {".png", ".jpg", ".jpeg", ".npz", ".zip", ".gz", ".pt", ".webp"}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def tracked_files():
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "scripts", "Darius", "environment",
         ".gitignore", "phase3*", "phase4*", "phase5*", "phase6*", "*.md"],
        cwd=ROOT,
    ).decode().split("\0")
    return [Path(name) for name in names if name]


def data_files():
    for path in DATA_ROOTS:
        root = ROOT / path
        if not root.exists():
            raise FileNotFoundError(root)
        if root.is_file():
            yield path
        else:
            for file in root.rglob("*"):
                if ".git" not in file.parts and file.suffix not in {".partial", ".tmp"} and file.is_file():
                    yield file.relative_to(ROOT)
    yield from (file.relative_to(ROOT) for file in (ROOT / AUDIT).iterdir() if file.is_file())
    for cohort in ("rgb_geometry", "rgb_shape_quality", "rgb_precise_consensus"):
        folder = ROOT / FROZEN / cohort
        for row in manifest_rows(folder):
            for field in ("image", "score_mask"):
                relative = row[field].replace(chr(92), "/")
                yield (folder / relative).resolve().relative_to(ROOT)
    for row in csv_rows(ROOT / "phase4b_final_manifest.csv"):
        if row["usable_for_phase5"].lower() != "true":
            continue
        folder = ROOT / "data/phase4/products" / row["pair"]
        projected = folder / "observed_rgb_methane.tif"
        if not projected.is_file():
            raise FileNotFoundError(projected)
        yield from (file.relative_to(ROOT) for file in folder.iterdir() if file.is_file())
    for row in manifest_rows(ROOT / AUDIT / "paired_expanded_verified_v2"):
        if row.get("source") and row.get("provenance", {}).get("source_sha256"):
            yield SOURCES / row["source"]


def manifest_rows(folder):
    manifest = folder / "manifest.jsonl"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig") as file:
            return [json.loads(line) for line in file]
    return csv_rows(folder / "manifest.csv")


def portable_assets():
    checked = set()
    for cohort, expected in COHORTS.items():
        folder = AUDIT / cohort
        rows = manifest_rows(ROOT / folder)
        if len(rows) != expected:
            raise ValueError(f"{cohort}: expected {expected} rows, found {len(rows)}")
        for row in rows:
            for field in ("image", "score_mask", "tensor", "patch_path"):
                if not row.get(field):
                    continue
                relative = PurePosixPath(row[field])
                if relative.is_absolute() or ".." in relative.parts or ":" in relative.parts[0]:
                    raise ValueError(f"Nonportable {field} in {cohort}: {relative}")
                checked.add(folder / Path(relative))
    return checked


def verify(archive, paths):
    with ZipFile(archive) as bundle:
        names = {PurePosixPath(name) for name in bundle.namelist()}
        missing = {PurePosixPath("JOVIS", *path.parts) for path in paths} - names
        if missing:
            raise ValueError(f"Missing archive members: {sorted(missing)[:10]}")
        bad = bundle.testzip()
        if bad:
            raise ValueError(f"CRC verification failed: {bad}")
    with archive.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve()
    staging = archive.with_suffix(".zip.partial")
    checksum = archive.with_suffix(".sha256")
    if any(file.exists() for file in (archive, staging, checksum)):
        raise FileExistsError("Choose a new archive path or move the prior output first.")
    paths = sorted(set(tracked_files()) | set(data_files()), key=lambda path: path.as_posix())
    missing_assets = portable_assets() - set(paths)
    if missing_assets:
        raise ValueError(f"Dataset references missing assets: {sorted(missing_assets)[:10]}")
    if not all((ROOT / path).is_file() for path in paths):
        raise FileNotFoundError("One or more selected files are missing.")
    print(f"Packaging {len(paths):,} files.", flush=True)
    with ZipFile(staging, "x", allowZip64=True) as bundle:
        for i, path in enumerate(paths, start=1):
            compression = ZIP_STORED if path.suffix.lower() in ALREADY_COMPRESSED else ZIP_DEFLATED
            bundle.write(ROOT / path, (Path("JOVIS") / path).as_posix(), compression, compresslevel=1)
            if i % 20000 == 0:
                print(f"Archived {i:,}/{len(paths):,} files.", flush=True)
    print("Checking archive members, CRCs and SHA-256.", flush=True)
    digest = verify(staging, paths)
    staging.rename(archive)
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(f"{archive} ({archive.stat().st_size:,} bytes)\nSHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
