#!/usr/bin/env python3
"""Project one verified JunoCam RGB/methane pair and apply geometry QC.

The script is resumable at the pair level. It keeps compact products, metrics,
and logs, while disposable ISIS framelet intermediates are removed only after
the pair has reached a terminal pass/review state.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request


ISIS_RUN = ["/opt/miniforge3/bin/conda", "run", "-n", "isis"]
CHANNELS = ("methane", "red", "green", "blue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--pair", required=True, help="methane RDR product id")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--spice-timeout", type=int, default=240)
    parser.add_argument("--projection-timeout", type=int, default=300)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


class PipelineError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pair_key(row: dict[str, str]) -> str:
    return f"{row['methane_rdr_pid']}__{row['rgb_rdr_pid']}"


def read_pair(project: Path, methane_pid: str) -> dict[str, str]:
    csv_path = project / "phase3b_training_candidates.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        matches = [row for row in csv.DictReader(handle) if row["methane_rdr_pid"] == methane_pid]
    if len(matches) != 1:
        raise PipelineError(f"expected one row for {methane_pid}, found {len(matches)}")
    row = matches[0]
    if row.get("raw_qc_status") != "raw_qc_pass":
        raise PipelineError(f"pair is not raw-QC approved: {row.get('raw_qc_status')}")
    return row


def download_label(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 100:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "JOVIS-phase4/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if len(data) < 100 or b"PDS_VERSION_ID" not in data:
        raise PipelineError(f"invalid PDS label response for {url}")
    temporary.write_bytes(data)
    os.replace(temporary, destination)


def command_text(command: list[str]) -> str:
    return " ".join(command)


def run(
    command: list[str],
    *,
    cwd: Path,
    log,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    log.write(f"\n$ {command_text(command)}\n")
    log.flush()
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    log.write(completed.stdout or "")
    log.write(f"\n[exit={completed.returncode}]\n")
    log.flush()
    if check and completed.returncode != 0:
        raise PipelineError(f"command failed ({completed.returncode}): {command_text(command)}")
    return completed


def read_list(path: Path) -> list[Path]:
    return [Path(line.strip()) for line in path.read_text().splitlines() if line.strip()]


def write_list(path: Path, entries: list[Path]) -> None:
    path.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")


def list_is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    entries = read_list(path)
    return bool(entries) and all((path.parent / entry).exists() for entry in entries)


def log_says_success(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return path.read_text(encoding="utf-8", errors="replace").rstrip().endswith(
            "[exit=0]"
        )
    except OSError:
        return False


def parallel_isis(
    *,
    inputs: list[Path],
    build_command,
    cwd: Path,
    log_dir: Path,
    workers: int,
    timeout: int,
) -> tuple[list[Path], list[dict[str, str]]]:
    successes: list[Path] = []
    failures: list[dict[str, str]] = []
    log_dir.mkdir(parents=True, exist_ok=True)

    def one(item: Path) -> tuple[Path, bool, str]:
        log_path = log_dir / f"{item.stem}.log"
        try:
            with log_path.open("a", encoding="utf-8") as log:
                run(build_command(item), cwd=cwd, log=log, timeout=timeout)
            return item, True, ""
        except (PipelineError, subprocess.TimeoutExpired) as error:
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n[FAILED] {type(error).__name__}: {error}\n")
            return item, False, f"{type(error).__name__}: {error}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(one, item) for item in inputs]
        for future in as_completed(futures):
            item, succeeded, reason = future.result()
            if succeeded:
                successes.append(item)
            else:
                failures.append({"input": str(item), "reason": reason})
    successes.sort(key=str)
    failures.sort(key=lambda entry: entry["input"])
    return successes, failures


def first_output_value(completed: subprocess.CompletedProcess[str]) -> str:
    numeric = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$")
    values = [
        line.strip()
        for line in completed.stdout.splitlines()
        if numeric.fullmatch(line.strip())
    ]
    if not values:
        raise PipelineError("command returned no value")
    return values[0]


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    row = read_pair(project, args.pair)
    key = pair_key(row)
    phase = project / "data" / "phase4"
    work = phase / "work" / key
    product = phase / "products" / key
    status_path = phase / "status" / f"{key}.json"
    log_path = phase / "logs" / f"{key}.log"
    labels = phase / "labels"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if status_path.exists() and not args.force:
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") in {"pass", "review"}:
            print(f"skip terminal pair: {key} ({existing['status']})")
            return 0
    if args.force and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    product.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status: dict[str, object] = {
        "schema": "jovis-phase4-pair/1",
        "pair": key,
        "methane_rdr_pid": row["methane_rdr_pid"],
        "rgb_rdr_pid": row["rgb_rdr_pid"],
        "orbit": int(row["orbit"]),
        "started_at": now(),
        "status": "running",
        "source_raw_qc_status": row["raw_qc_status"],
        "framelets": {},
        "failures": [],
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    try:
        methane_label = labels / f"{row['methane_rdr_pid']}.LBL"
        rgb_label = labels / f"{row['rgb_rdr_pid']}.LBL"
        download_label(row["methane_rdr_label_url"], methane_label)
        download_label(row["rgb_rdr_label_url"], rgb_label)
        for role, source_label, pid, relative_image in (
            ("methane", methane_label, row["methane_rdr_pid"], row["methane_path"]),
            ("rgb", rgb_label, row["rgb_rdr_pid"], row["rgb_path"]),
        ):
            local_label = work / f"{pid}.LBL"
            local_image = work / f"{pid}.IMG"
            if not local_label.exists():
                shutil.copy2(source_label, local_label)
            source_image = (project / relative_image).resolve()
            if not source_image.is_file():
                raise PipelineError(f"missing verified RDR image: {source_image}")
            if not local_image.exists():
                local_image.symlink_to(source_image)
            expected_lists = (
                [work / "methane_METHANE.lis"]
                if role == "methane"
                else [work / f"rgb_{channel}.lis" for channel in ("RED", "GREEN", "BLUE")]
            )
            if not all(list_is_complete(path) for path in expected_lists):
                with log_path.open("a", encoding="utf-8") as log:
                    run(
                        ISIS_RUN
                        + ["junocam2isis", f"from={local_label}", f"to={role}.cub"],
                        cwd=work,
                        log=log,
                        timeout=600,
                    )

        source_lists = {
            "methane": work / "methane_METHANE.lis",
            "red": work / "rgb_RED.lis",
            "green": work / "rgb_GREEN.lis",
            "blue": work / "rgb_BLUE.lis",
        }
        spiced: dict[str, list[Path]] = {}
        for channel, list_path in source_lists.items():
            inputs = read_list(list_path)
            spice_log_dir = work / "logs" / "spice" / channel
            reused = [
                cube
                for cube in inputs
                if log_says_success(spice_log_dir / f"{cube.stem}.log")
            ]
            pending = [cube for cube in inputs if cube not in reused]
            new_successes, failures = parallel_isis(
                inputs=pending,
                build_command=lambda cube: ISIS_RUN
                + ["spiceinit", f"from={cube}", "web=yes"],
                cwd=work,
                log_dir=spice_log_dir,
                workers=args.workers,
                timeout=args.spice_timeout,
            )
            successes = sorted(reused + new_successes, key=str)
            status["framelets"][channel] = {
                "source": len(inputs),
                "spiced": len(successes),
                "spice_failures": failures,
            }
            if len(successes) < 3:
                raise PipelineError(
                    f"{channel}: only {len(successes)}/{len(inputs)} framelets spiced"
                )
            spiced[channel] = successes

        masked_dir = work / "masked"
        masked_dir.mkdir(exist_ok=True)
        masked_methane: list[Path] = []
        with log_path.open("a", encoding="utf-8") as log:
            for cube in spiced["methane"]:
                output = masked_dir / cube.name
                if not output.exists():
                    run(
                        ISIS_RUN
                        + [
                            "specpix",
                            f"from={cube}",
                            f"to={output}",
                            "nullmin=30000",
                            "nullmax=32767",
                        ],
                        cwd=work,
                        log=log,
                        timeout=180,
                    )
                masked_methane.append(output)
        spiced["methane"] = masked_methane

        all_spiced = work / "all_spiced.lis"
        write_list(all_spiced, sorted(sum(spiced.values(), []), key=str))
        with log_path.open("a", encoding="utf-8") as log:
            run(
                ISIS_RUN
                + [
                    "mosrange",
                    f"fromlist={all_spiced}",
                    "to=shared.map",
                    "projection=Equirectangular",
                    "onerror=continue",
                    "londom=180",
                ],
                cwd=work,
                log=log,
                timeout=600,
            )

        projected_dir = work / "projected"
        projected_dir.mkdir(exist_ok=True)
        projected: dict[str, list[Path]] = {}
        for channel, inputs in spiced.items():
            def projection_command(cube: Path) -> list[str]:
                output = projected_dir / f"map_{cube.stem}.cub"
                return ISIS_RUN + [
                    "cam2map",
                    f"from={cube}",
                    f"to={output}",
                    "map=shared.map",
                    "pixres=map",
                    "defaultrange=camera",
                ]

            existing_inputs = [
                cube
                for cube in inputs
                if (projected_dir / f"map_{cube.stem}.cub").exists()
            ]
            pending_inputs = [cube for cube in inputs if cube not in existing_inputs]
            successes, failures = parallel_isis(
                inputs=pending_inputs,
                build_command=projection_command,
                cwd=work,
                log_dir=work / "logs" / "project" / channel,
                workers=args.workers,
                timeout=args.projection_timeout,
            )
            successful_inputs = sorted(existing_inputs + successes, key=str)
            outputs = [
                projected_dir / f"map_{cube.stem}.cub" for cube in successful_inputs
            ]
            status["framelets"][channel].update(
                projected=len(outputs), projection_failures=failures
            )
            # Limb/off-body framelets can legitimately fail cam2map with an
            # ISIS special-pixel angle error. Preserve every failure in the
            # status file and let the final four-channel overlap gate decide
            # usability; an arbitrary per-channel percentage would reject
            # otherwise sound polar observations.
            if len(outputs) < 3:
                raise PipelineError(
                    f"{channel}: only {len(outputs)}/{len(inputs)} framelets projected"
                )
            projected[channel] = outputs
            write_list(projected_dir / f"{channel}_projected.lis", outputs)

        bounds: dict[str, str] = {}
        with log_path.open("a", encoding="utf-8") as log:
            for key_name in (
                "MinimumLatitude",
                "MaximumLatitude",
                "MinimumLongitude",
                "MaximumLongitude",
            ):
                completed = run(
                    ISIS_RUN
                    + [
                        "getkey",
                        "from=shared.map",
                        "grpname=Mapping",
                        f"keyword={key_name}",
                    ],
                    cwd=work,
                    log=log,
                    timeout=60,
                )
                bounds[key_name] = first_output_value(completed)

            common = [
                "grange=user",
                f"minlat={bounds['MinimumLatitude']}",
                f"maxlat={bounds['MaximumLatitude']}",
                f"minlon={bounds['MinimumLongitude']}",
                f"maxlon={bounds['MaximumLongitude']}",
            ]
            for channel in CHANNELS:
                run(
                    ISIS_RUN
                    + [
                        "automos",
                        f"fromlist={projected_dir / f'{channel}_projected.lis'}",
                        f"mosaic={projected_dir / f'{channel}_map.cub'}",
                        *common,
                    ],
                    cwd=work,
                    log=log,
                    timeout=900,
                )

        measurement = subprocess.run(
            [
                sys.executable,
                str(project / "scripts" / "measure_phase4_alignment.py"),
                "--mosaic-dir",
                str(projected_dir),
                "--output-dir",
                str(product),
                "--pair",
                key,
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n$ geometry measurement\n")
            log.write(measurement.stdout)
            log.write(f"\n[exit={measurement.returncode}]\n")
        geometry_path = product / "geometry.json"
        if not geometry_path.exists():
            raise PipelineError("geometry measurement did not produce geometry.json")
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        status["geometry"] = geometry
        status["status"] = geometry["geometric_qc"]
        status["completed_at"] = now()
        status["duration_seconds"] = round(time.monotonic() - started, 3)
        status["work_cleaned"] = not args.keep_work
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        if not args.keep_work:
            shutil.rmtree(work)
        print(json.dumps(status, indent=2))
        return 0
    except Exception as error:
        status["status"] = "failed"
        status["completed_at"] = now()
        status["duration_seconds"] = round(time.monotonic() - started, 3)
        status["error"] = f"{type(error).__name__}: {error}"
        status["work_cleaned"] = False
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[PIPELINE FAILED] {status['error']}\n")
        print(json.dumps(status, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
