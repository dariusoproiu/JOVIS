"""Inventory official JunoCam RGB and methane RDRs and verify their source bytes."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
from pathlib import Path
import re
import threading
from urllib.parse import urljoin

import requests

from phase7_geometry import ROOT, SOURCES, csv_write, json_write, rows
from stage_phase4b_alternate_rgb import parse_label, scalar, integer

BASE = SOURCES / "mission_search"
PDS = "https://planetarydata.jpl.nasa.gov/img/data/juno/"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/JUNO/kernels/"
CLIENTS = threading.local()


def client():
    if not hasattr(CLIENTS, "session"):
        CLIENTS.session = requests.Session()
        CLIENTS.session.headers["User-Agent"] = "JOVIS-JunoCam-research/1.0"
    return CLIENTS.session


PRODUCT = re.compile(r"JNCR_(\d{7})_(\d{2})([CM])\d{5}_V(\d{2})")


def md5(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def read_products():
    products = {}
    for path in sorted((ROOT / "data/phase3b/indexes").glob("*_INDEX.TAB")):
        volume = path.name.split("_INDEX")[0]
        with path.open(encoding="ascii", errors="replace", newline="") as stream:
            for row in csv.reader(stream):
                pid = row[3].strip().strip('"')
                hit = PRODUCT.fullmatch(pid)
                if (hit is None or row[12].strip().strip('"') != "JUPITER"
                        or re.search(r"content[- ]free", row[7], re.I)):
                    continue
                key = pid.rsplit("_V", 1)[0]
                if key in products and products[key]["pid"] > pid:
                    continue
                relative = row[13].strip().strip(chr(34))
                if "/" not in relative:
                    relative = f"DATA/RDR/JUPITER/ORBIT_{int(hit[2]):02d}/{pid}.LBL"
                url = urljoin(PDS, f"{volume}/{relative}")
                products[key] = dict(pid=pid, orbit=int(hit[2]), role=hit[3], date=hit[1],
                                     start=row[4].strip().strip('"'), label_url=url,
                                     label_md5=row[15].strip().strip('"').lower())
    roles = {mode: {r["orbit"] for r in products.values() if r["role"] == mode} for mode in ("M", "C")}
    together = roles["M"] & roles["C"]
    return sorted((r for r in products.values() if r["orbit"] in together),
                  key=lambda r: (r["orbit"], r["start"], r["pid"]))


def temporal_pairs(products, max_gap=600):
    observations = defaultdict(lambda: {"M": [], "C": []})
    for row in products:
        try:
            t = datetime.fromisoformat(row["start"].rstrip("Z")).replace(tzinfo=None)
        except ValueError:
            continue
        observations[row["orbit"]][row["role"]].append(((t-datetime(2000,1,1)).total_seconds(), row["pid"]))
    result = []
    for orbit, bands in sorted(observations.items()):
        rgbs = sorted(bands["C"])
        times = [r[0] for r in rgbs]
        for tm, methane in bands["M"]:
            subset = rgbs[bisect_left(times, tm-max_gap):bisect_right(times, tm+max_gap)]
            result.extend(dict(orbit=orbit, methane=methane, rgb=rgb, gap_seconds=round(abs(tc-tm),3))
                          for tc, rgb in subset)
    return result


def verified_get(url, target, expected=None, size=None):
    if target.is_file() and (size is None or target.stat().st_size == size):
        if (expected is None and target.stat().st_size > 64) or (expected and md5(target) == expected):
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".partial")
    error = None
    alternatives = [url]
    if url.startswith(PDS):
        alternatives.append(url.replace("planetarydata.jpl.nasa.gov/img", "pds-imaging.jpl.nasa.gov"))
    for link in alternatives * (8 if size else 2):
        try:
            offset = pending.stat().st_size if size and pending.exists() else 0
            if size and offset == size:
                if md5(pending) == expected:
                    pending.replace(target)
                    return target
                offset = 0
            headers = {"Range":f"bytes={offset}-"} if offset else {}
            with client().get(link, stream=True, timeout=(15,35), headers=headers) as result:
                result.raise_for_status()
                if result.status_code == 206:
                    actual = result.headers.get("Content-Range", "")
                    if not actual.startswith(f"bytes {offset}-") or (size and not actual.endswith(f"/{size}")):
                        raise ValueError(f"Incorrect image transfer range {actual}")
                append = offset > 0 and result.status_code == 206
                with pending.open("ab" if append else "wb") as stream:
                    for part in result.iter_content(2**16):
                        stream.write(part)
            if size is not None and pending.stat().st_size != size:
                raise ValueError(f"Incorrect size for {target.name}")
            if expected and md5(pending) != expected:
                raise ValueError(f"Checksum mismatch: {target.name}")
            pending.replace(target)
            return target
        except (OSError, ValueError, requests.RequestException) as exc:
            error = exc
    raise OSError(f"{target.name}: {error}")


def local_sources(suffix):
    folders = (ROOT / "data/phase3b/rdr", ROOT / "data/phase4/labels", ROOT / "data/phase3b_core/labels/rdr",
               ROOT / "data/phase4b/alternate_sources", ROOT / "data/phase5/annotation_first/native_collection",
               ROOT / "data/phase5/annotation_first/pds_maps/source_rdr", BASE)
    result = {}
    pattern = re.compile(r"JNCR_\d{7}_\d{2}[CM]\d{5}_V\d{2}")
    for directory in folders:
        for path in directory.rglob(f"*{suffix}"):
            match = pattern.search(path.stem)
            if match:
                result.setdefault(match[0], []).append(path)
    return result


def label(row, local, offline=False):
    pid = row["pid"]
    result = dict(row, label="", expected_bytes="", image_md5="", status="", error="")
    try:
        expected = row["label_md5"]
        path = next((p for p in local.get(pid, ()) if md5(p) == expected), None)
        if path is None:
            if offline:
                raise OSError("No indexed checksum match in the local label cache")
            url = row["label_url"]
            try:
                path = verified_get(url, BASE / "labels" / f"{pid}.LBL", expected)
            except OSError:
                if int(row["orbit"]) != 0:
                    raise
                url = url.split("/DATA/",1)[0] + f"/DATA/RDR/CRUISE/{pid}.LBL"
                path = verified_get(url,BASE/"labels"/f"{pid}.LBL",expected)
            result["label_url"] = url
        h = parse_label(path.read_text(encoding="ascii", errors="replace"))
        if scalar(h.get("PRODUCT_ID")) != pid or scalar(h.get("TARGET_NAME")) != "JUPITER":
            raise ValueError("Unexpected product or target")
        bits = integer(h.get("SAMPLE_BITS"))
        bands = re.findall(r"RED|GREEN|BLUE|METHANE", h.get("FILTER_NAME", ""))
        if bits != 16 or set(bands) != ({"METHANE"} if row["role"] == "M" else {"RED","GREEN","BLUE"}):
            raise ValueError("Unsupported filter or RDR format")
        size = integer(h.get("RECORD_BYTES")) * integer(h.get("FILE_RECORDS"))
        image_md5 = scalar(h.get("MD5_CHECKSUM")).lower()
        if not re.fullmatch(r"[a-f0-9]{32}", image_md5):
            raise ValueError("Missing archival image checksum")
        result.update(label=path.relative_to(ROOT).as_posix(), expected_bytes=size, image_md5=image_md5, status="verified")
    except (OSError, ValueError, TypeError) as error:
        result.update(status="unverified", error=str(error))
    return result


def kernel_get(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    magic = b"DAF/CK" if target.suffix == ".bc" else b"DAF/SPK"
    if target.is_file() and target.stat().st_size >= 1024:
        with target.open("rb") as stream:
            if stream.read(len(magic)) == magic:
                return target
    with client().get(url, params={"range_probe":"header"}, headers={"Range":"bytes=0-31"},
                      timeout=(15,35), stream=True) as response:
        response.raise_for_status()
        match = re.fullmatch(r"bytes 0-31/(\d+)", response.headers.get("Content-Range",""))
        if match is None or response.status_code != 206:
            raise OSError("NAIF transfer did not supply an exact content range")
        header = response.content
    if not header.startswith(magic):
        raise OSError("NAIF binary header did not match the requested kernel class")
    length = int(match[1])
    pending = target.with_suffix(target.suffix+".range_partial")
    previous = target.with_suffix(target.suffix+".partial")
    if not pending.exists() and previous.is_file() and previous.stat().st_size < length:
        with previous.open("rb") as stream:
            has_header = stream.read(len(magic)) == magic
        if has_header:
            previous.replace(pending)
    offset = pending.stat().st_size if pending.exists() else 0
    if offset > length:
        offset = 0
    with pending.open("ab" if offset else "wb") as stream:
        while offset < length:
            end = min(offset+2**18,length)-1
            byte_range = f"{offset}-{end}"
            data = None
            for _ in range(3):
                try:
                    with client().get(url, params={"range_chunk":byte_range},
                                      headers={"Range":"bytes="+byte_range},timeout=(12,35)) as part:
                        part.raise_for_status()
                        if part.headers.get("Content-Range") != f"bytes {byte_range}/{length}":
                            raise ValueError(f"Incorrect content range for {target.name}")
                        candidate = part.content
                        if len(candidate) == end-offset+1:
                            data = candidate
                            break
                except (OSError,ValueError,requests.RequestException):
                    continue
            if data is None:
                raise OSError(f"Could not verify kernel bytes {byte_range}")
            stream.write(data)
            offset = end+1
    pending.replace(target)
    return target


def kernels(products, workers, priority=False):
    destination = BASE / ("priority_kernels" if priority else "kernels")
    date_set = {datetime.strptime(p["date"], "%Y%j").strftime("%y%m%d") for p in products}
    sources = []
    previously = ROOT / "data/phase5/annotation_first/camera_kernels"
    for folder, pattern in (("ck", r"juno_sc_rec_(\d{6})_(\d{6})_v\d+\.bc"),
                            ("spk", r"spk_rec_(\d{6})_(\d{6})_\d{6}\.bsp")):
        url = urljoin(NAIF, folder + "/")
        index = requests.get(url, timeout=60)
        index.raise_for_status()
        versions = {}
        for name in sorted(set(re.findall(r'href="([^"]+)"', index.text))):
            found = re.fullmatch(pattern, name)
            if found:
                versions[found.group(1,2)] = name
        candidates = [(bounds, name) for bounds, name in versions.items()]
        selected = set()
        for date in date_set:
            active = [(bounds, name) for bounds, name in candidates if bounds[0] <= date <= bounds[1]]
            if not active:
                print(folder, "no reconstructed kernels for", date, flush=True)
                continue
            def span(option):
                (first,last),_ = option
                return (datetime.strptime(last, "%y%m%d")-datetime.strptime(first, "%y%m%d")).days
            active.sort(key=lambda r: (r[0][0] == date or r[0][1] == date, span(r)))
            # The shortest reconstructed segment normally gives the most specific pointing.
            # Keep a boundary-spanning complement when this segment ends on the day in question.
            selected.add(active[0][1])
            if len(active)>1 and (date in active[0][0] or folder=="ck"):
                selected.add(active[1][1])
        for name in sorted(selected, reverse=True):
            if not any((old/name).is_file() for old in (previously, BASE/"priority_kernels")):
                sources.append((urljoin(url, name), destination / name))
    def attempt(task):
        try:
            path = kernel_get(*task)
            return dict(name=path.name, bytes=path.stat().st_size, status="cached", error="")
        except OSError as error:
            return dict(name=task[1].name, bytes=0, status="unavailable", error=str(error))
    report = []
    with ThreadPoolExecutor(workers) as pool:
        for task in as_completed([pool.submit(attempt, source) for source in sources]):
            report.append(task.result())
            if len(report) % 10 == 0:
                print("Kernel progress",len(report),"of",len(sources),flush=True)
    if report:
        csv_write(BASE / ("kernel_receipts_priority.csv" if priority else "kernel_receipts.csv"), report)
    print("Geometry kernels", Counter(r["status"] for r in report), flush=True)


def images(wanted, workers, tag=""):
    catalogue = BASE / ("labels_local.csv" if tag == "_local" else "labels.csv")
    available = {r["pid"]: r for r in rows(catalogue) if r["status"] == "verified"}
    local = local_sources(".IMG")
    def fetch(pid):
        row = available[pid]
        out = dict(row, image="")
        try:
            size, expected = int(row["expected_bytes"]), row["image_md5"]
            image = next((p for p in local.get(pid, ()) if p.stat().st_size == size and md5(p) == expected), None)
            if image is None:
                if tag == "_local":
                    raise OSError("No checksum-verified local source image")
                image = verified_get(row["label_url"][:-3] + "IMG", BASE / "images" / f"{pid}.IMG", expected, size)
            out["image"] = image.relative_to(ROOT).as_posix()
        except OSError as error:
            out.update(status="unverified", error=str(error))
        return out
    report = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch, pid) for pid in wanted}
        for task in as_completed(futures):
            report.append(task.result())
            if len(report) % 25 == 0:
                print("Verified raw progress", len(report), "of", len(wanted), flush=True)
    if report:
        report.sort(key=lambda r:r["pid"])
        csv_write(BASE / f"images{tag}.csv", report)
    print("Raw RDRs", Counter(r["status"] for r in report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "labels", "kernels", "images"))
    parser.add_argument("--workers", type=int, default=10)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--priority", action="store_true")
    modes.add_argument("--local", action="store_true")
    parser.add_argument("--gap-seconds", type=float, default=600)
    args = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    if args.stage == "images":
        tag = "_priority" if args.priority else "_local" if args.local else ""
        footprints = BASE / f"footprint_pairs{tag}.csv"
        if args.priority and not footprints.is_file():
            geometry = rows(BASE / "time_candidates.csv")
        else:
            geometry = rows(footprints)
        known_labels = {r["pid"] for r in rows(BASE / ("labels_local.csv" if args.local else "labels.csv"))
                        if r["status"] == "verified"}
        wanted = sorted({r[key] for r in geometry for key in ("methane", "rgb")} & known_labels)
        if args.priority:
            close = {r[key] for r in rows(ROOT / "phase3b_mission_candidates.csv")
                     for key in ("methane_rdr_pid", "rgb_rdr_pid") if int(r["orbit"]) > 46}
            wanted = [pid for pid in wanted if pid in close]
        images(wanted, args.workers, tag)
        return
    products = read_products()
    if args.stage in ("inventory", "labels", "kernels"):
        candidates = temporal_pairs(products, args.gap_seconds)
        csv_write(BASE / "time_candidates.csv", candidates)
        print("Time candidate pairs", len(candidates), "within 180 seconds",
              sum(r["gap_seconds"] <= 180 for r in candidates), flush=True)
        if args.stage != "inventory":
            eligible = {r[k] for r in candidates for k in ("methane", "rgb")}
            products = [r for r in products if r["pid"] in eligible]
    if args.priority:
        priority = {r[key] for r in rows(ROOT / "phase3b_mission_candidates.csv")
                    for key in ("methane_rdr_pid", "rgb_rdr_pid") if int(r["orbit"]) > 46}
        products = [r for r in products if r["pid"] in priority]
    if args.stage == "inventory":
        csv_write(BASE / "inventory.csv", products)
        by_orbit = Counter((r["orbit"],r["role"]) for r in products)
        summary = dict(products=len(products), by_band=Counter(r["role"] for r in products),
                       perijoves=sorted({r["orbit"] for r in products}),
                       same_perijove_combinations=sum(by_orbit[o,"M"]*by_orbit[o,"C"] for o in {r["orbit"] for r in products}))
        json_write(BASE / "inventory_summary.json", summary)
        print(summary, flush=True)
    elif args.stage == "kernels":
        kernels(products, args.workers, args.priority)
    else:
        local = local_sources(".LBL")
        if args.local:
            local_images = local_sources(".IMG")
            available = [r for r in products if r["pid"] in local and r["pid"] in local_images]
            with ThreadPoolExecutor(args.workers) as pool:
                results = list(pool.map(lambda row: label(row, local, True), available))
            csv_write(BASE / "labels_local.csv", results)
            print("Local RDR pairs inventory",Counter(r["status"] for r in results),flush=True)
            return
        prior = {r["pid"]: r for p in (BASE / "labels.csv",BASE / "labels_checkpoint.csv")
                 if p.is_file() for r in rows(p) if r["status"] == "verified"}
        pending = sorted((row for row in products if row["pid"] not in prior),
                         key=lambda r:(not 13 <= r["orbit"] <= 36,r["orbit"]==0,r["orbit"],r["start"]))
        if not pending:
            print("Labels already complete", len(prior), flush=True)
            return
        complete = []
        print("Checking labels", len(pending), flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            iterator = as_completed([pool.submit(label, row, local) for row in pending])
            for task in iterator:
                complete.append(task.result())
                if len(complete) % 100 == 0:
                    print("Label progress", len(complete), "of", len(pending), flush=True)
                    csv_write(BASE / "labels_checkpoint.csv", sorted(list(prior.values()) + complete, key=lambda r:r["pid"]))
        result = sorted(list(prior.values()) + complete, key=lambda r:r["pid"])
        csv_write(BASE / "labels.csv", result)
        print(Counter(r["status"] for r in result), flush=True)


if __name__ == "__main__":
    main()
