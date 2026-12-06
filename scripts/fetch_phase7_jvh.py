"""Fetch the original JVH image release pinned to the authors' dataset revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/phase7_sources/jvh"
REVISION = "1301325b18bc5bd77dc57c15ee0db60a2e5e668d"
REPO = "ramanakumars/JovianVortexHunter"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(entry):
    path = CACHE / Path(entry["path"]).name
    expected = entry["lfs"]["oid"]
    if path.exists() and path.stat().st_size == entry["size"] and digest(path) == expected:
        return path
    pending = path.with_suffix(".partial")
    for attempt in range(5):
        try:
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{entry['path']}"
            with requests.get(url, params={"download": "true", "attempt": time.time_ns()},
                              stream=True, timeout=(15, 75)) as response:
                response.raise_for_status()
                with pending.open("wb") as stream:
                    for part in response.iter_content(2**20):
                        stream.write(part)
            if pending.stat().st_size != entry["size"] or digest(pending) != expected:
                raise ValueError(f"Shard checksum failed for {path.name}")
            pending.replace(path)
            print(f"Verified {path.name}", flush=True)
            return path
        except (OSError, ValueError, requests.RequestException) as error:
            print(f"{path.name} attempt {attempt + 1}: {error}", flush=True)
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/data", timeout=45)
    response.raise_for_status()
    shards = sorted(response.json(), key=lambda entry: entry["path"])
    if len(shards) != 16:
        raise ValueError("The published revision must have 16 data shards")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, shards))


if __name__ == "__main__":
    main()
