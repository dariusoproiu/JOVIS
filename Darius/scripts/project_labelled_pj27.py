"""Reproject retained PJ27 methane strips using the offset documented in their PDS label."""
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/phase3b/pilot_pj27"
OUT = ROOT / "data/qc_revision_1/geometry_pilot"
os.environ["ISISDATA"] = str(ROOT / "data/isisdata")

def project(source):
    dest = OUT / source.stem
    dest.mkdir(parents=True, exist_ok=True)
    cube = dest / "source.cub"
    output = dest / "map.cub"
    if output.exists() and (dest / "success").is_file():
        return output
    label = next(PILOT.glob("*M00022*.LBL")).read_text()
    requested = float(re.search(r"DISTORTION_Y\s*=\s*([\d.]+)", label)[1])
    data = source.read_bytes()
    end = data.index(b"\nEnd\n")
    key = rb"(INS-61504_FILTER_OFFSET\s*=\s*)([\d.]+)"
    original = re.search(key, data[:end])
    bore = float(re.search(rb"INS-61500_BORESIGHT_LINE\s*=\s*([\d.]+)", data[:end])[1])
    assert float(original[2]) == 284.52 and requested == 405.48 and bore == 600
    replacement = f"{bore-requested:.2f}".encode()
    assert len(replacement) == len(original[2])
    cube.write_bytes(data[:original.start(2)]+replacement+data[original.end(2):])
    with (dest/"projection.log").open("w") as log:
        result = subprocess.run(["cam2map",f"from={cube}",f"to={output}",f"map={PILOT/'shared.map'}","pixres=map","defaultrange=camera","interp=bilinear"],cwd=dest,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        return None
    (dest/"success").write_text("194.52 = 600 - 405.48\n")
    return output

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        projected = list(pool.map(project,sorted((PILOT/"masked").glob("*.cub"))))
    print(f"{sum(p is not None for p in projected)} / {len(projected)} methane strips projected",flush=True)
