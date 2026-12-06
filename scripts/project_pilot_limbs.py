"""Project the SPICE ellipsoid limb into original detector framelets for independent pointing checks."""
from pathlib import Path
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/qc_revision_1"
os.environ["ISISDATA"]=str(ROOT/"data/isisdata")
def check(item):
    source,dest=item
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():return True
    with (dest.parent/(dest.stem+".log")).open("w") as log:
        p=subprocess.run(["phocube",f"from={source}",f"to={dest}","latitude=no","longitude=no","phase=no","incidence=no","emission=yes"],stdout=log,stderr=subprocess.STDOUT,cwd=dest.parent,timeout=90)
    return p.returncode==0
if __name__=="__main__":
    items=[]
    for path in sorted((OUT/"geometry_pilot").glob("*/source.cub")):
        items.append((path, OUT/"limbs_pj27"/"methane"/(path.parent.name+".cub")))
    for path in sorted((ROOT/"data/phase3b/pilot_pj27").glob("rgb_GREEN_*.cub")):
        items.append((path,OUT/"limbs_pj27"/"green"/path.name))
    with ThreadPoolExecutor(max_workers=4) as e: res=list(e.map(check,items))
    print(sum(res),len(items),flush=True)
