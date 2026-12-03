"""Test independently measured detector corrections on copies of the PJ27 cubes."""
from pathlib import Path
import re,json,os,subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/qc_revision_1"
os.environ["ISISDATA"]=str(ROOT/"data/isisdata")
P=ROOT/"data/phase3b/pilot_pj27"
def replace(data,key,fn):
    end=data.index(b"\nEnd\n")
    k=re.search(key+rb"\s*=\s*([\d.]+)",data[:end])
    val=f"{fn(float(k[1])):.2f}".encode()
    if len(val)!=len(k[1]):raise ValueError(key)
    return data[:k.start(1)]+val+data[k.end(1):]
def one(item):
    source,directory,role,dy,dx=item
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/"success").is_file(): return True
    data=source.read_bytes()
    filt=b"61504" if role=="methane" else b"61502"
    data=replace(data,b"INS-"+filt+b"_FILTER_OFFSET",lambda v:v-dy)
    data=replace(data,b"INS-61500_BORESIGHT_SAMPLE",lambda v:v+dx)
    cube=directory/"source.cub";cube.write_bytes(data)
    with (directory/"log").open("w") as log:
        res=subprocess.run(["cam2map",f"from={cube}",f"to={directory/'map.cub'}",f"map={P/'shared.map'}","pixres=map","defaultrange=camera","interp=bilinear"],cwd=directory,stdout=log,stderr=subprocess.STDOUT)
    if res.returncode!=0:return False
    (directory/"success").touch()
    return True
if __name__=="__main__":
    items=[]
    radius="--radius" in sys.argv
    target="limb_radius_pj27" if radius else "limb_adjusted_pj27"
    for role in ("methane","green"):
        metadata=json.loads((OUT/"limbs_pj27"/(role+("_radius_validation.json" if radius else "_validation.json"))).read_text())
        dy,dx=metadata["correction_dy_dx"]
        sources=sorted((OUT/"geometry_pilot").glob("*/source.cub")) if role=="methane" else sorted(P.glob("rgb_GREEN_*.cub"))
        for source in sources:
            ident=source.parent.name if role=="methane" else source.stem
            items.append((source,OUT/target/role/ident,role,dy,dx))
    with ThreadPoolExecutor(max_workers=4) as pool:res=list(pool.map(one,items))
    print(sum(res),len(res))
