"""Fetch and authenticate the mission's independent methane and colour global maps."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"data/qc_revision_1/reference_maps"
def fetch(orbit):
    with (ROOT/"phase3b_training_candidates.csv").open(encoding="utf-8-sig",newline="") as f:
        row=next(r for r in csv.DictReader(f) if int(r["orbit"])==orbit)
    url=row["methane_rdr_label_url"].split("/DATA/")[0]+"/DATA/GLOBAL_MAPS/"
    directory=urllib.request.urlopen(url,timeout=35).read().decode()
    names=sorted(set(re.findall(fr'href="(JNCR_\d+_{orbit:02d}[HP]00000_V\d+\.LBL)"',directory,re.I)))
    if len(names)!=2: raise RuntimeError(f"Expected 2 global maps for PJ{orbit}, found {names}")
    DEST.mkdir(parents=True,exist_ok=True)
    for name in names:
        label=urllib.request.urlopen(url+name,timeout=40).read()
        (DEST/name).write_bytes(label)
        expected=re.search(rb'MD5_CHECKSUM\s*=\s*"([a-fA-F0-9]+)"',label)[1].decode().lower()
        image=(DEST/name).with_suffix(".IMG")
        if image.exists() and hashlib.md5(image.read_bytes()).hexdigest()==expected: continue
        data=urllib.request.urlopen(url+image.name,timeout=90).read()
        if hashlib.md5(data).hexdigest()!=expected: raise IOError(f"Checksum mismatch for {image.name}")
        image.write_bytes(data)
        print(image.name,len(data),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("orbits",nargs="+",type=int)
    for orbit in p.parse_args().orbits: fetch(orbit)
