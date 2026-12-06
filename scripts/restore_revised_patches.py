"""After extracting the correction ZIP under JOVIS, restore the revised tensors locally."""
from pathlib import Path
import argparse
import csv
import hashlib
import os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/qc_revision_1"

def digest(a,v,r):
    return hashlib.sha256(a.tobytes()+v.astype(bool).tobytes()+r.astype(bool).tobytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    manifest=OUT/"phase5_dataset_manifest.csv"
    with manifest.open(newline="",encoding="utf-8") as f: records=list(csv.DictReader(f))
    for row in records:
        name=f"vortex_{int(row['catalog_index']):05d}.npz"
        dest=OUT/"records"/name
        if row["original_sha256"]=="new_source":
            with np.load(dest) as z:a,v,r=z["observed"],z["valid_mask"],z["vortex_mask"]
        else:
            base=ROOT/"data/phase5/patches/records"/name
            with base.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=row["original_sha256"]:raise ValueError(f"Original patch differs: {base}")
            with np.load(base) as z:a,old,r=z["observed"],z["valid_mask"].astype(bool),z["vortex_mask"].astype(bool)
            with np.load(OUT/"masks"/name) as z:v=np.unpackbits(z["valid"]).reshape(256,256).astype(bool)
            if (v&~old).any():raise ValueError(f"Mask adds invalid pixels: {name}")
            r=r&v;a[:,~v]=0
        if digest(a,v,r)!=row["tensor_sha256"]:raise ValueError(f"Reconstruction mismatch: {name}")
        if not args.verify_only and not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            tmp=dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,observed=a,valid_mask=v.astype("uint8"),vortex_mask=r.astype("uint8"));os.replace(tmp,dest)
        if dest.exists():
            with np.load(dest) as z:
                if digest(z["observed"],z["valid_mask"],z["vortex_mask"])!=row["tensor_sha256"]:raise ValueError(f"Existing file mismatch: {dest}")
        row["patch_path"]=str(dest)
        row["product"]=str(ROOT/"data/phase4/products"/row["pair"]/"observed_rgb_methane.tif")
    if not args.verify_only:
        # Preserve the frozen manifest fingerprint; write machine-local paths separately.
        with (OUT/"local_manifest.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print("Verified",len(records),"corrected tensors")
if __name__=="__main__":main()
