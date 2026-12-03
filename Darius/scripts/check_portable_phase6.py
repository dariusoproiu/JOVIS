"""Verify the transfer manifest and run one checkpoint inference using only the project environment."""
import argparse,csv,hashlib,json
from pathlib import Path
import torch
import numpy as np
from train_phase6_unet_baseline import SmallUNet
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    args=p.parse_args()
    work=ROOT/"data/phase6_checked_experiment"
    for r in csv.DictReader((work/"checksums.csv").open(encoding="utf-8")):
        with (ROOT/r["path"]).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=r["sha256"]:raise ValueError(r["path"])
    with (work/"manifest.csv").open(newline="") as f:rows=list(csv.DictReader(f))
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable in the selected environment")
    ck=torch.load(work/"cpu_run/best.pt",map_location="cpu",weights_only=True)
    model=SmallUNet(ck["base_channels"]).eval().to(device);model.load_state_dict(ck["model"])
    with np.load(work/rows[0]["patch_path"]) as z:
        a=z["observed"][1:];mask=z["valid_mask"]
    m=np.asarray(ck["normalization"]["mean"][1:],np.float32)[:,None,None];s=np.asarray(ck["normalization"]["std"][1:],np.float32)[:,None,None]
    with torch.inference_mode():v=model(torch.from_numpy((a-m)/s)[None].to(device))
    assert v.shape==(1,1,128,128) and torch.isfinite(v).all() and mask.any()
    print(f"{len(rows)} windows verified. Inference passed on {torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'}.")
if __name__=="__main__":main()
