"""Fixed-split comparison using the three documented Experiment 4 checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_experiment2_stage1 as s1
import run_experiment2_stage2 as s2
from build_phase7_gap_methane import split_masks
from train_phase7_methane_gap import normal_channel, inverse
from run_experiment2_warmup import configure

GAP=s1.INPUT/"experiment_4"
OUTPUT=s2.OUT/"fixed_gap"
GAP_DATA=s1.DATA/"methane_candidate_v6/gap_data"
EXPECTED={"train":{22,27,28,29,30,32,35,36},"validation":{25,31},"test":{33,34}}


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GroupNorm(8,cout),nn.SiLU(),
                                  nn.Conv2d(cout,cout,3,padding=1),nn.GroupNorm(8,cout),nn.SiLU())

    def forward(self, bands):
        return self.layers(bands)


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1,self.enc2,self.enc3=Block(8,16),Block(16,32),Block(32,64)
        self.bottom=Block(64,128)
        self.up3,self.dec3=nn.ConvTranspose2d(128,64,2,stride=2),Block(128,64)
        self.up2,self.dec2=nn.ConvTranspose2d(64,32,2,stride=2),Block(64,32)
        self.up1,self.dec1=nn.ConvTranspose2d(32,16,2,stride=2),Block(32,16)
        self.out=nn.Conv2d(16,1,1)

    def forward(self,bands):
        e1=self.enc1(bands)
        e2=self.enc2(F.max_pool2d(e1,2))
        e3=self.enc3(F.max_pool2d(e2,2))
        bottom=self.bottom(F.max_pool2d(e3,2))
        d3=self.dec3(torch.cat((self.up3(bottom),e3),1))
        d2=self.dec2(torch.cat((self.up2(d3),e2),1))
        d1=self.dec1(torch.cat((self.up1(d2),e1),1))
        return self.out(d1)


def audit_provenance(test_flybys):
    notebook=json.loads((GAP/"experiment4.ipynb").read_text(encoding="utf-8-sig"))
    recorded={}
    for entry in notebook["cells"][1]["outputs"]:
        for line in "".join(entry.get("text",[])).splitlines():
            match=re.search(r"(train|validation|test) orbits:\s*\[([0-9, ]+)\]",line)
            if match:
                recorded[match[1]]={int(n) for n in match[2].split(",")}
    manifest=s1.scene_records(GAP_DATA)
    actual={p:{r["orbit"] for r in manifest if r["split"]==p} for p in s1.PARTS}
    assert recorded==actual==EXPECTED and len(manifest)==565
    assert not test_flybys & (actual["train"] | actual["validation"])
    paths=sorted(GAP.glob("exp4_plain_unet_seed*.pt"))
    assert [p.name for p in paths]==[f"exp4_plain_unet_seed{s}.pt" for s in range(3)]
    report=dict(exp4_flybys={k:sorted(v) for k,v in actual.items()},fixed_test_flybys=sorted(test_flybys),
                checkpoints=[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
    fold_overlaps={}
    for fold in sorted((s1.DATA/"paired_flyby_folds").glob("fold_*")):
        flybys={r["orbit"] for r in s1.scene_records(fold) if r["split"]=="test"}
        fold_overlaps[fold.name]=sorted(flybys&actual["train"])
        assert fold_overlaps[fold.name]
    report["exp4_training_overlap_with_cv_test"]=fold_overlaps
    s1.write_json(OUTPUT/"provenance.json",report)
    return paths


def independent_inputs(rows,arrays):
    natural=GAP/"detector_natural"
    linked={r["id"]:r for r in s1.scene_records(natural)}
    result={}
    audit=[]
    for row in rows:
        ident=row["id"]
        raw,real,score=arrays[ident]
        source=GAP/"source_crops"/f"{ident}.npz"
        if source.is_file():
            data,_=split_masks(source)
            full=data["raw_observed"].copy()
            mask=data["band_valid_mask"].copy()
            physical=data["source_valid_mask"][0]
            eligible=data["candidate_gap_mask"].copy()
            origin="source_crop"
        elif ident in linked:
            with np.load(natural/linked[ident]["tensor"]) as band:
                full=band["observed"].copy()
                mask=band["band_valid_mask"].copy()
                missing=band["source_missing_estimated_mask"]
                quality=band["quality_estimated_mask"]
                eligible=missing|quality
                physical=~missing
            origin="independent_handoff_masks"
        else:
            eligible=np.zeros(real.shape,bool)
            full=raw.copy()
            mask=np.broadcast_to(real,raw.shape).copy()
            physical=real
            origin="no_independent_gap_mask"
        if not np.array_equal(full[:,real],raw[:,real]) or not mask[:,real].all():
            raise ValueError(f"{ident} disagrees with paired measurements")
        eligible &= ~mask[0] & ~real & mask[1:].all(axis=0)
        # Match the real, unoccluded channel from the paired baseline. Separate
        # certified band measurements may supply context to the gap U-Net.
        methane,mean,spread=normal_channel(full[0],mask[0])
        rgb=[normal_channel(full[k],mask[k])[0] for k in (1,2,3)]
        inputs=np.stack([*rgb,*mask[1:],methane,mask[0]]).astype(np.float32)
        assert np.isfinite(inputs).all() and (inputs[6,~mask[0]]==0).all()
        result[ident]=inputs,mean,spread,eligible
        audit.append(dict(window=ident,split=row["split"],orbit=row["orbit"],source=origin,
                          native_gap_pixels=int((eligible&~physical).sum()),
                          quality_gap_pixels=int((eligible&physical).sum()),
                          estimate_pixels=int(eligible.sum()),eligible_inside_score=int((eligible&score).sum())))
    with (OUTPUT/"imputation_support.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    for split in s1.PARTS:
        subset=[r for r in audit if r["split"]==split]
        print(split,"imputation support",{k:sum(r[k] for r in subset) for k in
            ("native_gap_pixels","quality_gap_pixels","estimate_pixels","eligible_inside_score")},
            "windows",sum(r["estimate_pixels"]>0 for r in subset),flush=True)
    return result


@torch.inference_mode()
def prepare_gap(model,rows,arrays,prepared,inputs,stats):
    result={}
    for row in rows:
        ident=row["id"]
        packed,mean,spread,candidates=inputs[ident]
        raw,real,_=arrays[ident]
        completed=np.zeros_like(raw[0])
        completed[real]=raw[0,real]
        if candidates.any():
            estimate=model(torch.from_numpy(packed[None]).cuda())[0,0].cpu().numpy()
            completed[candidates]=inverse(estimate,mean,spread)[candidates]
        assert np.array_equal(completed[real],raw[0,real])
        scaled=np.zeros_like(completed)
        used=real|candidates
        scaled[used]=(completed[used]-stats["methane_mean"])/stats["methane_std"]
        bands,score,target=prepared[ident]
        aux=np.stack((scaled,real)).astype(np.float32)
        aux=F.interpolate(torch.from_numpy(aux)[None],(s2.SIZE,s2.SIZE),mode="nearest")[0].numpy()
        result[ident]=(np.concatenate((bands,aux)),score,target)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    fixed=s1.scene_records(s1.FIXED)
    groups={p:[r for r in fixed if r["split"]==p] for p in s1.PARTS}
    checkpoint_paths=audit_provenance({r["orbit"] for r in groups["test"]})
    arrays=s1.read_arrays(fixed)
    angles=json.loads((s1.OUT/"angles.json").read_text())
    stats=s1.fit(groups["train"],arrays,angles)
    paths=independent_inputs(fixed,arrays)
    if args.audit_only:
        for checkpoint in checkpoint_paths:
            SmallUNet().load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"),strict=True)
        return
    prepared={r["id"]:(*s1.preprocess(r,arrays,angles,stats,s2.SIZE),s2.targets(r)) for r in fixed}
    s2.CHANNELS["D"]=[0,1,2,7,8]
    for seed,checkpoint in enumerate(checkpoint_paths):
        model=SmallUNet().cuda().eval()
        model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"),strict=True)
        gap=prepare_gap(model,fixed,arrays,prepared,paths,stats)
        del model
        for arch in s2.ARCHITECTURES:
            for arm in s2.CHANNELS:
                s2.run(arch,"fixed",arm,seed,groups,gap if arm=="D" else prepared,80,
                       OUTPUT/arch/arm/f"seed_{seed}")


if __name__=="__main__":
    main()

