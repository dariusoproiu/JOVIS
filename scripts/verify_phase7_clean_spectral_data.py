"""Independently verify replacement windows against original measurements and splits."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from clean_phase7_spectral_artifacts import read_npz, red_dropout
from phase7_geometry import rows, csv_write, json_write
from train_phase7_detector import scene_records


def validate_splits(records):
    groups=defaultdict(set)
    sources=defaultdict(set)
    for row in records:
        groups[row["split"]].add(row["orbit"])
        sources[row["split"]].update(row["pair"].split("__"))
    for source in (groups,sources):
        assert len(source)==3
        assert not any(source[a]&source[b] for a,b in (("train","validation"),("train","test"),("validation","test")))
    return {k:sorted(v) for k,v in groups.items()}


def recon(original,revised):
    before={r["patch_path"]:r for r in rows(original/"manifest.csv")}
    after=rows(revised/"manifest.csv")
    rejected={r["asset"] for r in rows(revised/"visual_quarantine.csv")}
    scopes=validate_splits(after)
    seen=set()
    residual=[]
    stats=Counter()
    for row in after:
        key=row["patch_path"]
        old,new=(read_npz(path/key) for path in (original,revised))
        x,y=old["observed"],new["observed"]
        valid=new["valid_mask"].astype(bool)
        roi=new["vortex_mask"].astype(bool)
        mask=new.get("rgb_artifact_mask",np.zeros_like(valid))
        expected=before[key]
        target_artifact=new.get("methane_target_artifact_mask",np.zeros_like(valid))
        assert key not in seen and {k:v for k,v in row.items() if k!="valid_pixels"}=={k:v for k,v in expected.items() if k!="valid_pixels"}
        seen.add(key)
        assert not (target_artifact & ~old["valid_mask"].astype(bool)).any()
        assert np.array_equal(old["valid_mask"].astype(bool)&~target_artifact,valid)
        assert np.array_equal(old["vortex_mask"].astype(bool)&~target_artifact,roi) and not (roi&~valid).any()
        assert int(row["valid_pixels"])==int(valid.sum())
        stats["masked_methane_target_pixels"]+=int(target_artifact.sum())
        assert valid.sum()>=4096 and not (mask&valid).any()
        assert np.array_equal(x[0],y[0]) and np.array_equal(x[1:,~mask],y[1:,~mask]) and not y[1:,mask].any()
        permitted=(y>0)&(y<np.array([4000,30000,30000,30000])[:,None,None])
        assert permitted[:,valid].all() and np.isfinite(y).all()
        found=red_dropout(y,permitted)
        if found.any():
            residual.append(dict(family="rgb_to_methane",id=key,pixels=int(found.sum()),
                                 scored_pixels=int((found&valid).sum())))
        stats.update(scored_pixels=int(valid.sum()),masked_rgb_pixels=int(mask.sum()),windows=1)
    assert seen.isdisjoint(rejected) and seen|rejected==set(before)
    return dict(stats=dict(stats),split_counts=dict(Counter(r["split"] for r in after)),scopes=scopes,
                quarantined_windows=len(rejected)),residual


def gap(original,revised):
    before={r["id"]:r for r in scene_records(original)}
    after=scene_records(revised)
    scopes=validate_splits(after)
    removed={r["id"] for r in rows(revised/"visual_quarantine.csv")} if (revised/"visual_quarantine.csv").exists() else set()
    retained={r["id"] for r in after}
    assert retained.isdisjoint(removed) and retained|removed==set(before)
    assert not any(before[ident].get("detector_id") for ident in removed)
    stats=Counter()
    residual=[]
    ref={}
    for row in after:
        assert row==before[row["id"]]
        old,new=(read_npz(path/row["tensor"]) for path in (original,revised))
        raw=new["raw_observed"]
        avail=new["band_valid_mask"]
        marked=new.get("rgb_artifact_mask",np.zeros(raw.shape[1:],bool))
        assert np.array_equal(old["raw_observed"],raw)
        assert np.array_equal(old["band_valid_mask"][0],avail[0])
        assert np.array_equal(old["band_valid_mask"][1:,~marked],avail[1:,~marked])
        assert not avail[1:,marked].any()
        assert np.array_equal(old["target_valid_mask"],new["target_valid_mask"])
        assert not (marked&new["target_valid_mask"]).any()
        estimates=read_npz(revised/"estimates"/f'{row["id"]}.npz')
        estimated=estimates["methane_estimated_mask"]
        measured=avail[0]
        assert not (measured&estimated).any()
        assert np.array_equal(estimates["methane_completed"][measured],raw[0,measured])
        assert not (estimated&~avail[1:].all(axis=0)).any()
        assert not (estimated&~new["candidate_gap_mask"]).any()
        assert (ndi.distance_transform_edt(~measured)[estimated]<=12).all()
        found=red_dropout(raw,avail)
        if found.any():
            residual.append(dict(family="gap_data",id=row["id"],pixels=int(found.sum()),
                                 scored_pixels=int((found&new["target_valid_mask"]).sum())))
        ref[row["id"]]=(measured,new["target_valid_mask"],row["split"])
        stats.update(windows=1,marked_rgb_pixels=int(marked.sum()),estimated_pixels=int(estimated.sum()))
    for split in ("train","validation","test"):
        path=f"holdout_{split}.npz"
        older,asset=(read_npz(root/path) for root in (original,revised))
        retained_entries=~np.isin(older["ids"],list(removed))
        assert all(np.array_equal(older[key][retained_entries],asset[key]) for key in older)
        for ident,hidden,target in zip(asset["ids"],asset["masks"],asset["targets"]):
            measured,scope,owner=ref[str(ident)]
            hidden=np.unpackbits(hidden).reshape(128,128).astype(bool)
            target=np.unpackbits(target).reshape(128,128).astype(bool)
            assert split==owner and not (target&(~scope|~hidden|~measured)).any()
            stats.update(holdout_cases=1,holdout_measured_pixels=int(target.sum()))
    for name in ("detector_natural","detector_hidden_strip"):
        compared=scene_records(original/name)
        assert len(compared)==37
        for row in compared:
            base=original/name/row["tensor"]
            copy=revised/name/row["tensor"]
            assert base.read_bytes()==copy.read_bytes()
    for row in rows(original/"genuine_gap_examples.csv"):
        before,after=(read_npz(root/row["tensor"]) for root in (original,revised))
        assert np.array_equal(before["source_missing_gap"],after["source_missing_gap"])
        assert not (after["source_missing_gap"]&(after["methane_framelet"]>0)).any()
    return dict(stats=dict(stats),scopes=scopes,preserved_paired_regions=37,genuine_gap_examples=6,
                quarantined_windows=len(removed)),residual


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("revised",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    results,findings={},[]
    for name,run in (("rgb_to_methane",recon),("gap_data",gap)):
        results[name],residual=run(args.original/name,args.revised/name)
        findings.extend(residual)
    csv_write(args.output/"residual_artifacts.csv",findings,fields=("family","id","pixels","scored_pixels"))
    results["residual_candidates"]=len(findings)
    json_write(args.output/"verification_summary.json",results)
    print(results,flush=True)


if __name__=="__main__":
    main()

