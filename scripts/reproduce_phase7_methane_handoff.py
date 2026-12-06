"""Reproduce the released gap estimator and detector baselines from extracted assets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from materialize_phase7_gap_inputs import Predictor
from phase7_geometry import rows, json_write
from train_phase6_unet_baseline import SmallUNet, run_epoch
from train_phase7_detector import (
    Scenes, VortexDetector, evaluate as boxes, metrics as box_metrics, scene_records,
)
from train_phase7_ellipse_detector import EllipseDetector, evaluate as ellipses, metrics as shape_metrics
from train_phase7_reconstruction import ReconstructionWindows
from verify_phase7_gap_release import verification_metrics

TRIALS=("rgb","natural_measured","natural_filled","stress_measured","stress_filled")


def verify_paired(path):
    results={}
    for name in TRIALS:
        folder="detector_hidden_strip" if name.startswith("stress") else "detector_natural"
        manifest=path/folder
        test=[r for r in scene_records(manifest) if r["split"]=="test"]
        for oriented in (False,True):
            prefix="ellipse" if oriented else "box"
            run=f"{prefix}_{name}"
            checkpoint=path/"paired_runs"/run
            model=EllipseDetector() if oriented else VortexDetector()
            model.load_state_dict(torch.load(checkpoint/"best.pt",map_location="cpu",weights_only=True))
            saved=json.loads((checkpoint/"metrics.json").read_bytes())
            images=Scenes(manifest,test,name!="rgb",geometry=oriented,paired_stretch=True,methane_fill=name.endswith("filled"))
            load=DataLoader(images,batch_size=8)
            predictions=(ellipses if oriented else boxes)(model,load,torch.device("cpu"))
            if oriented:
                measured=shape_metrics(test,predictions,None)
                strict=shape_metrics(test,predictions,None,min_iou=.75)
                np.testing.assert_allclose([measured["ellipse_ap"],strict["ellipse_ap"]],
                    [saved["test_ap50"]["ellipse_ap"],saved["test_ap75"]["ellipse_ap"]],atol=1e-8)
                results[run]=[measured["ellipse_ap"],strict["ellipse_ap"]]
            else:
                measured=box_metrics(test,predictions,saved["threshold"])
                np.testing.assert_allclose([measured["ap50"],measured["tp"],measured["fp"]],
                    [saved["test"]["ap50"],saved["test"]["tp"],saved["test"]["fp"]],atol=1e-8)
                results[run]=[measured["ap50"],measured["tp"],measured["fp"]]
    return results


def verify_rgb_to_methane(root):
    data=root/"rgb_to_methane"
    run=root/"rgb_to_methane_run"
    normal=json.loads((data/"normalization.json").read_bytes())
    mean,std=normal["mean"],normal["std"]
    test=[r for r in rows(data/"manifest.csv") if r["split"]=="test"]
    loaded=DataLoader(ReconstructionWindows(data,test,mean,std),batch_size=12)
    model=SmallUNet(16)
    model.load_state_dict(torch.load(run/"best.pt",map_location="cpu",weights_only=True))
    measured=run_epoch(model,loaded,torch.device("cpu"),mean[0],std[0],None)
    expected=json.loads((run/"metrics.json").read_bytes())["test"]["all_test"]
    np.testing.assert_allclose(measured["mae_rdr"],expected["mae_rdr"],rtol=1e-4)
    return measured


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--threads",type=int,default=5)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    data=args.archive_directory/"gap_data"
    model=Predictor(data)
    outcome=verification_metrics(data,scene_records(data),model,"test",args.output)
    expected=json.loads((data/"quality_verification.json").read_bytes())["test"]["metrics"]["all"]["mae"]
    np.testing.assert_allclose(outcome["metrics"]["all"]["mae"],expected,rtol=1e-4)
    paired=verify_paired(data)
    rgb=verify_rgb_to_methane(args.archive_directory)
    json_write(args.output/"portable_metrics.json",dict(gaps=outcome,paired=paired,rgb_to_methane=rgb))
    print("Gap test, 10 matched paired test results and RGB-only reconstruction reproduced.",flush=True)


if __name__=="__main__":
    main()
