"""Compare the gap estimators on validation and score one frozen choice on test."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from phase7_geometry import json_write
from train_phase7_methane_gap import Bank, GapNet, evaluate


class MixedNetworks(nn.Module):
    def __init__(self, models, weights):
        super().__init__()
        self.models=nn.ModuleList(models)
        self.weights=tuple(weights)

    def forward(self, inputs):
        return sum(weight*model(inputs) for weight,model in zip(self.weights,self.models))


def load_network(path, model):
    if model in ("spatial","rgb_guided"):
        return None
    if model in ("unet","unet_normalized","unet_mixed"):
        data=path/("unet_mixed_best.pt" if model=="unet_mixed" else "unet_best.pt")
        module=GapNet()
        module.load_state_dict(torch.load(data,map_location="cpu",weights_only=True))
        return module.eval()
    if model.startswith("ensemble_"):
        ratio=int(model.rsplit("_",1)[1])/100
        return MixedNetworks([load_network(path,"unet_normalized"),load_network(path,"unet_mixed")],
                             [1-ratio,ratio]).eval()
    raise ValueError(f"Unknown gap model {model}")


def compare(data, bank):
    classical=evaluate(bank)
    for method in ("unet_normalized","unet_mixed","ensemble_35","ensemble_65"):
        classical[method]=evaluate(bank,load_network(data,method))["unet"]
    return classical


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    normalized=json.loads((args.data/"gap_selection.json").read_bytes())
    mixed=json.loads((args.data/"mixed_validation.json").read_bytes())
    validation=compare(args.data,Bank(args.data,"validation"))
    selected=min(validation,key=lambda name:validation[name]["all"]["mae"])
    history=normalized.get("epochs", normalized.get("histories",{}).get("normalized"))
    json_write(args.data/"gap_selection.json",dict(method=selected,validation=validation,
        criterion="lowest pooled held-out validation MAE in source image units",
        histories={"normalized":history,"mixed":mixed["epochs"]}))
    test=compare(args.data,Bank(args.data,"test"))
    json_write(args.data/"gap_test_metrics.json",dict(validation_selected_method=selected,test=test))
    print("Selected",selected)
    print("Validation MAE",{name: round(x["all"]["mae"],4) for name,x in validation.items()})
    print("Test MAE",{name: round(x["all"]["mae"],4) for name,x in test.items()},flush=True)


if __name__=="__main__":
    main()
