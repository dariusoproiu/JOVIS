"""Warm-start schedule and first-step methane-gradient diagnostic."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import run_experiment2_stage1 as previous


def warmup_cosine(optimizer, epochs):
    def multiplier(epoch):
        if epoch < 5:
            return (epoch + 1) / 5
        return 0.5 * (1 + math.cos(math.pi * (epoch - 5) / (epochs - 5)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


class ExpandedStem(nn.Conv2d):
    """Use the original RGB convolution shape to preserve exact CUDA results."""
    def __init__(self, stem, extra):
        super().__init__(3 + extra, stem.out_channels, stem.kernel_size, stem.stride,
                         stem.padding, stem.dilation, bias=stem.bias is not None)
        with torch.no_grad():
            self.weight.zero_()
            self.weight[:, :3].copy_(stem.weight)
            if stem.bias is not None:
                self.bias.copy_(stem.bias)

    def forward(self, bands):
        rgb = self._conv_forward(bands[:, :3].contiguous(), self.weight[:, :3].contiguous(), self.bias)
        methane = self._conv_forward(bands[:, 3:].contiguous(), self.weight[:, 3:].contiguous(), None)
        return rgb + methane


class StemDetector(previous.VortexDetector):
    def __init__(self, extra, warm=None):
        super().__init__()
        if warm is not None:
            self.load_state_dict(warm, strict=True)
        if extra:
            self.visible[0][0] = ExpandedStem(self.visible[0][0], extra)

    def features(self, bands):
        visible = self.visible(bands)
        coarse = F.interpolate(self.context(visible), size=visible.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat((visible, coarse), dim=1))


def configure():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def main():
    configure()
    from run_experiment2_stage1 import run_one
    out = Path("outputs/experiment_2_stage2/track1a")
    out.mkdir(parents=True, exist_ok=True)
    records = previous.scene_records(previous.FIXED)
    groups = {part: [r for r in records if r["split"] == part] for part in previous.PARTS}
    assert {r["orbit"] for r in groups["test"]} == {33, 34}
    assert not {r["orbit"] for r in groups["test"]} & previous.EXPERIMENT_1_TRAIN
    arrays = previous.read_arrays(records)
    angle = json.loads((previous.OUT/"angles.json").read_text())
    stats = previous.fit(groups["train"], arrays, angle)
    prepared = {r["id"]: previous.preprocess(r, arrays, angle, stats, 384) for r in records}
    warm = torch.load(previous.INPUT/"best.pt", weights_only=True, map_location="cpu")
    if not (out/"zero_shot.json").exists():
        model = StemDetector(0, warm).cuda()
        val, test = [previous.dataset(groups[part], prepared, 384, "A", False)
                     for part in ("validation", "test")]
        vp = previous.predict(model, DataLoader(val, batch_size=8))
        cut = max(previous.CUTS, key=lambda x: (previous.detection_metrics(val.records, vp, x)["f1"], x))
        prediction = previous.predict(model, DataLoader(test, batch_size=8))
        result = previous.detection_metrics(test.records, prediction, cut)
        previous.write_json(out/"zero_shot.json", dict(threshold=cut, test=result,
            predictions=previous.serial(prediction, 3), test_ids=[r["id"] for r in groups["test"]]))
        print("Zero-shot",result,flush=True)
    for seed in range(3):
        for variant, extra in previous.VARIANTS.items():
            dest=out/"fixed"/variant/f"seed_{seed}"
            if extra and not (dest/"result.json").exists():
                ds = previous.dataset(groups["train"], prepared, 384, variant, True)
                torch.manual_seed(seed)
                loader=DataLoader(ds,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(seed))
                model=StemDetector(extra,warm).cuda()
                bands, heat, boxes, mask, _, _=next(iter(loader))
                logits,reg=model(bands.cuda())
                previous.criterion(logits,reg,heat.cuda(),boxes.cuda(),mask.cuda()).backward()
                gradient=model.visible[0][0].weight.grad[:,3:]
                norms=gradient.square().sum((0,2,3)).sqrt().tolist()
                assert min(norms)>0
                dest.mkdir(parents=True,exist_ok=True)
                previous.write_json(dest/"first_step_gradients.json",dict(extra_channel_l2=norms))
                print("First step",variant,seed,norms,flush=True)
                del model
            previous.MatchedDetector=StemDetector
            run_one("fixed",variant,seed,groups,prepared,384,warm,60,8,dest,scheduler_factory=warmup_cosine)


if __name__=="__main__":
    main()

