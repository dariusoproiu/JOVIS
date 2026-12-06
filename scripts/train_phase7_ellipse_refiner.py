"""Train a native-resolution cropped refiner with direct and raster ellipse heads."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build_phase7_ellipse_patches import PATCH_SIZE
from train_phase7_detector import block

MASK_SIZE = PATCH_SIZE // 2


def normalize_crops(crops):
    data = crops.permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.
    pixels, valid = data[:, :3], data[:, 3:4]
    samples = valid.sum(dim=(-2, -1), keepdim=True).clamp_min(1.)
    mean = (pixels * valid).sum(dim=(-2, -1), keepdim=True) / samples
    centred = (pixels - mean) * valid
    spread = ((centred.square().sum(dim=(-2, -1), keepdim=True) / samples) + .0025).sqrt()
    return torch.cat(((centred / spread).clamp(-4, 4), valid), dim=1)


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = block(4, 20, 2)
        self.mid = nn.Sequential(block(20, 32, 2), block(32, 32))
        self.low = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.mid_mask = block(48 + 32, 24)
        self.high_mask = nn.Sequential(block(24 + 20, 16), nn.Conv2d(16, 1, 1))
        self.prediction = nn.Sequential(nn.Flatten(), nn.Linear(48 * 6 * 6, 112), nn.SiLU(),
                                        nn.Dropout(.10), nn.Linear(112, 7))
        nn.init.zeros_(self.prediction[-1].bias)
        with torch.no_grad():
            self.prediction[-1].bias[2:4] = torch.tensor([-.72, -.91])

    def forward(self, crops):
        high = self.stem(normalize_crops(crops))
        middle = self.mid(high)
        bottom = self.low(middle)
        prediction = self.prediction(F.adaptive_avg_pool2d(bottom, (6, 6)))
        centre = .72 * prediction[:, :2].tanh()
        major = prediction[:, 2].clamp(-3.1, .30).exp()
        minor = major * (.28 + .72 * prediction[:, 3].sigmoid())
        orientation = F.normalize(prediction[:, 4:6], dim=1, eps=1e-6)
        geometry = torch.cat((centre, major[:, None], minor[:, None], orientation), dim=1)
        coarse = F.interpolate(bottom, scale_factor=2, mode="bilinear", align_corners=False)
        middle_mask = self.mid_mask(torch.cat((middle, coarse), dim=1))
        fine = F.interpolate(middle_mask, scale_factor=2, mode="bilinear", align_corners=False)
        raster = self.high_mask(torch.cat((high, fine), dim=1))[:, 0]
        return geometry, raster, prediction[:, 6]


def grid(device, side=MASK_SIZE):
    points = 2 * (torch.arange(side, device=device) + .5) / side - 1
    return torch.meshgrid(points, points, indexing="ij")


def ellipse_mask(shape, yy, xx):
    cx, cy, a, b, sine, cosine = shape[:, :, None, None].unbind(dim=1)
    dx, dy = xx - cx, yy - cy
    a, b = a.clamp_min(.055), b.clamp_min(.035)
    inverse_a, inverse_b = a.reciprocal().square(), b.reciprocal().square()
    x_weight = (inverse_a + inverse_b + cosine * (inverse_a - inverse_b)) / 2
    y_weight = (inverse_a + inverse_b - cosine * (inverse_a - inverse_b)) / 2
    distance = (x_weight * dx.square() + y_weight * dy.square() +
                sine * (inverse_a - inverse_b) * dx * dy).clamp_min(1e-6).sqrt()
    return ((1 - distance) * 5).sigmoid()


def dice_error(predicted, target):
    overlap = (predicted * target).sum(dim=(-2, -1))
    union = predicted.square().sum(dim=(-2, -1)) + target.square().sum(dim=(-2, -1))
    return 1 - (2 * overlap + .01) / (union + .01)


def training_loss(model, crops, label, positive, yy, xx):
    shape, raster, presence = model(crops)
    cosine, sine = (2 * label[:, 4]).cos(), (2 * label[:, 4]).sin()
    reference = torch.cat((label[:, :4], sine[:, None], cosine[:, None]), dim=1)
    mask = ellipse_mask(reference, yy, xx) * positive[:, None, None]
    raster_loss = F.binary_cross_entropy_with_logits(raster, mask)
    presence_loss = F.binary_cross_entropy_with_logits(presence, positive.to(torch.float32))
    active = shape[positive]
    actual = reference[positive]
    cxcy = F.smooth_l1_loss(active[:, :2], actual[:, :2], beta=.08)
    axes = F.smooth_l1_loss(active[:, 2:4].log(), actual[:, 2:4].log(), beta=.20)
    eccentric = 1 - actual[:, 3] / actual[:, 2]
    angle = ((1 - (active[:, 4:6] * actual[:, 4:6]).sum(dim=1)) * eccentric).mean()
    reg_mask = ellipse_mask(active, yy, xx)
    raster_dice = dice_error(raster[positive].sigmoid(), mask[positive]).mean()
    ellipse_dice = dice_error(reg_mask, mask[positive]).mean()
    return (3.0 * cxcy + .8 * axes + .40 * angle + .65 * ellipse_dice +
            raster_loss + .65 * raster_dice + .18 * presence_loss)


def random_symmetry(crops, shape, random):
    if random.integers(2):
        crops = crops.flip((2,))
        shape[:, 0] *= -1
        shape[:, 4] *= -1
    if random.integers(2):
        crops = crops.flip((1,))
        shape[:, 1] *= -1
        shape[:, 4] *= -1
    if random.integers(2):
        crops = crops.transpose(1, 2).flip((1,))
        shape[:, [0, 1]] = shape[:, [1, 0]] * shape.new_tensor([1, -1])
        shape[:, 4] -= np.pi / 2
    return crops, shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--init-checkpoint", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    random = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = np.load(args.bank / "patches.npy", mmap_mode="r")
    with np.load(args.bank / "targets.npz") as targets:
        labels, positive = targets["geometry"], targets["present"]
    model = Refiner().to(device)
    if args.init_checkpoint:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.12 * args.learning_rate)
    yy, xx = grid(device, inputs.shape[1] // 2)
    train_summary = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        order = random.permutation(len(labels))
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            crops = torch.from_numpy(inputs[idx]).to(device)
            geometry = torch.from_numpy(labels[idx].copy()).to(device)
            positives = torch.from_numpy(positive[idx]).to(device)
            if not positives.any():
                continue
            crops, geometry = random_symmetry(crops, geometry, random)
            loss = training_loss(model, crops, geometry, positives, yy, xx)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite refinement loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        lr.step()
        train_summary.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "batches": len(losses)})
        checkpoint = args.output / f"epoch_{epoch:02d}.pt"
        torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        (args.output / "training.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
        print(train_summary[-1], flush=True)


if __name__ == "__main__":
    main()
