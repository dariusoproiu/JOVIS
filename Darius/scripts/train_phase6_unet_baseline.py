from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "phase5_dataset_manifest.csv"
NORMALIZATION = ROOT / "phase5_train_normalization.json"
DEFAULT_OUTPUT = ROOT / "data" / "phase6" / "unet_baseline"
SEED = 20261125


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PatchDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.rows = rows
        self.mean = mean[:, None, None].astype(np.float32)
        self.std = std[:, None, None].astype(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        with np.load(row["patch_path"]) as patch:
            observed = patch["observed"].astype(np.float32)
            valid = patch["valid_mask"].astype(np.float32)[None]
            vortex = patch["vortex_mask"].astype(np.float32)[None]
        normalized = (observed - self.mean) / self.std
        normalized[:, valid[0] == 0] = 0.0
        return {
            "rgb": torch.from_numpy(normalized[1:4]),
            "methane": torch.from_numpy(normalized[0:1]),
            "valid": torch.from_numpy(valid),
            "vortex": torch.from_numpy(vortex),
        }


class Block(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.GroupNorm(min(8, output_channels), output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(min(8, output_channels), output_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class SmallUNet(nn.Module):
    def __init__(self, base: int = 16) -> None:
        super().__init__()
        self.encoder1 = Block(3, base)
        self.encoder2 = Block(base, base * 2)
        self.encoder3 = Block(base * 2, base * 4)
        self.bottleneck = Block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.decoder3 = Block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.decoder2 = Block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.decoder1 = Block(base * 2, base)
        self.output = nn.Conv2d(base, 1, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        enc1 = self.encoder1(value)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        center = self.bottleneck(self.pool(enc3))
        dec3 = self.decoder3(torch.cat([self.up3(center), enc3], dim=1))
        dec2 = self.decoder2(torch.cat([self.up2(dec3), enc2], dim=1))
        dec1 = self.decoder1(torch.cat([self.up1(dec2), enc1], dim=1))
        return self.output(dec1)


def masked_huber(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    loss = nn.functional.smooth_l1_loss(prediction, target, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    methane_mean: float,
    methane_std: float,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    absolute_sum = 0.0
    square_sum = 0.0
    baseline_absolute_sum = 0.0
    pixel_count = 0.0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        target = batch["methane"].to(device)
        valid = batch["valid"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = model(rgb)
            loss = masked_huber(prediction, target, valid)
            if training:
                loss.backward()
                optimizer.step()
        difference_raw = (prediction.detach() - target) * methane_std
        target_raw = target * methane_std + methane_mean
        count = float(valid.sum().item())
        loss_sum += float(loss.item()) * count
        absolute_sum += float((difference_raw.abs() * valid).sum().item())
        square_sum += float((difference_raw.square() * valid).sum().item())
        baseline_absolute_sum += float(
            ((target_raw - methane_mean).abs() * valid).sum().item()
        )
        pixel_count += count
    return {
        "huber_normalized": loss_sum / pixel_count,
        "mae_rdr": absolute_sum / pixel_count,
        "rmse_rdr": math.sqrt(square_sum / pixel_count),
        "constant_mean_mae_rdr": baseline_absolute_sum / pixel_count,
        "valid_pixels": pixel_count,
    }


def load_rows(split: str, limit: int | None) -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    rows.sort(key=lambda row: (int(row["orbit"]), int(row["catalog_index"])))
    if limit is not None:
        generator = random.Random(SEED + {"train": 1, "validation": 2, "test": 3}[split])
        generator.shuffle(rows)
        rows = rows[:limit]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-validation", type=int)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.benchmark:
        args.epochs = 1
        args.max_train = args.max_train or 128
        args.max_validation = args.max_validation or 32
        args.output_dir = DEFAULT_OUTPUT / "benchmark"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    normalization = json.loads(NORMALIZATION.read_text(encoding="utf-8"))
    mean = np.asarray(normalization["mean"], dtype=np.float32)
    std = np.asarray(normalization["std"], dtype=np.float32)
    train_rows = load_rows("train", args.max_train)
    validation_rows = load_rows("validation", args.max_validation)
    train_loader = DataLoader(
        PatchDataset(train_rows, mean, std),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    validation_loader = DataLoader(
        PatchDataset(validation_rows, mean, std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    model = SmallUNet(args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    history: list[dict[str, object]] = []
    best_mae = math.inf
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = run_epoch(
            model, train_loader, device, float(mean[0]), float(std[0]), optimizer
        )
        validation_metrics = run_epoch(
            model,
            validation_loader,
            device,
            float(mean[0]),
            float(std[0]),
            None,
        )
        duration = time.perf_counter() - epoch_start
        record = {
            "epoch": epoch,
            "duration_seconds": duration,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation_metrics["mae_rdr"] < best_mae:
            best_mae = validation_metrics["mae_rdr"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "base_channels": args.base_channels,
                    "normalization": normalization,
                    "epoch": epoch,
                    "validation": validation_metrics,
                },
                args.output_dir / "best.pt",
            )

    result = {
        "device": str(device),
        "torch_version": torch.__version__,
        "parameter_count": parameter_count,
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "base_channels": args.base_channels,
        "elapsed_seconds": time.perf_counter() - start,
        "history": history,
    }
    (args.output_dir / "training_history.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
