from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from train_phase6_unet_baseline import PatchDataset, SmallUNet


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "phase5_dataset_manifest.csv"
CHECKPOINT = ROOT / "data" / "phase6" / "unet_baseline" / "full" / "best.pt"
OUTPUT = ROOT / "data" / "phase6" / "unet_baseline" / "full"
METRICS = ROOT / "phase6_unet_baseline_test_metrics.json"
PREDICTIONS = ROOT / "phase6_unet_baseline_test_predictions.csv"
REPORT = ROOT / "PHASE6_UNET_BASELINE_REPORT.md"


def accumulators() -> dict[str, float]:
    return {
        "absolute": 0.0,
        "square": 0.0,
        "baseline_absolute": 0.0,
        "pixels": 0.0,
        "roi_absolute": 0.0,
        "roi_square": 0.0,
        "roi_baseline_absolute": 0.0,
        "roi_pixels": 0.0,
    }


def finalize(values: dict[str, float]) -> dict[str, float]:
    return {
        "mae_rdr": values["absolute"] / values["pixels"],
        "rmse_rdr": np.sqrt(values["square"] / values["pixels"]),
        "constant_mean_mae_rdr": values["baseline_absolute"] / values["pixels"],
        "mae_improvement_fraction": 1.0
        - values["absolute"] / values["baseline_absolute"],
        "valid_pixels": values["pixels"],
        "vortex_roi_mae_rdr": values["roi_absolute"] / values["roi_pixels"],
        "vortex_roi_rmse_rdr": np.sqrt(
            values["roi_square"] / values["roi_pixels"]
        ),
        "vortex_roi_constant_mean_mae_rdr": values["roi_baseline_absolute"]
        / values["roi_pixels"],
        "vortex_roi_mae_improvement_fraction": 1.0
        - values["roi_absolute"] / values["roi_baseline_absolute"],
        "vortex_roi_pixels": values["roi_pixels"],
    }


def update(
    values: dict[str, float],
    difference: np.ndarray,
    target_raw: np.ndarray,
    valid: np.ndarray,
    roi: np.ndarray,
    methane_mean: float,
) -> None:
    values["absolute"] += float(np.abs(difference[valid]).sum())
    values["square"] += float(np.square(difference[valid]).sum())
    values["baseline_absolute"] += float(
        np.abs(target_raw[valid] - methane_mean).sum()
    )
    values["pixels"] += float(valid.sum())
    values["roi_absolute"] += float(np.abs(difference[roi]).sum())
    values["roi_square"] += float(np.square(difference[roi]).sum())
    values["roi_baseline_absolute"] += float(
        np.abs(target_raw[roi] - methane_mean).sum()
    )
    values["roi_pixels"] += float(roi.sum())


def scale(array: np.ndarray, valid: np.ndarray, low: float, high: float) -> np.ndarray:
    result = (255.0 * np.clip((array - low) / max(high - low, 1e-9), 0, 1)).astype(np.uint8)
    result[~valid] = 0
    return result


def render_prediction(
    row: dict[str, str],
    model: SmallUNet,
    mean: np.ndarray,
    std: np.ndarray,
    output: Path,
) -> None:
    with np.load(row["patch_path"]) as patch:
        observed = patch["observed"].astype(np.float32)
        valid = patch["valid_mask"].astype(bool)
        vortex = patch["vortex_mask"].astype(bool)
    normalized = (observed - mean[:, None, None]) / std[:, None, None]
    normalized[:, ~valid] = 0.0
    with torch.no_grad():
        prediction = model(torch.from_numpy(normalized[None, 1:4])).numpy()[0, 0]
    prediction_raw = prediction * std[0] + mean[0]
    target = observed[0]
    methane_values = np.concatenate([target[valid], prediction_raw[valid]])
    low, high = np.percentile(methane_values, [1.0, 99.5])
    target_view = scale(target, valid, low, high)
    prediction_view = scale(prediction_raw, valid, low, high)
    error = np.abs(prediction_raw - target)
    error_high = float(np.percentile(error[valid], 99.0))
    error_view = scale(error, valid, 0.0, error_high)
    rgb = np.stack(
        [
            scale(observed[index], valid, *np.percentile(observed[index][valid], [1, 99.5]))
            for index in (1, 2, 3)
        ],
        axis=-1,
    )
    boundary = vortex & ~(
        np.roll(vortex, 1, 0)
        & np.roll(vortex, -1, 0)
        & np.roll(vortex, 1, 1)
        & np.roll(vortex, -1, 1)
    )
    rgb[boundary] = (0, 255, 255)

    canvas = Image.new("RGB", (1080, 310), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 5),
        f"PJ{int(row['orbit']):02d} catalog={row['catalog_index']} color={row['color']}",
        fill="white",
    )
    arrays = (
        (rgb, "RGB + ROI"),
        (np.stack([target_view] * 3, -1), "observed methane"),
        (np.stack([prediction_view] * 3, -1), "predicted methane"),
        (np.stack([error_view, np.zeros_like(error_view), np.zeros_like(error_view)], -1), "absolute error"),
    )
    for index, (array, label) in enumerate(arrays):
        image = Image.fromarray(array).resize((250, 250), Image.Resampling.LANCZOS)
        x = 8 + index * 267
        canvas.paste(image, (x, 30))
        draw.text((x, 285), label, fill=(190, 190, 190))
    canvas.save(output)


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    rows.sort(key=lambda row: (int(row["orbit"]), int(row["catalog_index"])))
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    normalization = checkpoint["normalization"]
    mean = np.asarray(normalization["mean"], dtype=np.float32)
    std = np.asarray(normalization["std"], dtype=np.float32)
    model = SmallUNet(int(checkpoint["base_channels"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()

    loader = DataLoader(PatchDataset(rows, mean, std), batch_size=4, shuffle=False)
    overall = accumulators()
    by_orbit: dict[int, dict[str, float]] = defaultdict(accumulators)
    prediction_rows: list[dict[str, object]] = []
    row_offset = 0
    with torch.no_grad():
        for batch in loader:
            prediction = model(batch["rgb"]).numpy()[:, 0]
            target = batch["methane"].numpy()[:, 0]
            valid = batch["valid"].numpy()[:, 0].astype(bool)
            roi = batch["vortex"].numpy()[:, 0].astype(bool)
            difference = (prediction - target) * std[0]
            target_raw = target * std[0] + mean[0]
            for position in range(prediction.shape[0]):
                row = rows[row_offset + position]
                orbit = int(row["orbit"])
                update(overall, difference[position], target_raw[position], valid[position], roi[position], float(mean[0]))
                update(by_orbit[orbit], difference[position], target_raw[position], valid[position], roi[position], float(mean[0]))
                patch_values = accumulators()
                update(patch_values, difference[position], target_raw[position], valid[position], roi[position], float(mean[0]))
                metrics = finalize(patch_values)
                prediction_rows.append(
                    {
                        "catalog_index": row["catalog_index"],
                        "orbit": orbit,
                        "pair": row["pair"],
                        "color": row["color"],
                        **metrics,
                    }
                )
            row_offset += prediction.shape[0]

    final_metrics = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "test_examples": len(rows),
        "test_orbits": sorted(by_orbit),
        "overall": finalize(overall),
        "by_orbit": {str(orbit): finalize(values) for orbit, values in sorted(by_orbit.items())},
    }
    METRICS.write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    fields = list(prediction_rows[0])
    with PREDICTIONS.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)

    panels = OUTPUT / "test_panels"
    panels.mkdir(parents=True, exist_ok=True)
    positions = np.linspace(0, len(rows) - 1, 12).round().astype(int)
    panel_paths: list[Path] = []
    for index, position in enumerate(positions, 1):
        output = panels / f"test_prediction_{index:02d}.png"
        render_prediction(rows[position], model, mean, std, output)
        panel_paths.append(output)
    for start in range(0, len(panel_paths), 6):
        sheet = Image.new("RGB", (2160, 930), "black")
        for slot, path in enumerate(panel_paths[start : start + 6]):
            panel = Image.open(path)
            sheet.paste(panel, ((slot % 2) * 1080, (slot // 2) * 310))
        sheet.save(panels / f"test_prediction_sheet_{start // 6 + 1:02d}.png")

    metric = final_metrics["overall"]
    REPORT.write_text(
        f"""# Phase 6 RGB-to-Methane U-Net Baseline

## Frozen test result

The selected checkpoint is epoch {checkpoint['epoch']} from a 10-epoch CPU run. The test set contains {len(rows)} patches from the untouched perijoves {', '.join(map(str, sorted(by_orbit)))}.

| Metric | U-Net | Constant train-mean baseline |
|---|---:|---:|
| All-valid-pixel MAE (RDR units) | {metric['mae_rdr']:.3f} | {metric['constant_mean_mae_rdr']:.3f} |
| All-valid-pixel RMSE (RDR units) | {metric['rmse_rdr']:.3f} | — |
| Vortex-ROI MAE (RDR units) | {metric['vortex_roi_mae_rdr']:.3f} | {metric['vortex_roi_constant_mean_mae_rdr']:.3f} |
| Overall MAE improvement | {100 * metric['mae_improvement_fraction']:.2f}% | — |
| Vortex-ROI MAE improvement | {100 * metric['vortex_roi_mae_improvement_fraction']:.2f}% | — |

## Interpretation

This is the required simple baseline, not the proposed final architecture. It uses RGB only and predicts the observed 889-nm methane image. Evaluation is perijove-disjoint and performed once on the frozen test split. The comparison establishes whether image-aware learning improves over a non-spatial train-mean prediction; Phase 7 must compare the proposed model against this checkpoint under the identical split and masks.
""",
        encoding="utf-8",
    )
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
