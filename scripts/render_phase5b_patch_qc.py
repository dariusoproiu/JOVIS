from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "phase5_dataset_manifest.csv"
OUTPUT = ROOT / "data" / "phase5" / "patch_qc"
PANEL_SIZE = (900, 330)
VIEW_SIZE = 280


def scale_channel(channel: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = channel[valid]
    low, high = np.percentile(values, [1.0, 99.5])
    return (255.0 * np.clip((channel - low) / max(high - low, 1e-9), 0, 1)).astype(np.uint8)


def render(row: dict[str, str], output: Path) -> None:
    with np.load(row["patch_path"]) as patch:
        observed = patch["observed"]
        valid = patch["valid_mask"].astype(bool)
        vortex = patch["vortex_mask"].astype(bool)
    rgb = np.stack([scale_channel(observed[i], valid) for i in (1, 2, 3)], axis=-1)
    methane = scale_channel(observed[0], valid)
    rgb[~valid] = 0
    methane[~valid] = 0
    methane_rgb = np.stack([methane, methane, methane], axis=-1)
    overlay = rgb.copy()
    boundary = vortex & ~(
        np.roll(vortex, 1, axis=0)
        & np.roll(vortex, -1, axis=0)
        & np.roll(vortex, 1, axis=1)
        & np.roll(vortex, -1, axis=1)
    )
    overlay[boundary] = (0, 255, 255)

    canvas = Image.new("RGB", PANEL_SIZE, "black")
    draw = ImageDraw.Draw(canvas)
    title = (
        f"{row['split']} | PJ{int(row['orbit']):02d} | catalog {row['catalog_index']} | "
        f"{row['color']} | valid={100*float(row['valid_fraction']):.1f}%"
    )
    draw.text((10, 8), title, fill="white")
    for index, (array, label) in enumerate(
        ((rgb, "RGB"), (methane_rgb, "methane"), (overlay, "vortex ROI"))
    ):
        image = Image.fromarray(array).resize((VIEW_SIZE, VIEW_SIZE), Image.Resampling.LANCZOS)
        x = 10 + index * (VIEW_SIZE + 15)
        canvas.paste(image, (x, 38))
        draw.text((x, 316), label, fill=(190, 190, 190))
    canvas.save(output)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)

    selected: list[dict[str, str]] = []
    for split in ("train", "validation", "test"):
        options = sorted(by_split[split], key=lambda row: (int(row["orbit"]), int(row["catalog_index"])))
        positions = np.linspace(0, len(options) - 1, 4).round().astype(int)
        selected.extend(options[position] for position in positions)

    panels: list[Path] = []
    for index, row in enumerate(selected, 1):
        output = OUTPUT / f"patch_qc_{index:02d}.png"
        render(row, output)
        panels.append(output)

    for start in range(0, len(panels), 6):
        sheet = Image.new("RGB", (PANEL_SIZE[0] * 2, PANEL_SIZE[1] * 3), "black")
        for slot, panel_path in enumerate(panels[start : start + 6]):
            panel = Image.open(panel_path)
            sheet.paste(panel, ((slot % 2) * PANEL_SIZE[0], (slot // 2) * PANEL_SIZE[1]))
        sheet.save(OUTPUT / f"phase5b_patch_qc_sheet_{start // 6 + 1:02d}.png")
    print(f"rendered {len(panels)} panels and {(len(panels) + 5) // 6} sheets")


if __name__ == "__main__":
    main()
