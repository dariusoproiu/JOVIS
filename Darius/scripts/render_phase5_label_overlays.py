from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
MATCHES = ROOT / "phase5_vortex_product_matches.csv"
OUTPUT = ROOT / "data" / "phase5" / "overlays"
PANEL_SIZE = (1200, 800)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def robust_rgb(bands: np.ndarray, valid: np.ndarray) -> np.ndarray:
    channels = []
    for band in bands:
        values = band[valid]
        low, high = np.percentile(values, [1.0, 99.5])
        scaled = np.clip((band - low) / max(high - low, 1e-9), 0.0, 1.0)
        channels.append((255.0 * scaled).astype(np.uint8))
    return np.stack(channels, axis=-1)


def render_panel(pair: str, rows: list[dict[str, str]], output: Path) -> None:
    product = Path(rows[0]["product"])
    with rasterio.open(product) as dataset:
        bands = dataset.read([2, 3, 4]).astype(np.float32)
        masks = dataset.read_masks() > 0
    valid = np.all(masks, axis=0)
    valid_rows, valid_columns = np.nonzero(valid)
    top, bottom = int(valid_rows.min()), int(valid_rows.max()) + 1
    left, right = int(valid_columns.min()), int(valid_columns.max()) + 1
    rgb = robust_rgb(bands, valid)[top:bottom, left:right]

    canvas = Image.new("RGB", PANEL_SIZE, "black")
    title_height = 42
    available = (PANEL_SIZE[0], PANEL_SIZE[1] - title_height)
    scale = min(available[0] / rgb.shape[1], available[1] / rgb.shape[0])
    resized_size = (
        max(1, int(round(rgb.shape[1] * scale))),
        max(1, int(round(rgb.shape[0] * scale))),
    )
    image = Image.fromarray(rgb).resize(resized_size, Image.Resampling.LANCZOS)
    offset_x = (PANEL_SIZE[0] - resized_size[0]) // 2
    offset_y = title_height + (available[1] - resized_size[1]) // 2
    canvas.paste(image, (offset_x, offset_y))
    draw = ImageDraw.Draw(canvas)

    fully_contained = [row for row in rows if row["ellipse_fully_valid"] == "true"]
    shown = fully_contained[:200]
    color_counts = Counter(row["color"] for row in fully_contained)
    for row in shown:
        center_x = offset_x + (float(row["column"]) - left) * scale
        center_y = offset_y + (float(row["row"]) - top) * scale
        radius_x = max(2.0, float(row["ellipse_radius_columns"]) * scale)
        radius_y = max(2.0, float(row["ellipse_radius_rows"]) * scale)
        draw.ellipse(
            (
                center_x - radius_x,
                center_y - radius_y,
                center_x + radius_x,
                center_y + radius_y,
            ),
            outline=(0, 255, 255),
            width=2,
        )
        draw.ellipse(
            (center_x - 2, center_y - 2, center_x + 2, center_y + 2),
            fill=(255, 0, 255),
        )

    orbit = int(rows[0]["orbit"])
    title = (
        f"PJ{orbit:02d} | fully contained labels={len(fully_contained)} | "
        f"shown={len(shown)} | colors={dict(color_counts)}"
    )
    draw.text((12, 10), title, fill="white")
    draw.text((12, 26), pair, fill=(190, 190, 190))
    canvas.save(output)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = read_csv(MATCHES)
    by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_pair[row["pair"]].append(row)

    # One product per perijove, choosing the product with the most strictly
    # contained catalogue ellipses.
    best_by_orbit: dict[int, tuple[str, list[dict[str, str]]]] = {}
    for pair, pair_rows in by_pair.items():
        orbit = int(pair_rows[0]["orbit"])
        score = sum(row["ellipse_fully_valid"] == "true" for row in pair_rows)
        current = best_by_orbit.get(orbit)
        if current is None:
            best_by_orbit[orbit] = (pair, pair_rows)
        else:
            current_score = sum(
                row["ellipse_fully_valid"] == "true" for row in current[1]
            )
            if score > current_score:
                best_by_orbit[orbit] = (pair, pair_rows)

    panel_paths: list[Path] = []
    for orbit, (pair, pair_rows) in sorted(best_by_orbit.items()):
        output = OUTPUT / f"pj{orbit:02d}_label_overlay.png"
        render_panel(pair, pair_rows, output)
        panel_paths.append(output)

    sheet_size = (PANEL_SIZE[0] * 2, PANEL_SIZE[1] * 3)
    for sheet_index in range(0, len(panel_paths), 6):
        sheet = Image.new("RGB", sheet_size, "black")
        for slot, panel_path in enumerate(panel_paths[sheet_index : sheet_index + 6]):
            panel = Image.open(panel_path)
            x = (slot % 2) * PANEL_SIZE[0]
            y = (slot // 2) * PANEL_SIZE[1]
            sheet.paste(panel, (x, y))
        sheet.save(OUTPUT / f"phase5_overlay_sheet_{sheet_index // 6 + 1:02d}.png")

    print(f"rendered {len(panel_paths)} orbit panels and {(len(panel_paths) + 5) // 6} sheets")


if __name__ == "__main__":
    main()
