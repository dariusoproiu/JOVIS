"""Render paired background candidates for explicit visual review before final release."""
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build_phase7_paired import audit_rows, coordinates
from phase7_geometry import (Catalogue, SOURCES, csv_write, longitude_delta, radiance_quality,
                             rgb_preview, scene_labels, stretch)

DEST = SOURCES / "background_review"


def main():
    DEST.mkdir(exist_ok=True)
    catalogue = Catalogue()
    candidate_lists = collections.defaultdict(list)
    for cohort, path, record in audit_rows():
        with np.load(path) as source:
            data, valid = source["observed"], source["valid_mask"].astype(bool)
        noise, support = radiance_quality(data[0], valid)
        if noise > .18 or support < .65 or valid.sum() < 5200:
            continue
        lon, lat, project = coordinates(record, cohort)
        x, y = lon[64, 64], lat[64, 64]
        orbit = int(record["orbit"])
        radius = float(np.hypot(longitude_delta(lon, x), lat - y).max())
        shapes = [(idx, confident, subjects, project(points))
                  for idx, confident, subjects, points in catalogue.near(orbit, x, y, radius)]
        objects, score, ignored = scene_labels(shapes, valid, 8)
        if objects or score.sum() < 5000 or score.sum() < .72 * valid.sum():
            continue
        ranking = (len(ignored), noise, -int(score.sum()))
        candidate_lists[record["split"]].append((ranking, cohort, path, record, score))
    ledger = []
    for split, batch in sorted(candidate_lists.items()):
        selected = []
        by_pair = collections.Counter()
        by_orbit = collections.Counter()
        for rank, cohort, path, record, score in sorted(batch, key=lambda group: group[0]):
            orbit = int(record["orbit"])
            if by_pair[record["pair"]] >= 2 or by_orbit[orbit] >= 7:
                continue
            by_pair[record["pair"]] += 1
            by_orbit[orbit] += 1
            selected.append((rank, cohort, path, record, score))
        for first in range(0, len(selected), 20):
            group = selected[first:first + 20]
            sheet = Image.new("RGB", (4 * 266, 151 * ((len(group) + 3) // 4)), "#faf9f5")
            draw = ImageDraw.Draw(sheet)
            for i, (rank, cohort, path, record, score) in enumerate(group):
                key = f"{split[:2].upper()}{first + i + 1:02d}"
                with np.load(path) as source:
                    observed = source["observed"]
                image = rgb_preview(observed[1:], score)
                ch = stretch(observed[0], score)
                ch = np.stack((ch, ch, ch), axis=-1)
                ch[~score] = (52, 59, 70)
                x, y = i % 4 * 266, i // 4 * 151
                sheet.paste(image, (x, y))
                sheet.paste(Image.fromarray(ch), (x + 130, y))
                draw.text((x + 2, y + 129), f"{key}  PJ{record['orbit']}  RGB | methane", fill="black")
                ledger.append(dict(id=key, split=split, orbit=record["orbit"], source=cohort, file=path.name,
                                   pair=record["pair"], score_pixels=int(score.sum()), noise=rank[1]))
            sheet.save(DEST / f"{split}_{first//20:03}.png")
    csv_write(DEST / "candidate_ledger.csv", ledger)
    print(collections.Counter(r["split"] for r in ledger), flush=True)


if __name__ == "__main__":
    main()
