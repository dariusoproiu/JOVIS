"""Summarize Stage 1 checkpoints and paired out-of-fold predictions."""
from collections import defaultdict
import csv
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from run_experiment2_stage1 import (
    FIXED, IOUS, OUT, VARIANTS, detection_metrics, iou, read_arrays, scene_records, write_json,
)

TRACKS = {"Fixed warm start": ["fixed"], "Grouped CV from scratch": [f"fold_{k}" for k in range(1, 5)]}
METRICS = ("ap50", "ap50_95", "f1", "precision", "recall", "fp_window")
LABELS = ("AP@50", "AP@50:95", "F1", "Precision", "Recall", "FP/window")


def truth_boxes(row):
    return np.asarray([o["box_xyxy"] for o in row["objects"]]).reshape(-1, 4)


def match(row, predictions, levels):
    truth = truth_boxes(row)
    used = np.zeros((len(levels), len(truth)), dtype=bool)
    ordered = sorted(predictions, reverse=False, key=lambda a: -a[0])
    hits = np.zeros((len(levels), len(ordered)), dtype=bool)
    for j, (_, box) in enumerate(ordered):
        if not len(truth):
            continue
        overlap = np.where(used, -1, iou(np.asarray(box), truth))
        best = overlap.argmax(axis=1)
        matched = overlap[np.arange(len(levels)), best] >= levels
        used[np.flatnonzero(matched), best[matched]] = True
        hits[:, j] = matched
    return ordered, hits, used


class RankedTrack:
    """Precompute per-window matching so flyby resampling preserves all detections."""
    def __init__(self, rows, predictions, cuts, flybys):
        index = {flyby: i for i, flyby in enumerate(flybys)}
        all_items = []
        self.truth = np.zeros(len(flybys), np.int64)
        self.windows = np.zeros(len(flybys), np.int64)
        for row, preds, cut in zip(rows, predictions, cuts):
            group = index[row["orbit"]]
            self.truth[group] += len(row["objects"])
            self.windows[group] += 1
            ordered, hits, _ = match(row, preds, IOUS)
            all_items.extend((score, group, score >= cut, h) for (score, _), h in zip(ordered, hits.T))
        all_items.sort(key=lambda item: -item[0])
        self.cluster = np.asarray([i[1] for i in all_items], dtype=np.int64)
        self.passes = np.asarray([i[2] for i in all_items], dtype=bool)
        self.hits = np.asarray([i[3] for i in all_items], dtype=bool).reshape(-1, len(IOUS))

    def calculate(self, counts):
        total = counts @ self.truth
        counts_per_detection = counts[self.cluster]
        positive = counts_per_detection > 0
        weights = counts_per_detection[positive]
        hits = self.hits[positive]
        cum = (hits * weights[:, None]).cumsum(axis=0)
        if len(weights) and total:
            precision = cum / weights.cumsum()[:, None]
            envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            ap = np.empty(len(IOUS))
            for col in range(len(IOUS)):
                positions = np.searchsorted(cum[:, col] / total, np.linspace(0, 1, 101))
                ap[col] = np.where(positions < len(precision), envelope[np.minimum(positions, len(precision)-1), col], 0).mean()
        else:
            ap = np.zeros(len(IOUS))
        passes = self.passes[positive]
        tp = weights[hits[:, 0] & passes].sum()
        fp = weights[passes].sum() - tp
        return np.asarray([ap[0], ap.mean(), 2*tp / max(total+tp+fp, 1), tp / max(tp+fp, 1),
                           tp / max(total, 1), fp / max(counts @ self.windows, 1)])


def prediction_data(results, folds, variant, seed, rows):
    predictions, cuts, samples = [], [], []
    for fold in folds:
        result = results[fold, variant, seed]
        for ident, pred in zip(result["test_ids"], result["predictions"], strict=True):
            predictions.append(pred)
            cuts.append(result["threshold"])
            samples.append(rows[ident])
    assert len({r["id"] for r in samples}) == len(samples)
    return samples, predictions, cuts


def write_csv(name, records):
    with (OUT/name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(results, rows):
    summary = []
    flyby_summary = []
    rng = np.random.default_rng(20261210)
    for track, folds in TRACKS.items():
        data = {(arm, seed): prediction_data(results, folds, arm, seed, rows)
                for arm in VARIANTS for seed in range(3)}
        flybys = sorted({r["orbit"] for r in data["A", 0][0]})
        nominal = np.ones(len(flybys), dtype=np.int64)
        ranked = {key: RankedTrack(*value, flybys) for key, value in data.items()}
        scores = {arm: np.stack([ranked[arm, seed].calculate(nominal) for seed in range(3)]) for arm in VARIANTS}
        for key, inputs in data.items():
            direct = detection_metrics(*inputs)
            assert np.allclose([direct[m] for m in METRICS], scores[key[0]][key[1]])
        # Resample paired flyby clusters and paired seed slots for each comparison.
        draws = rng.multinomial(len(flybys), np.full(len(flybys), 1/len(flybys)), size=2000)
        seed_draws = rng.multinomial(3, [1/3]*3, size=len(draws))
        deltas = {arm: [] for arm in ("B", "C")}
        cache = {}
        for draw, seeds in zip(draws, seed_draws):
            key = tuple(draw)
            if key not in cache:
                cache[key] = {arm: np.stack([ranked[arm, seed].calculate(draw) for seed in range(3)])
                              for arm in VARIANTS}
            for arm in deltas:
                deltas[arm].append(seeds @ (cache[key][arm] - cache[key]["A"]) / 3)
        for arm in VARIANTS:
            ci = np.quantile(deltas[arm], [.025, .975], axis=0) if arm != "A" else None
            for j, metric in enumerate(METRICS):
                values = scores[arm][:, j]
                summary.append(dict(track=track, variant=arm, metric=metric, mean=float(values.mean()),
                                    std=float(values.std(ddof=1)),
                                    paired_delta=float((values-scores["A"][:, j]).mean()) if ci is not None else None,
                                    ci_low=float(ci[0, j]) if ci is not None else None,
                                    ci_high=float(ci[1, j]) if ci is not None else None))
        for flyby_index, flyby in enumerate(flybys):
            counts = np.zeros_like(nominal)
            counts[flyby_index] = 1
            flyby_ap = {arm: np.asarray([ranked[arm, s].calculate(counts)[0] for s in range(3)]) for arm in VARIANTS}
            for arm in VARIANTS:
                vals = flyby_ap[arm]
                delta = vals - flyby_ap["A"]
                # A single flyby has no between-flyby replication. This interval resamples seeds only.
                sampled = seed_draws @ delta / 3
                low, high = np.quantile(sampled, [.025, .975])
                flyby_summary.append(dict(track=track, flyby=flyby, variant=arm,
                    windows=int(counts @ ranked["A", 0].windows), objects=int(counts @ ranked["A", 0].truth),
                    ap50_mean=float(vals.mean()), ap50_std=float(vals.std(ddof=1)),
                    paired_delta=float(delta.mean()) if arm!="A" else None,
                    ci_low=float(low) if arm!="A" else None, ci_high=float(high) if arm!="A" else None))
    write_csv("comparison.csv", summary)
    write_csv("per_flyby.csv", flyby_summary)
    return summary, flyby_summary


def measurements(row, source):
    data, valid, _ = source
    out = []
    for obj in row["objects"]:
        mask = np.zeros(valid.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(obj["polygon"]).astype(np.int32)], 1)
        mask = mask.astype(bool)
        ring = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool) & ~mask
        core, outside = mask & valid, ring & valid
        coverage = core.sum() / max(mask.sum(), 1)
        if core.any() and outside.any():
            methane = np.median(data[0, core]) - np.median(data[0, outside])
            rgb = np.abs(np.median(np.log1p(data[1:, core]), axis=1)
                         - np.median(np.log1p(data[1:, outside]), axis=1)).mean()
        else:
            methane = rgb = None
        out.append((coverage, methane, rgb, obj["ellipse"]["apparent_area_px2"]))
    return out


def stratify(results, rows, arrays):
    properties = {r["id"]: measurements(r, arrays[r["id"]]) for r in rows.values()}
    data = defaultdict(lambda: [0, 0])
    object_rows = []
    for track, folds in TRACKS.items():
        for fold in folds:
            train_ids = json.loads((OUT/f"{fold}_preprocessing.json").read_text())["training_ids"]
            calibration = [obj for ident in train_ids for obj in properties[ident]]
            sizes = np.quantile([obj[3] for obj in calibration], [1/3, 2/3])
            rgb_contrast = np.median([obj[2] for obj in calibration if obj[2] is not None])
            for variant in VARIANTS:
                for seed in range(3):
                    entry = results[fold, variant, seed]
                    for ident, predictions in zip(entry["test_ids"], entry["predictions"], strict=True):
                        _, _, hit = match(rows[ident], [p for p in predictions if p[0] >= entry["threshold"]], np.array([.5]))
                        for obj_index, ((coverage, contrast, rgb, area), detected) in enumerate(zip(properties[ident], hit[0], strict=True)):
                            cover_group = "<30%" if coverage < .3 else (">70%" if coverage > .7 else "30–70%")
                            contrast_group = "Unavailable"
                            if rgb is not None:
                                contrast_group = "Low RGB contrast" if rgb <= rgb_contrast else ("Bright CH4" if contrast > 0 else "Dark CH4")
                            size_group = ("Small", "Medium", "Large")[np.searchsorted(sizes, area)]
                            object_rows.append(dict(track=track, fold=fold, window=ident, object_index=obj_index, variant=variant,
                                seed=seed, detected=bool(detected), methane_coverage=coverage, methane_core_minus_ring=contrast,
                                rgb_core_ring_contrast=rgb, area_px2=area, coverage_group=cover_group,
                                contrast_group=contrast_group, size_group=size_group))
                            for dimension, bucket in (("coverage", cover_group), ("contrast", contrast_group), ("size", size_group)):
                                counts = data[track, variant, seed, dimension, bucket]
                                counts[0] += int(detected)
                                counts[1] += 1
    write_csv("stratified_objects.csv", object_rows)
    summary = []
    for track, dim, bucket in sorted({(track, d, b) for track, _, _, d, b in data}):
        for variant in VARIANTS:
            values = [data[track, variant, seed, dim, bucket] for seed in range(3)]
            ratios = np.asarray([hit/max(n, 1) for hit, n in values])
            support = values[0][1]
            summary.append(dict(track=track, dimension=dim, group=bucket, variant=variant, objects=support,
                                recall_mean=float(ratios.mean()), recall_std=float(ratios.std(ddof=1))))
    write_csv("stratified_recall.csv", summary)
    return summary


def make_gallery(results, rows, arrays):
    figure, axes = plt.subplots(6, 5, figsize=(14, 17), layout="constrained")
    chosen = []
    occupied = 0
    for track, folds in TRACKS.items():
        val_best = max(("B", "C"), key=lambda v: np.mean([results[f, v, s]["validation_ap50"] for f in folds for s in range(3)]))
        cases = []
        for fold in folds:
            a = results[fold, "A", 0]
            m = results[fold, val_best, 0]
            for ident, a_pred, m_pred in zip(a["test_ids"], a["predictions"], m["predictions"], strict=True):
                row = rows[ident]
                a_keep = [p for p in a_pred if p[0] >= a["threshold"]]
                m_keep = [p for p in m_pred if p[0] >= m["threshold"]]
                a_n = int(match(row, a_keep, np.array([.5]))[2].sum())
                m_n = int(match(row, m_keep, np.array([.5]))[2].sum())
                net = m_n - a_n
                fp_delta = (len(m_keep)-m_n) - (len(a_keep)-a_n)
                cases.append(dict(track=track, fold=fold, id=ident, variant=val_best, a=a_keep, m=m_keep, net=net,
                                  fp_delta=fp_delta, missed=len(row["objects"])-m_n,
                                  rank=2*net-fp_delta))
        improvement = max(cases, key=lambda c: (c["net"], -c["fp_delta"], c["id"]))
        regression = min(cases, key=lambda c: (c["rank"], c["net"], c["id"]))
        misses = max([c for c in cases if c["id"] not in (improvement["id"], regression["id"])],
                     key=lambda c: (c["missed"], c["fp_delta"], c["id"]))
        for case in (improvement, regression, misses):
            row = rows[case["id"]]
            data, valid, _ = arrays[row["id"]]
            rgb = np.log1p(data[1:]).transpose(1, 2, 0)
            lo, hi = np.quantile(rgb[valid], [.02, .98], axis=0)
            rgb = np.clip((rgb-lo)/np.maximum(hi-lo, .01), 0, 1)
            rgb[~valid] = 0
            axes_row = axes[occupied]
            occupied += 1
            short = "Fixed" if case["fold"] == "fixed" else case["fold"].replace("_", " ")
            axes_row[0].set_title(f'{short} · PJ{row["orbit"]} · {row["id"]}', loc="left")
            axes_row[0].imshow(rgb)
            values = np.ma.masked_where(~valid, data[0])
            low, high = np.quantile(data[0, valid], [.02, .98])
            axes_row[1].imshow(values, cmap="gray", vmin=low, vmax=high)
            axes_row[1].set_title("Measured CH₄")
            axes_row[2].imshow(rgb)
            axes_row[2].set_title("Ground truth")
            for obj in row["objects"]:
                axes_row[2].add_patch(Polygon(obj["polygon"], fill=False, edgecolor="#61f7aa", linewidth=1.4))
            for j, arm, color, preds in ((3, "A · RGB", "#4dc6ff", case["a"]),
                                         (4, f'{val_best} · methane', "#ffc266", case["m"])):
                axes_row[j].imshow(rgb)
                axes_row[j].set_title(arm)
                for score, box in preds:
                    x0, y0, x1, y1 = box
                    axes_row[j].add_patch(Rectangle((x0,y0), x1-x0,y1-y0,fill=False,edgecolor=color,linewidth=1.3))
                    axes_row[j].text(x0,max(y0-2,0), f"{score:.2f}", color=color, fontsize=6,
                                     bbox=dict(facecolor="black",pad=.5,alpha=.7,edgecolor="none"))
            for ax in axes_row:
                ax.set_axis_off()
            chosen.append({k: v for k, v in case.items() if k not in ("a", "m")})
    figure.suptitle("Experiment 2 Stage 1 · Test-set error analysis (seed 0)", fontsize=17)
    figure.savefig(OUT/"test_overlays.png", dpi=150)
    plt.close(figure)
    write_json(OUT/"overlay_examples.json", chosen)
    return chosen


def write_report(summary, flybys, strata, examples, results):
    lines = ["# JOVIS Experiment 2 · Stage 1", "", "## Matched detector results", "",
             "Metrics are proportions except FP/window. Mean ± sample SD across three seeds. CV pools the out-of-fold predictions within each seed. Δ is paired against A, with a 95% percentile bootstrap over paired flybys and seed slots.", ""]
    for track in TRACKS:
        lines.extend([f"### {track}", "", "| Variant | " + " | ".join(LABELS) + " |",
                      "|---|"+"---|"*len(LABELS)])
        for variant in VARIANTS:
            arms = [r for r in summary if r["track"]==track and r["variant"]==variant]
            cells = []
            for r in arms:
                main = f'{r["mean"]:.3f} ± {r["std"]:.3f}'
                if variant!="A":
                    main += f' <br>Δ {r["paired_delta"]:+.3f} [{r["ci_low"]:+.3f}, {r["ci_high"]:+.3f}]'
                cells.append(main)
            lines.append(f"| {variant} | "+" | ".join(cells)+" |")
        lines.extend(["", "| Test flyby | Windows | Vortices | A AP@50 | B AP@50 | C AP@50 |", "|---|---:|---:|---:|---:|---:|"])
        for orbit in sorted({r["flyby"] for r in flybys if r["track"]==track}):
            values = [r for r in flybys if r["track"]==track and r["flyby"]==orbit]
            aps = [f'{r["ap50_mean"]:.3f} ± {r["ap50_std"]:.3f}' +
                   (f' <br>Δ {r["paired_delta"]:+.3f} [{r["ci_low"]:+.3f}, {r["ci_high"]:+.3f}]' if r["variant"]!="A" else "")
                   for r in values]
            lines.append(f'| PJ{orbit} | {values[0]["windows"]} | {values[0]["objects"]} | '+" | ".join(aps)+" |")
        lines.append("")
    lines += ["Per-flyby intervals resample paired seed slots only. The fixed split has two flybys, so its intervals are sensitive to flyby composition.", "",
              "## Stratified recall", "", "Strata use one-to-one AP@50 matching at the locked validation confidence cut. "
              "Coverage is measured inside the annotation ellipse and used only for evaluation. Methane brightness is the signed median difference between valid core and local ring pixels. "
              "Low RGB contrast uses the fold-training median absolute RGB core–ring difference. Size groups use fold-training ellipse-area tertiles. The <30% and 30–70% coverage groups contain zero test vortices in both tracks, so recall is undefined in those groups.", "",
              "| Track | Dimension | Group | Objects | A recall | B recall | C recall |", "|---|---|---|---:|---:|---:|---:|"]
    for track, dim, bucket in sorted({(r["track"],r["dimension"],r["group"]) for r in strata}):
        values = [r for r in strata if (r["track"],r["dimension"],r["group"])==(track,dim,bucket)]
        cells = [f'{r["recall_mean"]:.3f} ± {r["recall_std"]:.3f}' for r in values]
        lines.append(f'| {track} | {dim} | {bucket} | {values[0]["objects"]} | '+" | ".join(cells)+" |")
    lines += ["", "## Split and input audit", "",
              "| Split | Train | Validation | Test | Exp. 1 train overlap in test |",
              "|---|---|---|---|---|",
              "| Fixed | PJ27, 28, 29, 30, 32, 36 | PJ31 | PJ33, 34 | None |",
              "| Fold 1 | PJ28, 30, 32, 33, 34, 36 | PJ31 | PJ27, 29 | PJ27, 29 |",
              "| Fold 2 | PJ27, 29, 30, 31, 34, 36 | PJ32 | PJ28, 33 | PJ28 |",
              "| Fold 3 | PJ27, 28, 29, 32, 33, 36 | PJ31 | PJ30, 34 | PJ30 |",
              "| Fold 4 | PJ28, 29, 30, 33, 34 | PJ27 | PJ31, 32, 36 | PJ32, 36 |", "",
              "| Split | Exp. 1 training overlap in train | Exp. 1 training overlap in validation |",
              "|---|---|---|",
              "| Fixed | PJ27, 28, 29, 30, 32, 36 | None |",
              "| Fold 1 | PJ28, 30, 32, 36 | None |",
              "| Fold 2 | PJ27, 29, 30, 36 | PJ32 |",
              "| Fold 3 | PJ27, 28, 29, 32, 36 | None |",
              "| Fold 4 | PJ28, 29, 30 | PJ27 |", "",
              "Track 1A used the Experiment 1 checkpoint and scored all 30 fixed test windows. Track 1B initialized from scratch. "
              "The fixed test and validation flybys had no overlap with Experiment 1 training. The 81 native 128×128 tensors contain 72 ellipses across nine flybys. "
              "Ten rows are standalone reviewed backgrounds and one additional reviewed region is merged into X0065. "
              "All 81 window tensors and annotations match across the fixed and grouped datasets. Original channel order is CH₄, R, G, B. The harness shares RGB pixels and the score mask across variants, zeros invalid methane, and uses no vortex masks in preprocessing.", "",
              "Track 1A used 384×384 inputs and Track 1B used native 128×128 inputs. The paired radiances were rendered with a train-only log-RGB percentile stretch, quantized to 8 bits, and divided by 255. "
              "Experiment 1 used an RGB PNG source, so its value range and input size were reproduced, with a different source rendering. "
              "All arms used training-only H/V flips, AdamW at 3e-4, batch 8, 15 epochs, cosine annealing, and the repository score mask, local-peak suppression and box NMS. "
              "Best epochs maximize validation AP@50. Confidence cuts maximize validation F1 on a fixed grid. AP uses ranked pre-cut predictions with the repository .005 decoder floor. "
              "B standardizes CH₄ using training-only valid pixels. C uses valid-pixel window median and MAD, plus a train-only five-term regression on raw R, G, B and label-independent crop-center viewing angle. "
              "The angle is an approximation from Phase 4 projection coordinates and spacecraft position. A zero-output adapter preserved exact RGB output at initialization.", "",
              f"All {len(results)} best checkpoints were reloaded into fresh models. Decoded test predictions matched exactly on replay. "
              "Variant D is pending the Experiment 4 checkpoints and split provenance. The historical gap weights overlap at least one test flyby in each grouped fold.", "",
              "## Prediction overlays", "",
              "The displayed methane variant is selected from mean validation AP@50 for each track. Examples use seed 0. "
              "Positive Δ means the methane arm matched more vortices than A. Negative Δ FP means the methane arm produced fewer false positives.", "",
              "![Test prediction overlays](test_overlays.png)", "",
              "| Track | Window | Methane arm | Δ matched | Δ false positives |",
              "|---|---|---|---:|---:|"]
    lines.extend(f'| {r["track"]} | {r["id"]} | {r["variant"]} | {r["net"]:+d} | {r["fp_delta"]:+d} |' for r in examples)
    (OUT/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    rows = {r["id"]: r for r in scene_records(FIXED)}
    results = {}
    for folds in TRACKS.values():
        for fold in folds:
            for variant in VARIANTS:
                for seed in range(3):
                    path = OUT/fold/variant/f"seed_{seed}"/"result.json"
                    result = json.loads(path.read_text())
                    assert result["replay_exact"] and result["epochs"] == 15
                    results[fold, variant, seed] = result
    summary, flybys = summarize(results, rows)
    arrays = read_arrays(list(rows.values()))
    strata = stratify(results, rows, arrays)
    examples = make_gallery(results, rows, arrays)
    write_report(summary, flybys, strata, examples, results)
    print("Stage 1 report created with 45 verified checkpoints", flush=True)


if __name__ == "__main__":
    main()

