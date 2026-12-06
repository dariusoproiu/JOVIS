"""Optional light rim adjustment from actual RGB gradients, selected on validation."""
import numpy as np

from build_phase7_ellipse_patches import cv2, scene_pixels
from train_phase7_ellipse_detector import polygons

CIRCLE = np.column_stack((np.cos(np.linspace(0, 2 * np.pi, 64, endpoint=False)),
                         np.sin(np.linspace(0, 2 * np.pi, 64, endpoint=False))))
OFFSETS = np.vstack((np.zeros((1, 5)), np.eye(5), -np.eye(5)))


def normalized_energy(candidates, gx, gy, valid):
    angles = candidates[:, 4]
    cosine, sine = np.cos(angles), np.sin(angles)
    rotate = np.stack((cosine, sine, -sine, cosine), axis=1).reshape(-1, 2, 2)
    boundary = (CIRCLE[None] * candidates[:, None, 2:4]) @ rotate + candidates[:, None, :2]
    normal = (CIRCLE[None] / candidates[:, None, 2:4]) @ rotate
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    x = boundary[:, :, 0].astype(np.float32)
    y = boundary[:, :, 1].astype(np.float32)
    grad_x = cv2.remap(gx, x, y, interpolation=cv2.INTER_LINEAR)
    grad_y = cv2.remap(gy, x, y, interpolation=cv2.INTER_LINEAR)
    sampled = cv2.remap(valid, x, y, interpolation=cv2.INTER_NEAREST).astype(bool)
    projected = abs(grad_x * normal[:, :, 0] + grad_y * normal[:, :, 1])
    local = np.sqrt(projected + 1e-8)
    sector = (local * sampled).reshape(-1, 8, 8).sum(axis=-1)
    count = sampled.reshape(-1, 8, 8).sum(axis=-1)
    sector = sector / np.maximum(count, 1)
    result = np.sort(sector, axis=1)[:, 1:7].mean(axis=1)
    result[sampled.mean(axis=1) < .875] = -1
    return result


def move_to_rim(geometry, gx, gy, valid):
    guesses = geometry[None] + OFFSETS * np.array([.15 * geometry[3], .15 * geometry[3],
                                                   .095 * geometry[2], .095 * geometry[3], .15])
    switched = guesses[:, 2] < guesses[:, 3]
    guesses[switched, 2:4] = guesses[switched, 2:4][:, ::-1]
    guesses[switched, 4] += np.pi / 2
    adjusted = normalized_energy(guesses, gx, gy, valid)
    if adjusted[0] <= .014:
        return geometry
    adjusted[1:] -= .065 * adjusted[0]
    chosen = int(adjusted.argmax())
    if chosen == 0:
        return geometry
    new = guesses[chosen]
    if adjusted[chosen] < 1.035 * adjusted[0]:
        return geometry
    return new


def source_adjustments(dataset, cohort, groups):
    proposals = []
    compared = 0
    moved = 0
    for i, (row, group) in enumerate(zip(cohort.rows, groups)):
        eligible = sorted(range(len(group)), key=lambda j: -group[j][0])[:5]
        eligible = [j for j in eligible if group[j][0] >= .14]
        if not eligible:
            continue
        pixels, valid = scene_pixels(dataset, row)
        actual = np.asarray(pixels, dtype=np.float32) / 255.
        luminance = cv2.cvtColor(actual, cv2.COLOR_RGB2GRAY)
        softened = cv2.GaussianBlur(luminance, (0, 0), 1.30)
        gx = cv2.Sobel(softened, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
        gy = cv2.Sobel(softened, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8))
        scale = np.array([pixels.shape[1] / cohort.side] * 4 + [1])
        for j in eligible:
            score, geometry, _ = group[j]
            target = move_to_rim(geometry * scale, gx, gy, valid) / scale
            compared += 1
            if np.allclose(target, geometry, atol=.0005):
                continue
            x, y = np.rint(target[:2] * scale[:2]).astype(int)
            mask = cohort.masks[i]
            if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):
                continue
            proposals.append((i, j, score, geometry, target))
            moved += 1
    return proposals, dict(considered=compared, moved=moved)


def apply_adjustments(groups, proposals, strength):
    modified = [items.copy() for items in groups]
    for i, j, score, baseline, target in proposals:
        delta = (target[4] - baseline[4] + np.pi/2) % np.pi - np.pi/2
        geometry = baseline + strength * (target - baseline)
        geometry[4] = baseline[4] + strength * delta
        modified[i][j] = (score, geometry, polygons(geometry))
    return modified
