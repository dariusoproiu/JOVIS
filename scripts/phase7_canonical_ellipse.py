"""Affine coordinates for refinement around a rotated and scaled ellipse proposal."""
import numpy as np

from build_phase7_ellipse_patches import crop_radius, cv2


def canonical_frame(major, minor, angle, side):
    portrait = crop_radius(major, side)
    cross = min(portrait, max(.60 * portrait, crop_radius(minor, side)))
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c * portrait, -s * cross], [s * portrait, c * cross]])


def stretch_crop(pixels, measured, centre, transform, size):
    step = transform * (2 / size)
    origin = np.asarray(centre) + transform @ np.array([1 / size - 1, 1 / size - 1])
    matrix = np.column_stack((step, origin))
    color = cv2.warpAffine(pixels, matrix, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(measured.astype(np.uint8), matrix, (size, size),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    color[valid == 0] = 0
    return np.dstack((color, 255 * valid))


def ellipse_map(source, transform, offset):
    """Transport a centre and ellipse quadratic form through an affine map."""
    source = np.asarray(source)
    angle = source[..., 4]
    a, b = source[..., 2], source[..., 3]
    c, s = np.cos(angle), np.sin(angle)
    axes = np.stack((a * c, -b * s, a * s, b * c), axis=-1).reshape((*source.shape[:-1], 2, 2))
    basis = transform @ axes
    eigenvalues, vectors = np.linalg.eigh(basis @ np.swapaxes(basis, -1, -2))
    direction = vectors[..., :, 1]
    theta = np.arctan2(direction[..., 1], direction[..., 0])
    centres = (transform @ source[..., :2, None])[..., 0] + offset
    return np.concatenate((centres, np.sqrt(np.maximum(eigenvalues[..., ::-1], 0)), theta[..., None]), axis=-1)


def canonical_positive(pixels, valid, shape, variant, random, size):
    centre = shape[:2].copy()
    a, b, angle = shape[2:]
    if variant:
        centre += a * np.clip(random.normal(0, .20, 2), -.50, .50)
        a *= np.clip(np.exp(random.normal(-.05, .24)), .60, 1.65)
        b *= np.clip(np.exp(random.normal(-.05, .22)), .60, 1.55)
        a, b = max(a, b), min(a, b)
        angle += random.normal(0, .49)
    matrix = canonical_frame(a, b, angle, pixels.shape[1])
    reverse = np.linalg.inv(matrix)
    label = ellipse_map(shape, reverse, -(reverse @ centre))
    return stretch_crop(pixels, valid, centre, matrix, size), label
