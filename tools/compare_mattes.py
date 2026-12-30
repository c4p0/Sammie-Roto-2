"""
Compares mattes with a reference, to know if a change makes them better or worse.

    python tools/compare_mattes.py reference result [another_result ...] [--json file]

Each folder has the frames of one clip as grayscale images (8 or 16 bits, in name order, all of
the same size). All the values are errors, so lower is better:

    MAD     mean difference, x1000
    MSE     mean squared difference, x1000
    Grad    difference of the gradients: hair and fine edges
    Edge    mean difference, x1000, only where the reference is neither opaque nor transparent
    dtSSD   difference of the changes between frames, x100: flicker

The gradient and dtSSD metrics are adapted from Sammie Roto Studio (GPL-3.0),
https://github.com/sasaokama98-tech/Sammie-Roto-Studio (sammie/ground_truth_metrics.py).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
METRICS = ("MAD", "MSE", "Grad", "Edge", "dtSSD")


def list_images(folder):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXTENSIONS))
    if not files:
        raise ValueError(f"There are no images in {folder}")
    return [os.path.join(folder, f) for f in files]


def read_alpha(path):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"{path} could not be read")
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path} is not an 8 or 16-bit image")
    if image.ndim == 3:
        image = image[:, :, 0]
    return image.astype(np.float32) / np.iinfo(image.dtype).max


def _gradient_filter(sigma=1.4, epsilon=1e-2):
    half = int(np.ceil(sigma * np.sqrt(-2 * np.log(np.sqrt(2 * np.pi) * sigma * epsilon))))
    x = np.arange(-half, half + 1, dtype=np.float64)
    gaussian = np.exp(-x ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
    kernel = np.outer(gaussian, -x * gaussian / sigma ** 2)
    return (kernel / np.sqrt((kernel ** 2).sum())).astype(np.float32)


GRADIENT_X = _gradient_filter()


def gradient(alpha):
    return cv2.magnitude(cv2.filter2D(alpha, cv2.CV_32F, GRADIENT_X, borderType=cv2.BORDER_REPLICATE),
                         cv2.filter2D(alpha, cv2.CV_32F, GRADIENT_X.T, borderType=cv2.BORDER_REPLICATE))


def compare_frame(result, reference, previous_result=None, previous_reference=None):
    """Metrics of one frame. Edge is None without soft pixels, and dtSSD in the first frame."""
    if result.shape != reference.shape:
        raise ValueError(f"The sizes are different: {result.shape[::-1]} and {reference.shape[::-1]}")
    difference = result - reference
    soft = (reference > 0.02) & (reference < 0.98)
    values = {
        "MAD": float(np.abs(difference).mean() * 1000),
        "MSE": float((difference ** 2).mean() * 1000),
        "Grad": float(((gradient(result) - gradient(reference)) ** 2).sum() / 1000),
        "Edge": float(np.abs(difference[soft]).mean() * 1000) if soft.any() else None,
        "dtSSD": None,
    }
    if previous_result is not None:
        change = difference - (previous_result - previous_reference)
        values["dtSSD"] = float(np.sqrt((change ** 2).mean()) * 100)
    return values


def compare_folders(result, reference):
    """Mean of each metric over a clip."""
    results, references = list_images(result), list_images(reference)
    if len(results) != len(references):
        raise ValueError(f"{result} has {len(results)} frames and {reference} has {len(references)}")

    def frame(i):
        images = [read_alpha(paths[n]) for n in ([i, i - 1] if i else [i]) for paths in (results, references)]
        return compare_frame(*images)

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        frames = list(pool.map(frame, range(len(results))))
    means = {}
    for metric in METRICS:
        values = [f[metric] for f in frames if f[metric] is not None]
        means[metric] = float(np.mean(values)) if values else None
    return means


def main():
    parser = argparse.ArgumentParser(description="Compare mattes with a reference. Lower is better.")
    parser.add_argument("reference")
    parser.add_argument("results", nargs="+")
    parser.add_argument("--json", help="Also save the values in this file")
    args = parser.parse_args()
    try:
        table = {folder: compare_folders(folder, args.reference) for folder in args.results}
    except (OSError, ValueError) as e:
        sys.exit(f"Error: {e}")
    width = max(len(folder) for folder in table)
    print(" " * width, *(f"{metric:>9}" for metric in METRICS))
    for folder, values in table.items():
        print(f"{folder:{width}}", *(f"{'-' if v is None else format(v, '.3f'):>9}" for v in values.values()))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=2)


if __name__ == "__main__":
    main()
