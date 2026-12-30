# sammie/edge_refine.py
"""
Refines the edges of finished mattes with ViTMatte, for hair and other fine details.

Only a band around the edge of the matte and its soft areas can change. The rest stays as the
matting model left it, so details that it missed further away are not recovered.

It needs the optional "textsearch" extra (Transformers), imported only when used.

The idea of refining the uncertain band of a video matte comes from the Hybrid HQ mode of
Sammie Roto Studio (GPL-3.0), https://github.com/sasaokama98-tech/Sammie-Roto-Studio
"""
import importlib.util
import os

import cv2
import numpy as np
import torch

MODELS = ("MatAnyone2", "MatAnyone-E")  # it made the edges of VideoMaMa worse
VITMATTE_DIR = os.path.join("checkpoints", "vitmatte")
INSTALL_HINT = (
    "Refine Edges needs the optional 'transformers' package.\n\n"
    "Run the installer again, choose Reinstall/Repair and answer yes to text search and edge refinement."
)

EDGE_WIDTH = 12  # pixels at each side of the edge, for a short side of 1080
FEATHER = 4      # pixels to blend at the limits of the band
TILE = 1024
WHOLE_SIDE = 1088  # up to here a side is not split, so the 1080 pixels of HD are not done twice
OVERLAP = 128
MARGIN = 64


def is_installed():
    return importlib.util.find_spec("transformers") is not None


def uncertain_band(alpha, width):
    """Pixels where the edge can be: the soft ones and the ones near the contour"""
    band = (alpha > 0.02) & (alpha < 0.98)
    solid = (alpha >= 0.5).astype(np.uint8)
    if width > 0 and solid.any() and not solid.all():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
        band |= cv2.dilate(solid, kernel) != cv2.erode(solid, kernel)
    return band


def _spans(begin, end):
    """Start and end of each tile, to cover from begin to end"""
    if end - begin <= WHOLE_SIDE:
        return [(begin, end)]
    return [(start, start + TILE) for start in sorted({*range(begin, end - TILE, TILE - OVERLAP), end - TILE})]


def find_tiles(band):
    """Tiles (y0, y1, x0, x1) that cover the band, with some image around it"""
    height, width = band.shape
    ys, xs = np.flatnonzero(band.any(axis=1)), np.flatnonzero(band.any(axis=0))
    if not len(ys):
        return []
    y0, y1 = max(0, ys[0] - MARGIN), min(height, ys[-1] + MARGIN + 1)
    x0, x1 = max(0, xs[0] - MARGIN), min(width, xs[-1] + MARGIN + 1)
    tiles = [(*y, *x) for y in _spans(y0, y1) for x in _spans(x0, x1)]
    return [t for t in tiles if band[t[0]:t[1], t[2]:t[3]].any()]


def _tile_weight(height, width):
    """Weight that falls towards the borders, to hide the seams"""
    y = np.minimum(np.arange(1, height + 1), np.arange(height, 0, -1))
    x = np.minimum(np.arange(1, width + 1), np.arange(width, 0, -1))
    return np.clip(np.minimum(y[:, None], x[None, :]) / (OVERLAP / 2), 1e-3, 1).astype(np.float32)


def predict_band(predict, image, alpha, band):
    """Alpha of the band according to predict(image, trimap), and the base alpha in the rest"""
    trimap = np.where(band, 128, np.where(alpha >= 0.5, 255, 0)).astype(np.uint8)
    total, weights = np.zeros_like(alpha), np.zeros_like(alpha)
    for y0, y1, x0, x1 in find_tiles(band):
        weight = _tile_weight(y1 - y0, x1 - x0)
        total[y0:y1, x0:x1] += predict(image[y0:y1, x0:x1], trimap[y0:y1, x0:x1]) * weight
        weights[y0:y1, x0:x1] += weight
    return np.where(band, total / np.maximum(weights, 1e-6), alpha)


def refine(predict, image, alpha):
    """
    Refine the edges of a matte.
    predict: function (image, trimap) -> alpha.
    image, alpha: RGB uint8, and float32 from 0 to 1.
    """
    band = uncertain_band(alpha, round(EDGE_WIDTH * min(alpha.shape) / 1080))
    if not band.any():
        return alpha
    detail = predict_band(predict, image, alpha, band)
    blend = np.clip(cv2.distanceTransform(band.astype(np.uint8), cv2.DIST_L2, 3) / FEATHER, 0, 1)
    return np.clip(alpha + (detail - alpha) * blend, 0, 1)


class ViTMatte:
    def __init__(self, device, model_dir=VITMATTE_DIR):
        from transformers import VitMatteForImageMatting
        self.device = device
        self.model = VitMatteForImageMatting.from_pretrained(model_dir, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def __call__(self, image, trimap):
        """Same preparation as VitMatteImageProcessor: values from -1 to 1 and sides multiple of 32"""
        height, width = trimap.shape
        pixels = np.dstack([image, trimap]).astype(np.float32) / 255
        pixels[:, :, :3] = pixels[:, :, :3] * 2 - 1
        pixels = np.pad(pixels, ((0, -height % 32), (0, -width % 32), (0, 0)))
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1))[None].to(self.device)
        with torch.autocast(torch.device(self.device).type, enabled=False):
            alpha = self.model(pixel_values=tensor).alphas
        return alpha[0, 0, :height, :width].float().cpu().numpy()
