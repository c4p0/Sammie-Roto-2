# sammie/text_search.py
"""
Finds the objects in a single frame that match a short text description.

Grounding DINO only gives a box for each object; the mask then comes from the loaded
segmentation model.

It needs the optional "textsearch" extra (Transformers), imported only when used. The
detector is loaded for one search and released afterwards, so it takes no VRAM while
editing or tracking.
"""
import gc
import importlib.util
import os

import cv2
import numpy as np
import torch

GROUNDING_DINO_DIR = os.path.join("checkpoints", "grounding_dino")
INSTALL_HINT = (
    "This needs the optional 'transformers' package.\n\n"
    "Run the installer again, choose Reinstall/Repair and answer yes to text search and edge refinement."
)


def is_installed():
    """True if the optional dependency is available."""
    return importlib.util.find_spec("transformers") is not None


def split_phrases(text):
    """'Person, red car' -> ['person', 'red car']"""
    phrases = [" ".join(phrase.split()).lower() for phrase in text.replace(".", ",").split(",")]
    return list(dict.fromkeys(phrase for phrase in phrases if phrase))


def inner_point(mask):
    """The (x, y) deepest inside a mask, or None if the mask is empty."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    _, max_value, _, (x, y) = cv2.minMaxLoc(distance)
    return (x - 1, y - 1) if max_value > 0 else None


def _pixel_box(box, image):
    """Whole pixel coordinates inside the image, as plain ints that can be saved to JSON"""
    height, width = image.shape[:2]
    limits = (width - 1, height - 1, width - 1, height - 1)
    return [int(min(max(round(float(value)), 0), limit)) for value, limit in zip(box, limits)]


def _is_duplicate(detection, kept):
    """
    True if a better detection with the same label shows the same object, such as a person
    with and without the jacket: one of the two masks is then almost entirely in the other.
    """
    for other in kept:
        if other["label"] != detection["label"]:
            continue
        overlap = np.count_nonzero(detection["mask"] & other["mask"])
        if overlap > 0.9 * min(np.count_nonzero(detection["mask"]), np.count_nonzero(other["mask"])):
            return True
    return False


def _finish(detections):
    """Best score first, without empty or repeated detections, and with a point for each one"""
    result = []
    for detection in sorted(detections, key=lambda d: -d["score"]):
        if detection["mask"] is None or not detection["mask"].any() or _is_duplicate(detection, result):
            continue
        x, y = inner_point(detection["mask"])
        result.append({**detection, "point": (int(x), int(y))})
    return result


@torch.inference_mode()
def find_boxes_with_grounding_dino(image, text, device, threshold=0.35, text_threshold=0.25,
                                   model_dir=GROUNDING_DINO_DIR):
    """Search an RGB image with Grounding DINO. Returns dicts with label, score and box, best first."""
    from torchvision.ops import nms
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    model = inputs = outputs = None
    try:
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = GroundingDinoForObjectDetection.from_pretrained(
            model_dir, dtype=torch.float32, local_files_only=True).to(device).eval()
        prompt = " ".join(f"{phrase}." for phrase in split_phrases(text))  # the format it was trained with
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
        # The app runs under half precision autocast, which this model was not made for
        with torch.autocast(torch.device(device).type, enabled=False):
            outputs = model(**inputs)
        found = processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=threshold, text_threshold=text_threshold,
            target_sizes=[image.shape[:2]],
        )[0]
        boxes, scores = found["boxes"].float().cpu(), found["scores"].float().cpu()
        labels = found["text_labels"]
    finally:
        del model, inputs, outputs
        gc.collect()

    # It can return the same object more than once. nms() also sorts by score.
    return [{"label": labels[i], "score": float(scores[i]), "box": _pixel_box(boxes[i], image)}
            for i in nms(boxes, scores, iou_threshold=0.8).tolist()]


def find_with_grounding_dino(image, text, device, mask_from_box, **kwargs):
    """
    Search an RGB image with Grounding DINO.

    Returns a list of dicts, best first: label, score, box [x0, y0, x1, y1],
    point (x, y) inside the object, and mask (bool array).
    mask_from_box: function that returns the mask of the object in a box, or None.
    """
    detections = find_boxes_with_grounding_dino(image, text, device, **kwargs)
    for detection in detections:
        mask = mask_from_box(detection["box"])
        detection["mask"] = None if mask is None else mask > 0
    return _finish(detections)
