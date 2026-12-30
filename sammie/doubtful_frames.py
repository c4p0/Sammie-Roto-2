# sammie/doubtful_frames.py
"""
Finds the frames where a tracked mask changes suddenly, which is where tracking mistakes
usually start: a part that is lost, another object that is included, a mask that disappears.

Each mask is compared with the one of the previous frame. How much a mask changes depends on
the shot, so there is no fixed limit: a change is only sudden if it is much larger than the
other changes around it.
"""
import os
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

COMPARE_SIZE = 320      # masks are reduced to this size (longest side) to compare them
NEIGHBOURS = 8          # changes before and after that show what is normal
NEIGHBOUR_REACH = 32    # frames before and after where they are looked for
NEIGHBOUR_PERCENTILE = 80  # some of them can be sudden too
HELD_CHANGE = 0.01      # smaller changes are a repeated drawing, common in animation, and don't count as normal
SHAPE_RATIO, MIN_SHAPE_CHANGE = 2.5, 0.08  # times the normal change, and at least this much
AREA_RATIO, MIN_AREA_CHANGE = 3.0, 0.06
MIN_AREA = 0.0002       # of the frame. Smaller masks, or remains of a mask, count as empty
MIN_PRESENCE = 0.25     # of its size nearby. Below it, the object is entering or leaving little by little

# change: how sudden it is, 1 or more. reason: "appears", "disappears", "area" or "shape"
DoubtfulFrame = namedtuple("DoubtfulFrame", "frame object_id reason change")


def _load_small(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    scale = COMPARE_SIZE / max(mask.shape)
    if scale < 1:
        mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return mask.astype(np.float32) / 255


def _centre(mask):
    m = cv2.moments(mask)
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def _difference(a, b):
    return 1 - float(np.minimum(a, b).sum()) / max(float(np.maximum(a, b).sum()), 1e-6)


def measure_change(previous, mask):
    """How much a mask changed: (shape, area), both 0 if it is the same. None if either is empty.
    The shape is compared in place and following the movement of the object, whichever is closer."""
    area_a, area_b = float(previous.sum()), float(mask.sum())
    if min(area_a, area_b) < MIN_AREA * mask.size:
        return None
    (ax, ay), (bx, by) = _centre(previous), _centre(mask)
    moved = cv2.warpAffine(previous, np.float32([[1, 0, bx - ax], [0, 1, by - ay]]),
                           (mask.shape[1], mask.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return (min(_difference(previous, mask), _difference(moved, mask)),
            abs(area_a - area_b) / max(area_a, area_b))


def _suddenness(changes, index, ratio, minimum):
    """For each change, how many times it exceeds the limit set by its neighbours.
    index: 0 for the shape, 1 for the area"""
    def normal_change(around):
        return [c[index] for c in around if c is not None and c[0] >= HELD_CHANGE][:NEIGHBOURS]

    result = []
    for i, change in enumerate(changes):
        if change is None:
            result.append(0)
            continue
        around = (normal_change(changes[max(0, i - NEIGHBOUR_REACH):i][::-1])
                  + normal_change(changes[i + 1:i + 1 + NEIGHBOUR_REACH]))
        normal = float(np.percentile(around, NEIGHBOUR_PERCENTILE)) if around else 0
        result.append(change[index] / max(ratio * normal, minimum))
    return result


def find_in_masks(masks, object_id=0):
    """The doubtful frames of one object. masks: {frame: reduced mask}, only the tracked frames."""
    frames = sorted(masks)
    pairs = [(a, b) for a, b in zip(frames, frames[1:]) if b == a + 1]
    changes = [measure_change(masks[a], masks[b]) for a, b in pairs]
    shape = _suddenness(changes, 0, SHAPE_RATIO, MIN_SHAPE_CHANGE)
    area = _suddenness(changes, 1, AREA_RATIO, MIN_AREA_CHANGE)

    areas = {f: float(masks[f].sum()) for f in frames}
    found = []
    for (a, b), change, s, r in zip(pairs, changes, shape, area):
        if change is None:
            was_there, is_there = (areas[f] >= MIN_AREA * masks[f].size for f in (a, b))
            nearby = max(areas.get(f, 0) for f in range(a - NEIGHBOURS, b + NEIGHBOURS + 1))
            if was_there != is_there and max(areas[a], areas[b]) >= MIN_PRESENCE * nearby:
                found.append(DoubtfulFrame(b, object_id, "appears" if is_there else "disappears", 1.0))
        elif max(s, r) >= 1:
            found.append(DoubtfulFrame(b, object_id, "area" if r >= s else "shape", max(s, r)))
    # A mistake of one frame is a change when it starts and another when it ends: keep the start
    return [d for i, d in enumerate(found) if i == 0 or d.frame != found[i - 1].frame + 1]


def find_doubtful_frames(mask_dir, object_ids, start_frame, end_frame):
    """The doubtful frames of the masks on disk, sorted by frame. Reads every mask of the range."""
    jobs = [(object_id, frame, os.path.join(mask_dir, f"{frame:05d}", f"{object_id}.png"))
            for object_id in object_ids for frame in range(start_frame, end_frame + 1)]
    jobs = [job for job in jobs if os.path.exists(job[2])]
    masks = {}
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        for (object_id, frame, _), mask in zip(jobs, pool.map(lambda job: _load_small(job[2]), jobs)):
            if mask is not None:
                masks.setdefault(object_id, {})[frame] = mask
    found = [d for object_id in masks for d in find_in_masks(masks[object_id], object_id)]
    return sorted(found)
