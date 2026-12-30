# sammie/scene_cuts.py
"""
Finds the cuts of a video, because tracking can't follow an object from one shot to another.

Tiny versions of consecutive frames are compared by their correlation, which hardly changes with
flashes or with the exposure. A cut is a change much larger than the ones around it, so shots with
a lot of movement are not split. Dissolves and fades are not found, only hard cuts.
"""
import cv2
import numpy as np

SIZE = (64, 36)         # frames are reduced to this size to compare them
NEIGHBOURS = 8          # changes before and after that show what is normal
NEIGHBOUR_REACH = 24    # frames before and after where they are looked for
HELD_CHANGE = 0.002     # smaller changes are a repeated drawing, common in animation, and don't count
RATIO, MIN_CHANGE = 3.0, 0.3  # times the normal change, and at least this much
CLEAR_RATIO, CLEAR_CHANGE = 1.85, 0.6  # with a change this large, among fast movement, this is enough
SAME_SHOT = 0.15        # less change than this between two frames that are not consecutive: same shot
MIN_CONTRAST = 4.0      # of 255. Below it the frame is a plain color, and noise would decide


class CutFinder:
    """Give it every frame in order with add(), and then get the result with cuts()"""

    def __init__(self):
        self._frames = []

    def add(self, image):
        self._frames.append(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA))

    def cuts(self):
        """First frame of each shot, except the first shot"""
        changes = [_change(a, b) for a, b in zip(self._frames, self._frames[1:])]
        cuts = []
        for i, change in enumerate(changes):
            if change < MIN_CHANGE:
                continue
            around = (_moving(changes[max(0, i - NEIGHBOUR_REACH):i][::-1])
                      + _moving(changes[i + 1:i + 1 + NEIGHBOUR_REACH]))
            ratio = CLEAR_RATIO if change >= CLEAR_CHANGE else RATIO
            if around and change < ratio * np.percentile(around, 80):
                continue
            # Something that covers the image for a moment, like a flash: the shot goes on after it
            if any(_change(self._frames[i], later) < SAME_SHOT for later in self._frames[i + 2:i + 5]):
                continue
            if any(_change(earlier, self._frames[i + 1]) < SAME_SHOT for earlier in self._frames[max(0, i - 3):i]):
                continue
            cuts.append(i + 1)
        return cuts


def _moving(changes):
    return [c for c in changes if c >= HELD_CHANGE][:NEIGHBOURS]


def _change(a, b):
    """0 if both images are the same, about 1 if they have nothing in common"""
    a, b = a.astype(np.float32), b.astype(np.float32)
    a_mean, b_mean = a.mean((0, 1)), b.mean((0, 1))
    a_contrast, b_contrast = a.std(), b.std()
    if min(a_contrast, b_contrast) < MIN_CONTRAST:
        # A plain image has nothing to correlate, so compare the colors
        return min(1.0, float(np.abs(a - b).mean()) / 64)
    a, b = a - a_mean, b - b_mean
    return 1 - float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6))
