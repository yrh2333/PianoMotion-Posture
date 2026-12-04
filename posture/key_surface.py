"""Measured key surfaces and the near-straight-arm exception, in world metres."""
from dataclasses import dataclass

import numpy as np


EDGE_FRACTION = .125
STRAIGHT_REACH_RATIO = .965
EDGE_RISE = .012
# Leave room for float curves and for the sub-frame end of the original motion.
SURFACE_MARGIN = .0004


@dataclass(frozen=True)
class KeySurface:
    height: np.ndarray
    lateral: np.ndarray
    edge: np.ndarray
    active: np.ndarray


class Keyboard:
    def __init__(self, keys, right):
        self.keys = {int(p): row for p, row in keys.items()}
        self.right = np.asarray(right)
        self.x = {}
        for p, row in self.keys.items():
            center = (np.asarray(row['bounds_min']) + row['bounds_max']) / 2
            self.x[p] = float(center @ self.right)
        self.ends = min(self.x.values()), max(self.x.values())
        self.white_height = float(np.median([row['top_z'] for p, row in self.keys.items()
                                            if p % 12 in (0, 2, 4, 5, 7, 9, 11)]))

    def at(self, state, wrists, top):
        heights, lateral, edge, active = [], [], [], []
        lo, hi = self.ends
        for j, hand in enumerate('LR'):
            notes = list(state[hand].values())
            wrist_x = float(wrists[j] @ self.right)
            active.append(bool(notes))
            heights.append(min(top(p) for p in notes) if notes else self.white_height)
            x = float(np.mean([self.x[p] for p in notes])) if notes else wrist_x
            lateral.append(x)
            # Both the played chord and its hand must approach the same end.
            # A resting hand or an isolated outer finger of a central chord
            # cannot grant the other hand an elbow-height exception.
            span = hi - lo
            edge.append(bool(notes) and (
                (x <= lo + span * EDGE_FRACTION and wrist_x <= lo + span * .22) or
                (x >= hi - span * EDGE_FRACTION and wrist_x >= hi - span * .22)))
        return KeySurface(*(np.array(v) for v in (heights, lateral, edge, active)))


def elbow_circle(shoulders, wrists, lengths):
    """Return the centre, radius, axis, and lowest possible z for each wrist."""
    delta = wrists - shoulders
    distance = np.linalg.norm(delta, axis=-1)
    axis = delta / np.maximum(distance[..., None], 1e-12)
    l1, l2 = lengths[:, 0], lengths[:, 1]
    legal = np.clip(distance, abs(l1 - l2) + .0002, l1 + l2 - .0002)
    along = (l1*l1 - l2*l2 + legal*legal) / (2 * legal)
    center = shoulders + along[..., None] * axis
    radius = np.sqrt(np.maximum(0., l1*l1 - along*along))
    vertical_radius = radius * np.sqrt(np.maximum(0., 1. - axis[..., 2]**2))
    return distance, axis, center, radius, vertical_radius, center[..., 2] - vertical_radius


def height_ceiling(surface, lowest, extension, margin=SURFACE_MARGIN):
    # An outer key alone never asks an elbow to rise. A raised branch is
    # admitted only when even the bottom of this exact elbow circle is high.
    exceptional = surface.edge & (extension >= STRAIGHT_REACH_RATIO) & (lowest > surface.height)
    return np.where(exceptional, np.minimum(surface.height + EDGE_RISE - margin,
                                            lowest + .0003), surface.height - margin)
