"""Distribute an input torso rotation over the three calibrated spine bones."""
import numpy as np


def body_pose(pitch=0., side=0., turn=0.):
    q = np.zeros(13)
    q[:9] = np.outer([.34, .29, .37], [pitch, side, turn]).ravel()
    return q
