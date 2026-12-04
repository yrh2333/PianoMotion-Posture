"""AGPL-3.0. Extracted from document97/midi-to-PianoMotion on 2026-12-02. See THIRD_PARTY.md."""
import numpy as np
from recorded_curve_io import replace_linear_curve
def animation_curves(obj):
    if not obj.animation_data or not obj.animation_data.action:
        return []
    action = obj.animation_data.action
    result = []
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(obj.animation_data.action_slot)
            if bag:
                result.extend(bag.fcurves)
    return result
def write_curve(target, data_path, frames, values, index=None):
    """Replace the linear curves of ``target.data_path`` with ``values`` (n,) or (n, k)."""
    owner = target.id_data
    values = np.asarray(values, float)
    columns = values.reshape(len(frames), -1)
    if index is None:
        target.keyframe_insert(data_path=data_path, frame=1)
    else:
        target.keyframe_insert(data_path=data_path, index=index, frame=1)
    path = target.path_from_id(data_path) if target is not owner else data_path
    curves = {c.array_index: c for c in animation_curves(owner) if c.data_path == path}
    for k in range(columns.shape[1]):
        replace_linear_curve(curves[k if index is None else index], frames, columns[:, k])


def continuous_quaternions(q):
    q = np.array(q, float)
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q
