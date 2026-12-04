"""Shared note ownership at an exact source time, usable inside Blender."""
import numpy as np


def states_at(plan, times):
    states = [dict(L={}, R={}) for _ in times]
    for note in plan['notes']:
        a = int(np.searchsorted(times, note.get('touch', note['start']) - 1e-8))
        b = int(np.searchsorted(times, note['physical_release'] + 1e-8, side='right'))
        for state in states[a:b]:
            state[note['hand']][note['finger']] = note['pitch']
    return states


def active_notes(plan,t):
    result={h:{} for h in 'LR'}
    for row in plan['notes']:
        if row.get('touch',row['start'])-1e-8<=t<=row['physical_release']+1e-8:
            result[row['hand']][row['finger']]=row['pitch']
    return result
