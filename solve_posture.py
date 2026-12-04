"""Compute v7 upper-body channels from an upstream performance and a calibrated rig."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "posture"), str(ROOT / "vendor")]


def resample(values, old, new):
    columns = [np.interp(new, old, c) for c in values.reshape(len(old), -1).T]
    return np.column_stack(columns).reshape((len(new),) + values.shape[1:])


def solve(args):
    os.environ["PIANOMOTION_ASSET_DATA"] = str(args.rig_dir.resolve())
    if args.hand_calibration:
        os.environ["PIANOMOTION_HAND_CALIBRATION"] = str(args.hand_calibration.resolve())
    from solver import Solver, mat3_q
    from cross_priority import CrossSampler
    from cross_track import plan_track, prepare_fingers, fit_contacts
    from cross_continuity import sequence
    from hand_transport import Transport
    from music_state import states_at

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.workers < 1:
        raise ValueError("workers must be at least 1")
    reference = args.reference_motion
    if bool(reference) != bool(args.reference_report):
        raise ValueError("Supply both the v6 motion and its report.")
    if reference:
        if not reference.is_file():
            raise FileNotFoundError(reference)
        meta = json.loads(args.reference_report.read_text(encoding="utf-8"))
        if meta.get("version") != "distributed-spine-turn-first-v6":
            raise ValueError("Expected a v6 reference report.")
        for name, path in [("plan.json", args.plan), ("motion.npz", args.motion)]:
            if meta["source_sha256"][name] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("Reference comes from a different source performance.")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    with np.load(args.motion, allow_pickle=False) as src:
        old = src["times"]
        if old.ndim != 1 or not len(old) or not np.isfinite(old).all() or old[0] < 0 or np.any(np.diff(old) <= 0):
            raise ValueError("Expected finite, increasing performance timestamps in seconds.")
        times = np.unique(np.r_[np.arange(int(np.floor(old[-1]*24))+1)/24, old[-1]])
        names = ["key_depth", "L_wrist", "R_wrist", "L_values", "R_values"]
        if "wrist_pitch" in src:
            names.append("wrist_pitch")
        motion = {k:resample(src[k], old, times) for k in names}
        motion["key_pitches"] = src["key_pitches"].copy()
    motion["times"] = times
    pitch = motion.get("wrist_pitch", np.zeros((len(times), 2)))
    targets = {h:np.column_stack([motion[h+"_wrist"], pitch[:,j]]) for j,h in enumerate("LR")}
    solver = Solver(args.rig_dir)
    sampler = CrossSampler(solver)
    hands = Transport(args.rig_dir, solver)
    states = states_at(plan, times)
    columns = {int(p):i for i,p in enumerate(motion["key_pitches"])}
    surfaces = []
    for i, state in enumerate(states):
        wrists = np.array([targets[h][i,:3] for h in "LR"])
        surfaces.append(sampler.keys.at(state, wrists, lambda p: sampler.keys.keys[p]["top_z"]-motion["key_depth"][i,columns[p]]))
    track = plan_track(sampler, motion, targets, states, surfaces, args.workers)
    prepare_fingers(track, hands, motion, states)
    track, _ = sequence(sampler, hands, track, motion, targets, states, surfaces, reference)

    out = {"times": times, "rig_sha256": np.array(hashlib.sha256((args.rig_dir/"rig.json").read_bytes()).hexdigest())}
    for key, shape in {"spine_q":(3,4), "shoulder_q":(2,4), "upper_body_parameters":(13,),
                       "pad_error_mm":(2,), "wrist_correction_mm":(2,)}.items():
        out[key] = np.empty((len(times),)+shape)
    for h in "LR":
        for key, shape in {"_arm_q":(4,4), "_root_q":(5,4), "_child_euler":(5,2,3)}.items():
            out[h+key] = np.empty((len(times),)+shape)
    for i, option in enumerate(track):
        wrists = dict(zip("LR", option.wrists))
        geom, fk = solver.geometry(option.q, wrists)
        out["upper_body_parameters"][i] = option.q
        out["spine_q"][i] = [mat3_q(m) for m in fk["local"]]
        depths = dict(zip(motion["key_pitches"], motion["key_depth"][i]))
        for j,h in enumerate("LR"):
            out["shoulder_q"][i,j] = geom[h]["clavicle_q"]
            out[h+"_arm_q"][i] = solver.arm_pose(h, wrists[h], geom[h])
            src_values = dict(enumerate(motion[h+"_values"][i], 1))
            values = option.fingers[h] if option.fingers and states[i][h] else src_values
            if states[i][h] and option.contact[j] > .001:
                values = fit_contacts(hands, h, wrists[h], values, states[i][h], depths, src_values)
            out["pad_error_mm"][i,j] = 1000*hands.evaluate(h, wrists[h], values, states[i][h], depths)[0]
            out["wrist_correction_mm"][i,j] = 1000*option.emergency[j]
            for digit in range(1,6):
                rot, e1, e2 = hands.rig.fingers[h][digit].local_rotations(values[digit])
                out[h+"_root_q"][i,digit-1] = rot
                out[h+"_child_euler"][i,digit-1] = [e1,e2]
    if not all(np.isfinite(v).all() for v in out.values() if v.dtype.kind in "fc"):
        raise ValueError("Non-finite posture channels.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp)/"motion.npz"
        np.savez_compressed(staged, **out)
        if os.name == "nt":
            staged.rename(args.output)
        else:
            os.link(staged, args.output)
    print(f"{len(times)} samples | peak pad error {out['pad_error_mm'].max():.2f} mm | {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rig-dir", type=Path, required=True)
    p.add_argument("--hand-calibration", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reference-motion", type=Path)
    p.add_argument("--reference-report", type=Path)
    solve(p.parse_args())
