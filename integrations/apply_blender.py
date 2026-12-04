"""Apply posture channels to a copy of the matching, already animated performance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"vendor"))
from blender_curves import write_curve, continuous_quaternions


def apply(args):
    scene = bpy.context.scene
    if not bpy.data.filepath or args.output.suffix.lower() != ".blend" or args.output.exists():
        raise ValueError("Open the input performance and choose a new .blend filename.")
    arm = bpy.data.objects[args.armature]
    if arm.type != "ARMATURE":
        raise ValueError("Expected an armature object.")
    rig_bytes = args.rig.read_bytes()
    rig = json.loads(rig_bytes)
    with np.load(args.posture, allow_pickle=False) as data:
        if str(data["rig_sha256"]) != hashlib.sha256(rig_bytes).hexdigest():
            raise ValueError("The supplied rig differs from the solve calibration.")
        times = data["times"]
        frames = 1 + times * scene.render.fps / scene.render.fps_base
        if frames[0] < scene.frame_start - .01 or frames[-1] > scene.frame_end + .01:
            raise ValueError("Posture times fall outside the input performance.")
        def quaternion(name, values):
            bone = arm.pose.bones[name]
            bone.rotation_mode = "QUATERNION"
            write_curve(bone, "rotation_quaternion", frames, continuous_quaternions(values))
        for j,node in enumerate(rig["spine_chain"]):
            quaternion(node["name"], data["spine_q"][:,j])
        for j,h in enumerate("LR"):
            quaternion(rig["shoulders"][h]["bone"], data["shoulder_q"][:,j])
            for k,role in enumerate(("upper","elbow","wrist","twist")):
                quaternion(rig["hands"][h]["bones"][role], data[h+"_arm_q"][:,k])
            for digit,finger in rig["hands"][h]["fingers"].items():
                d = int(digit)-1
                quaternion(finger["names"][0], data[h+"_root_q"][:,d])
                for k,name in enumerate(finger["names"][1:]):
                    bone = arm.pose.bones[name]
                    bone.rotation_mode = "XYZ"
                    write_curve(bone, "rotation_euler", frames, data[h+"_child_euler"][:,d,k])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Blender remaps external files relative to the save directory. Stage in
    # that same directory so textures and audio resolve after publication.
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".blend", delete=False) as f:
        staged = Path(f.name)
    staged.unlink()
    try:
        result = bpy.ops.wm.save_as_mainfile(filepath=str(staged.resolve()), copy=True, relative_remap=True)
        if "FINISHED" not in result:
            raise RuntimeError("Blender failed to save the performance.")
        if os.name == "nt":
            staged.rename(args.output)
        else:
            os.link(staged, args.output)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("posture","rig","output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--armature", required=True)
    apply(p.parse_args(sys.argv[sys.argv.index("--")+1:]))
