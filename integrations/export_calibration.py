"""Export the three-segment spine and collision data from a seated neutral rig."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np


def world_vertices(skin):
    evaluated = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) != len(skin.data.vertices):
            raise ValueError("The evaluated mesh must preserve vertex indices.")
        coords = np.empty(len(mesh.vertices)*3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        matrix = np.asarray(evaluated.matrix_world)
        return coords.reshape(-1,3) @ matrix[:3,:3].T + matrix[:3,3]
    finally:
        evaluated.to_mesh_clear()


def export(args, out):
    m = json.loads(args.map.read_text(encoding="utf-8"))
    rig = json.loads(args.rig.read_text(encoding="utf-8"))
    arm, skin = (bpy.data.objects[m[k]] for k in ("armature","skin"))
    chain = m["spine_chain"]
    if len(chain) != 3 or skin.find_armature() != arm:
        raise ValueError("Expected three spine nodes and a skin bound to the mapped armature.")
    bones = arm.pose.bones
    def pre(b):
        return arm.matrix_world @ b.parent.matrix @ b.parent.bone.matrix_local.inverted() @ b.bone.matrix_local
    nodes = []
    for i,name in enumerate(chain):
        b = bones[name]
        if (i and b.parent.name != chain[i-1]) or b.bone.inherit_scale != "FULL" or any(not c.mute and c.influence for c in b.constraints):
            raise ValueError(f"Unsupported spine chain or active constraint at {name}.")
        nodes.append(dict(name=name, parent=b.parent.name, world=np.asarray(arm.matrix_world@b.matrix).tolist(),
                          pre=np.asarray(pre(b)).tolist(), basis=np.asarray(b.matrix_basis).tolist()))
    rig["spine_chain"] = nodes
    rig["shoulders"] = {}
    levels = {name:i+1 for i,name in enumerate(chain)}
    for j,h in enumerate("LR"):
        shoulder = bones[m["sides"][h]["shoulder"]]
        upper = bones[rig["hands"][h]["bones"]["upper"]]
        elbow = bones[rig["hands"][h]["bones"]["elbow"]]
        for index,b in enumerate((shoulder,upper,elbow)):
            levels[b.name] = 4+index*2+j
        rig["shoulders"][h] = dict(bone=shoulder.name, world=np.asarray(arm.matrix_world@shoulder.matrix).tolist(),
                                 pre=np.asarray(pre(shoulder)).tolist(), upper_pre=np.asarray(pre(upper)).tolist())
    for h in "LR":
        for name in rig["hands"][h]["bones"].values():
            if name in rig["neutral_bones"] and not np.allclose(rig["neutral_bones"][name], bones[name].matrix, rtol=0, atol=.0001):
                raise ValueError(f"Neutral pose differs from upstream rig at {name}.")
    if not np.allclose(rig["arm_world"], arm.matrix_world, rtol=0, atol=.0001):
        raise ValueError("Armature world matrix differs from upstream calibration.")
    rig["neutral_bones"] = {b.name:np.asarray(b.matrix).tolist() for b in bones}
    mesh = skin.data
    torso = set(m["torso_groups"])
    arms = {h:set(m["sides"][h]["arm_groups"]) for h in "LR"}
    for name in torso.union(*arms.values()):
        if name not in skin.vertex_groups:
            raise ValueError(f"Missing vertex group {name}.")
    groups = {g.index:g.name for g in skin.vertex_groups}
    buckets = {}
    for b in bones:
        ancestor = b
        while ancestor is not None and ancestor.name not in levels:
            ancestor = ancestor.parent
        buckets[b.name] = levels[ancestor.name] if ancestor else 0
    coords = world_vertices(skin)
    mod = next(v for v in skin.modifiers if v.type=="ARMATURE" and v.object==arm)
    enabled = mod.show_viewport
    try:
        mod.show_viewport = False
        bpy.context.view_layer.update()
        rest = world_vertices(skin)
    finally:
        mod.show_viewport = enabled
        bpy.context.view_layer.update()
    weights = np.zeros((len(coords),10))
    contributions = np.zeros((len(coords),10,3))
    A = np.asarray(arm.matrix_world)
    inverse = np.linalg.inv(A)
    transforms = {b.name:A@np.asarray(b.matrix)@np.linalg.inv(b.bone.matrix_local)@inverse for b in bones if b.bone.use_deform}
    ids = {key:[] for key in ("body_ids", "L_arm_ids", "R_arm_ids")}
    for vertex in mesh.vertices:
        i = vertex.index
        members = [(groups[g.group],g.weight) for g in vertex.groups if g.weight>0]
        for key,selected,threshold in (("body_ids",torso,.7),("L_arm_ids",arms["L"],.6),("R_arm_ids",arms["R"],.6)):
            if sum(w for name,w in members if name in selected)>threshold:
                ids[key].append(i)
        for name,w in members:
            if name in transforms:
                k = buckets[name]
                matrix = transforms[name]
                weights[i,k] += w
                contributions[i,k] += w*(matrix[:3,:3]@rest[i]+matrix[:3,3])
    if any(len(v)<8 for v in ids.values()):
        raise ValueError("The mapped skin groups contain too few weighted vertices.")
    unbound = weights.sum(axis=1)<1e-10
    weights[unbound,0] = 1.
    contributions[unbound,0] = coords[unbound]
    bind = np.divide(contributions, weights[:,:,None], out=np.zeros_like(contributions), where=weights[:,:,None]>1e-10)
    weights /= weights.sum(axis=1, keepdims=True)
    mesh.calc_loop_triangles()
    triangles = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
    np.savez_compressed(out/"collision_source.npz",coords=coords,triangles=triangles,**ids)
    np.savez_compressed(out/"spine_skin.npz",coords=coords,weights=weights,bind_points=bind)
    (out/"rig.json").write_text(json.dumps(rig,ensure_ascii=False),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("map","rig","output"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=a.output) as t:
            export(a, Path(t))
            for entry in Path(t).iterdir():
                entry.rename(a.output/entry.name)
    except Exception:
        if not any(a.output.iterdir()):
            a.output.rmdir()
        raise
