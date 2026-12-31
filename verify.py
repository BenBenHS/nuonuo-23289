"""Estuary GT | Blender 4.5.18 LTS. No .blend writes, add-ons or network."""
import bpy
import math
import json
import sys
import hashlib
from array import array
from pathlib import Path
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

S = bpy.context.scene
O = S.objects
PIVOT = Vector((78, 0, 0))
RIGHT = "R.PITCH"
LEFT = "L.PITCH"
TOL = 0.01                 # degrees
EPS = 0.002                # mm for world offsets
REF = Path(__file__).with_name("reference.json")


def check(ok, message):
    if not ok:
        raise RuntimeError("FAIL | " + message)


def update():
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()


def angle(mat):
    return math.degrees(math.atan2(mat[0][2], mat[0][0]))


def flat(mat):
    return [round(v, 7) for row in mat for v in row]


def data_signature(o):
    """Compare the authored cage/splines, independently of render tessellation."""
    h = hashlib.sha256()
    def add(value):
        h.update(repr(value).encode("utf-8") + b"\0")

    def buffer(rows, attr, n, kind="f"):
        buf = array(kind, [0]) * (len(rows) * n)
        rows.foreach_get(attr, buf)
        h.update(buf.tobytes())

    if o.type == "MESH":
        buffer(o.data.vertices, "co", 3)
        buffer(o.data.loops, "vertex_index", 1, "i")
        buffer(o.data.polygons, "loop_total", 1, "i")
    if o.type == "CURVE":
        add((o.data.bevel_depth, o.data.bevel_resolution, o.data.use_fill_caps))
        for spline in o.data.splines:
            add((spline.type, spline.use_cyclic_u, len(spline.points)))
            buffer(spline.points, "co", 4)
    for mod in o.modifiers:
        add((mod.type, mod.show_viewport, mod.show_render))
        if mod.type == "BEVEL":
            add((mod.width, mod.segments, mod.angle_limit))
        if mod.type == "SUBSURF":
            add((mod.levels, mod.render_levels))
    add([slot.material.name if slot.material else None for slot in o.material_slots])
    return h.hexdigest()


def reference():
    """Return the neutral object's world transform and native data signature."""
    graph = update()
    return {o.name: {"parent": o.parent.name if o.parent else None,
                     "type": o.type, "world": flat(o.evaluated_get(graph).matrix_world),
                     "shape": data_signature(o)}
            for o in sorted(O, key=lambda a: a.name) if o.type in {"MESH","CURVE","EMPTY"}}


def asset_check(ref):
    paths = [p for p in bpy.utils.blend_paths() if p]
    check(not paths and not bpy.data.libraries, "external files")
    check(not any(i.source in {"FILE", "SEQUENCE", "MOVIE", "TILED"}
                  for i in bpy.data.images), "image dependency")
    check(not bpy.data.texts and not bpy.data.actions and not bpy.data.armatures,
          "unexpected scripts / actions / armatures")
    check(S.unit_settings.system == "METRIC" and
          abs(S.unit_settings.scale_length - 0.001) < 1e-8, "unit scale")
    check(len(bpy.data.materials) == 12 and all(
        m.use_nodes and m.node_tree and any(n.type == "OUTPUT_MATERIAL" and
        n.inputs["Surface"].is_linked for n in m.node_tree.nodes)
        for m in bpy.data.materials), "material output")
    check(sum(o.type == "CAMERA" for o in O) == 5 and
          sum(o.type == "LIGHT" for o in O) == 5, "studio inventory")
    check(set(ref) == {o.name for o in O if o.type in {"MESH", "CURVE", "EMPTY"}},
          "geometry inventory")
    for name, spec in ref.items():
        o = O[name]
        check(o.type == spec["type"] and (o.parent.name if o.parent else None)
              == spec["parent"], name + " type/parent")
        check(data_signature(o) == spec["shape"], name + " geometry/stack/material slots")
        check(not o.hide_render and not o.hide_viewport and o.visible_get(),
              name + " hidden")
    for name, limit in ((RIGHT, 12), (LEFT, 0)):
        c = O[name].constraints
        check(len(c) == 1 and c[0].type == "LIMIT_ROTATION", name + " constraint")
        c = c[0]
        check(c.is_valid and not c.mute and c.enabled and c.owner_space == "WORLD"
              and abs(c.influence - 1.0) < 1e-6 and c.use_transform_limit
              and c.use_limit_x and c.use_limit_y and c.use_limit_z,
              name + " constraint state")
        check(all(abs(math.degrees(v) - want) < 0.0001 for v, want in
              zip((c.min_x,c.max_x,c.min_y,c.max_y,c.min_z,c.max_z),
                  (0,0,-limit,limit,0,0))), name + " limit values")
    print("ASSETS | paths=0 | mesh=128 curve=26 materials=12 cameras=5 lights=5")


def pose_check(ref, target):
    graph = update()
    y = angle(O[RIGHT].evaluated_get(graph).matrix_world)
    check(abs(y-target) <= TOL, f"expected {target:+g} deg, evaluated {y:+.5f}")
    rot = (Matrix.Translation(PIVOT) @ Matrix.Rotation(math.radians(y), 4, "Y")
           @ Matrix.Translation(-PIVOT))
    world = {}
    for name, item in ref.items():
        a = item["world"]
        base = Matrix([a[i:i+4] for i in range(0,16,4)])
        should_move = (item["parent"] == RIGHT or name == RIGHT)
        expected = rot @ base if should_move else base
        got = O[name].evaluated_get(graph).matrix_world.copy()
        err = max(abs(got[i][j] - expected[i][j]) / (EPS if j == 3 else 0.00003)
                  for i in range(3) for j in range(4))
        check(math.isfinite(err) and err <= 1, name + " unexpected world transform")
        world[name] = got
    return y, world


def geometry(names):
    graph = update()
    shapes = {}
    for name in names:
        o = O[name].evaluated_get(graph)
        m = o.to_mesh()
        try:
            check(len(m.polygons) > 0, name + " empty mesh")
            verts = [v.co.copy() for v in m.vertices]
            faces = [tuple(p.vertices) for p in m.polygons]
            shapes[name] = (verts, faces, [Vector(p) for p in o.bound_box])
        finally:
            o.to_mesh_clear()
    return shapes


def evaluate(shapes, world, name):
    v, f, _ = shapes[name]
    points = [world[name] @ p for p in v]
    return points, BVHTree.FromPolygons(points, f)


def bounds(shapes, world, name):
    vs = [world[name] @ p for p in shapes[name][2]]
    return [(min(axis), max(axis)) for axis in zip(*vs)]


def intersects(a, b):
    return all(h1 >= l2 and h2 >= l1 for (l1,h1),(l2,h2) in zip(a,b))


def audit(ref, mode):
    asset_check(ref)
    want = 0 if mode == "base" else 10
    raw = math.degrees(O[RIGHT].rotation_euler.y)
    y, world = pose_check(ref, want)
    check(abs(raw-want) <= TOL, "raw Y angle")
    moving = sorted(k for k, row in ref.items() if row["parent"] == RIGHT)
    fixed = sorted(k for k, row in ref.items() if row["type"] in ("MESH","CURVE")
                   and k not in moving and k != "Cove")
    check(len(moving)==51 and len(fixed)==102, "unexpected assembly partition")
    print(f"POSE | mode={mode} raw={raw:+.5f} evaluated={y:+.5f} deg "
          f"| moving={len(moving)} fixed={len(fixed)}")
    shapes = geometry(moving + fixed)
    fixed_boxes = {k:bounds(shapes,world,k) for k in fixed}
    stationary = {}
    for k in fixed:
        if intersects(fixed_boxes[k], [(15,150),(-65,65),(-65,65)]):
            stationary[k] = evaluate(shapes, world, k)
    shaft_min = axial_min = float("inf")
    tests = 0
    original = O[RIGHT].rotation_euler.copy()
    try:
        for value in [-20] + list(range(-12,13)) + [20]:
            O[RIGHT].rotation_euler.y = math.radians(value)
            actual, world = pose_check(ref, max(-12, min(12, value)))
            active = {}
            def mesh(key):
                if key in stationary:
                    return stationary[key]
                if key not in active:
                    active[key] = evaluate(shapes, world, key)
                return active[key]
            for k in moving:
                box = bounds(shapes,world,k)
                for j in fixed:
                    if not intersects(box,fixed_boxes[j]):
                        continue
                    tests += 1
                    check(not mesh(k)[1].overlap(mesh(j)[1]),
                          f"{value:+} deg: {k} crosses {j}")
            for end, sign in (("F",-1), ("B",1)):
                prefix = "R."+end+"."
                eye, tree = mesh(prefix+"Eye")
                axis = Vector((78, sign*50, 0))
                bore = tree.find_nearest(axis)[3]
                shaft = mesh(prefix+"Spindle")[0]
                radius = max(math.hypot(p.x-78,p.z) for p in shaft)
                gap = bore-radius
                inside = min(sign*p.y for p in eye) - max(sign*p.y for p in mesh(prefix+"Thrust")[0])
                outside = min(sign*p.y for p in mesh(prefix+"Head")[0]) - max(sign*p.y for p in eye)
                check(gap > 0.48 and min(inside,outside) > 0.54,
                      f"{prefix}bearing clearance ({gap:.4f}, {inside:.4f}, {outside:.4f})")
                shaft_min = min(shaft_min, gap)
                axial_min = min(axial_min, inside, outside)
            print(f"SWEEP | input={value:+3d} evaluated={actual:+8.4f} deg | overlap=0")
    finally:
        O[RIGHT].rotation_euler = original
        update()
    pose_check(ref, want)
    print(f"FIT | tested_pairs={tests} radial_min={shaft_min:.4f} mm "
          f"axial_min={axial_min:.4f} mm | samples=27")
    print("PASS | " + mode)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    check(len(args) in (1, 2) and args[0] in ("base", "task"),
          "use -- base or -- task [new-report.txt]")
    ref = json.loads(REF.read_text(encoding="utf-8"))
    if len(args) == 1:
        audit(ref, args[0])
    else:
        from contextlib import redirect_stdout
        report = Path(args[1])
        check(report.suffix.lower()==".txt", "report must be a new .txt file")
        with report.open("x", encoding="utf-8") as output, redirect_stdout(output):
            try:
                audit(ref, args[0])
            except Exception as exc:
                print(str(exc))
                raise
