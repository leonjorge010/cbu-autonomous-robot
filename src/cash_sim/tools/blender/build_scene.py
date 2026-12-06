"""Build the TEGR 2nd floor and replay a recorded run in Blender.

    blender --background --factory-startup --python build_scene.py -- SCENE.json OUT.blend \
        [--render FRAME[,FRAME...]] [--camera chase|top] [--percent 50] [--frames-dir DIR]

SCENE.json comes from prepare_scene.py (layout + run + camera path). The
building is a solid block (the floor's bounding box minus the corridor
polygon, plus the atrium blocks) extruded to wall height, so corridors are cut
out of it and rooms read as solid from above. Robot, pedestrians, LiDAR beams,
trail and cameras are keyframed from the run: the motion is the recorded
closed-loop rollout, Blender only replays it. The robot is built to the URDF's
dimensions.

--render renders those frames (PNG) for a quick look; --frames-dir renders the
whole animation as PNGs there (resumable: existing frames are skipped).
"""
import argparse
import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector

WALL_HEIGHT = 3.0
CEILING_HEIGHT = 2.9
FPS = 24
PLAYBACK_SPEED = 2.0      # video seconds = sim seconds / PLAYBACK_SPEED
HOLD_SECONDS = 2.0        # freeze on the last frame
BEAM_MAX = 10.0           # the policy sees ranges clipped to 10 m
PERSON_COLORS = [(0.80, 0.25, 0.20), (0.20, 0.45, 0.75), (0.30, 0.60, 0.35),
                 (0.85, 0.60, 0.20), (0.55, 0.35, 0.65), (0.25, 0.65, 0.65),
                 (0.75, 0.40, 0.55), (0.45, 0.45, 0.45)]


# ---------------------------------------------------------------- helpers
def material(name, color, roughness=0.6, metallic=0.0, emission=None, strength=4.0,
             alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*color, 1.0)
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    if emission is not None:
        bsdf.inputs['Emission Color'].default_value = (*emission, 1.0)
        bsdf.inputs['Emission Strength'].default_value = strength
    if alpha < 1.0:
        bsdf.inputs['Alpha'].default_value = alpha
    return mat


def collection(name):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link(obj, col, mat=None):
    for c in obj.users_collection:
        c.objects.unlink(obj)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    return obj


def box(name, size, location, col, mat, rotation_z=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    obj.rotation_euler.z = rotation_z
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return link(obj, col, mat)


def cylinder(name, radius, depth, location, col, mat, rotation=(0, 0, 0), vertices=24):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=location,
                                        rotation=rotation, vertices=vertices)
    obj = bpy.context.object
    obj.name = name
    return link(obj, col, mat)


def sphere(name, radius, location, col, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=location, segments=24,
                                         ring_count=12)
    obj = bpy.context.object
    obj.name = name
    bpy.ops.object.shade_smooth()
    return link(obj, col, mat)


def empty(name, col, parent=None, location=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    obj.location = location
    col.objects.link(obj)
    obj.parent = parent
    return obj


def fcurve(idblock, data_path, index):
    """The F-curve for data_path[index] on idblock, created if needed (4.4+ slotted actions)."""
    ad = idblock.animation_data or idblock.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(idblock.name + 'Action')
    action = ad.action
    if hasattr(action, 'fcurves') and not hasattr(action, 'layers'):
        return action.fcurves.find(data_path, index=index) \
            or action.fcurves.new(data_path, index=index)
    if ad.action_slot is None:
        ad.action_slot = action.slots.new(id_type=idblock.id_type, name=idblock.name)
    layer = action.layers[0] if action.layers else action.layers.new('Layer')
    strip = layer.strips[0] if layer.strips else layer.strips.new(type='KEYFRAME')
    bag = strip.channelbag(ad.action_slot, ensure=True)
    return bag.fcurves.find(data_path, index=index) or bag.fcurves.new(data_path, index=index)


def keyframes(idblock, data_path, index, frames, values):
    """Set a whole linear F-curve at once (fast; keyframe_insert per frame is slow)."""
    fc = fcurve(idblock, data_path, index)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    co = [c for pair in zip(frames, values) for c in pair]
    fc.keyframe_points.foreach_set('co', co)
    fc.keyframe_points.foreach_set('interpolation', [1] * len(frames))  # LINEAR
    fc.update()


def unwrap(angles):
    out, prev = [], None
    for a in angles:
        if prev is not None:
            a = prev + (a - prev + math.pi) % (2 * math.pi) - math.pi
        out.append(a)
        prev = a
    return out


# ---------------------------------------------------------------- building
def build_building(scene_data, col):
    fs = scene_data['free_space']
    outer = fs['outer']
    xs, ys = [p[0] for p in outer], [p[1] for p in outer]
    pad = 1.0
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad

    walls = material('Wall', (0.82, 0.80, 0.76), roughness=0.8)
    cap = material('WallTop', (0.30, 0.31, 0.34), roughness=0.9)
    mesh = bpy.data.meshes.new('Building')
    bm = bmesh.new()

    def loop(points):
        verts = [bm.verts.new((x, y, 0.0)) for x, y in points]
        return [bm.edges.new((verts[i], verts[(i + 1) % len(verts)]))
                for i in range(len(verts))]

    # Block = bounding rectangle with the corridor polygon as a hole; atrium blocks solid.
    edges = loop([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) + loop(outer)
    bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=True, edges=edges)
    for hole in fs.get('holes', []):
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=True, edges=loop(hole))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        if f.normal.z < 0:
            f.normal_flip()
    ext = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    top = [g for g in ext['geom'] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=top, vec=(0, 0, WALL_HEIGHT))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new('Building', mesh)
    col.objects.link(obj)
    mesh.materials.append(walls)
    mesh.materials.append(cap)
    for poly in mesh.polygons:
        z = sum(mesh.vertices[v].co.z for v in poly.vertices) / len(poly.vertices)
        poly.material_index = 1 if (abs(poly.normal.z) > 0.9 and z > WALL_HEIGHT - 0.01) else 0
    # Bottom faces of the block are never seen; drop them so the floor shows through cleanly.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z < -0.9], context='FACES')
    bm.to_mesh(mesh)
    bm.free()

    floor = material('Floor', (0.55, 0.53, 0.50), roughness=0.35)
    tiles = floor.node_tree
    checker = tiles.nodes.new('ShaderNodeTexChecker')
    checker.inputs['Scale'].default_value = 1.0
    checker.inputs['Color1'].default_value = (0.60, 0.58, 0.55, 1)
    checker.inputs['Color2'].default_value = (0.54, 0.52, 0.49, 1)
    coords = tiles.nodes.new('ShaderNodeTexCoord')
    mapping = tiles.nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (1 / 0.61, 1 / 0.61, 1)  # 2 ft tiles
    tiles.links.new(coords.outputs['Object'], mapping.inputs['Vector'])
    tiles.links.new(mapping.outputs['Vector'], checker.inputs['Vector'])
    tiles.links.new(checker.outputs['Color'], tiles.nodes['Principled BSDF'].inputs['Base Color'])
    bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, 0))
    plane = bpy.context.object
    plane.name = 'Floor'
    plane.scale = (x1 - x0, y1 - y0, 1)
    bpy.ops.object.transform_apply(location=False, scale=True)
    link(plane, col, floor)
    return (x0, x1, y0, y1)


def build_doors(scene_data, col):
    wood = material('DoorWood', (0.45, 0.28, 0.15), roughness=0.5)
    frame = material('DoorFrame', (0.20, 0.20, 0.22), roughness=0.4, metallic=0.6)
    steel = material('ElevatorSteel', (0.75, 0.76, 0.78), roughness=0.25, metallic=1.0)
    sign = material('Sign', (0.10, 0.12, 0.25), roughness=0.4)
    text_mat = material('SignText', (0.95, 0.95, 0.95), roughness=0.4)
    for d in scene_data['doors']:
        cx, cy = d['center']
        n = Vector((math.cos(d['facing']), math.sin(d['facing']), 0))  # toward corridor
        rot = d['facing'] + math.pi / 2  # box x axis along the wall
        if d['kind'] == 'elevator':
            box(d['name'] + '_frame', (1.4, 0.06, 2.3), (cx + n.x * 0.01, cy + n.y * 0.01, 1.15),
                col, frame, rot)
            for side in (-1, 1):
                t = Vector((math.cos(rot), math.sin(rot), 0)) * side * 0.3
                box(d['name'] + f'_panel{side}', (0.58, 0.04, 2.15),
                    (cx + n.x * 0.04 + t.x, cy + n.y * 0.04 + t.y, 1.075), col, steel, rot)
            continue
        box(d['name'] + '_frame', (1.05, 0.06, 2.2), (cx + n.x * 0.01, cy + n.y * 0.01, 1.1),
            col, frame, rot)
        box(d['name'] + '_panel', (0.92, 0.04, 2.12), (cx + n.x * 0.035, cy + n.y * 0.035, 1.06),
            col, wood, rot)
        if d['label']:
            t = Vector((math.cos(rot), math.sin(rot), 0)) * 0.8
            px, py = cx + t.x + n.x * 0.02, cy + t.y + n.y * 0.02
            box(d['name'] + '_sign', (0.30, 0.02, 0.18), (px, py, 1.5), col, sign, rot)
            bpy.ops.object.text_add(location=(px + n.x * 0.012, py + n.y * 0.012, 1.5))
            txt = bpy.context.object
            txt.name = d['name'] + '_label'
            txt.data.body = d['label']
            txt.data.size = 0.09 if len(d['label']) <= 4 else 0.06
            txt.data.align_x, txt.data.align_y = 'CENTER', 'CENTER'
            txt.rotation_euler = (math.pi / 2, 0, d['facing'] - math.pi / 2 + math.pi)
            link(txt, col, text_mat)


def build_ceiling(scene_data, col, bounds):
    """Ceiling plane with recessed light panels (an area light under each)."""
    x0, x1, y0, y1 = bounds
    bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2,
                                                       CEILING_HEIGHT))
    ceil = bpy.context.object
    ceil.name = 'Ceiling'
    ceil.scale = (x1 - x0, y1 - y0, 1)
    ceil.rotation_euler.x = math.pi  # face down
    link(ceil, col, material('CeilingTile', (0.85, 0.85, 0.83), roughness=0.9))
    panel_mat = material('LightPanel', (1, 1, 1), emission=(1.0, 0.97, 0.92), strength=8.0)
    for k, (x, y) in enumerate(scene_data['lights']):
        box(f'Panel{k}', (0.6, 1.2, 0.02), (x, y, CEILING_HEIGHT - 0.01), col, panel_mat)
        light = bpy.data.lights.new(f'Light{k}', 'AREA')
        light.shape, light.size, light.size_y = 'RECTANGLE', 0.6, 1.2
        light.energy = 300
        light.color = (1.0, 0.97, 0.92)
        obj = bpy.data.objects.new(f'Light{k}', light)
        obj.location = (x, y, CEILING_HEIGHT - 0.03)
        col.objects.link(obj)


# ---------------------------------------------------------------- actors
def step_frames(n):
    per_step = FPS * 0.1 / PLAYBACK_SPEED
    return [1 + i * per_step for i in range(n)]


def build_robot(run, col, frames):
    navy = material('RobotBody', (0.05, 0.10, 0.30), roughness=0.35)
    gold = material('RobotTrim', (0.85, 0.65, 0.15), roughness=0.3, metallic=0.8)
    black = material('Rubber', (0.03, 0.03, 0.03), roughness=0.9)
    lidar_mat = material('Lidar', (0.08, 0.08, 0.08), roughness=0.3, metallic=0.5,
                         emission=(0.1, 0.6, 1.0), strength=1.5)
    r = run['robot']
    root = empty('Robot', col)
    z = r['wheel_radius'] + 0.01
    body = box('Chassis', (r['length'], r['width'], r['base_height']),
               (0, 0, z + r['base_height'] / 2 - 0.04), col, navy)
    body.parent = root
    trim = box('Trim', (r['length'] + 0.01, r['width'] + 0.01, 0.025),
               (0, 0, z + r['base_height'] - 0.06), col, gold)
    trim.parent = root
    for side in (-1, 1):
        w = cylinder(f'Wheel{side}', r['wheel_radius'], 0.05,
                     (0, side * (r['width'] / 2 + 0.03), r['wheel_radius']), col, black,
                     rotation=(math.pi / 2, 0, 0))
        w.parent = root
    for x in (r['length'] / 2 - 0.06, -r['length'] / 2 + 0.06):
        c = sphere('Caster', 0.03, (x, 0, 0.03), col, black)
        c.parent = root
    top = z + r['base_height'] - 0.04
    puck = cylinder('Lidar', 0.045, 0.045, (r['lidar_x'], 0, top + 0.0225), col, lidar_mat)
    puck.parent = root
    lidar = empty('LidarOrigin', col, root, (r['lidar_x'], 0, top + 0.03))

    poses = [f['robot'] for f in run['frames']]
    keyframes(root, 'location', 0, frames, [p[0] for p in poses])
    keyframes(root, 'location', 1, frames, [p[1] for p in poses])
    keyframes(root, 'rotation_euler', 2, frames, unwrap([p[2] for p in poses]))

    # LiDAR beams: thin emissive rods from the sensor, length = observed range.
    beam_mat = material('Beam', (0.9, 0.1, 0.1), emission=(1.0, 0.1, 0.05), strength=1.5)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.004, depth=1.0, vertices=6,
                                        location=(0.5, 0, 0), rotation=(0, math.pi / 2, 0))
    proto = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True)
    proto_mesh = proto.data
    bpy.data.objects.remove(proto)
    ranges = [f['ranges'] for f in run['frames']]
    for k, angle in enumerate(run['beam_angles']):
        beam = bpy.data.objects.new(f'Beam{k:02d}', proto_mesh)
        col.objects.link(beam)
        beam.data.materials.clear() if k == 0 else None
        if k == 0:
            beam.data.materials.append(beam_mat)
        beam.parent = lidar
        beam.rotation_euler.z = angle
        keyframes(beam, 'scale', 0, frames, [min(rr[k], BEAM_MAX) for rr in ranges])
    return root


def build_people(run, col, frames):
    skin = material('Skin', (0.85, 0.65, 0.50), roughness=0.6)
    pants = material('Pants', (0.12, 0.13, 0.18), roughness=0.8)
    peds = [f['pedestrians'] for f in run['frames']]
    n = len(peds[0])
    for i in range(n):
        shirt = material(f'Shirt{i}', PERSON_COLORS[i % len(PERSON_COLORS)], roughness=0.7)
        root = empty(f'Person{i}', col)
        torso = cylinder(f'Torso{i}', 0.17, 0.6, (0, 0, 1.18), col, shirt, vertices=20)
        torso.scale = (0.75, 1.0, 1.0)  # shoulders across y (person faces +x)
        torso.parent = root
        head = sphere(f'Head{i}', 0.11, (0, 0, 1.62), col, skin)
        head.parent = root
        legs = []
        for side in (-1, 1):
            hip = empty(f'Hip{i}{side}', col, root, (0, side * 0.08, 0.88))
            leg = cylinder(f'Leg{i}{side}', 0.065, 0.86, (0, 0, -0.43), col, pants, vertices=12)
            leg.parent = hip
            legs.append(hip)
        for side in (-1, 1):
            arm = cylinder(f'Arm{i}{side}', 0.045, 0.6, (0, side * 0.2, 1.15), col, shirt,
                           vertices=10)
            arm.parent = root

        xy = [p[i] for p in peds]
        # Heading from motion, held while standing still; smoothed so turns aren't instant.
        heading, h = [], 0.0
        for k in range(len(xy)):
            a, b = xy[max(k - 1, 0)], xy[min(k + 1, len(xy) - 1)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            if math.hypot(dx, dy) > 0.02:
                target = math.atan2(dy, dx)
                h = h + ((target - h + math.pi) % (2 * math.pi) - math.pi) * (0.35 if k else 1.0)
            heading.append(h)
        dist, swing = 0.0, []
        for k in range(len(xy)):
            if k:
                step = math.hypot(xy[k][0] - xy[k - 1][0], xy[k][1] - xy[k - 1][1])
                dist += step
            speed = 0 if k == 0 else step / 0.1
            swing.append(0.45 * math.sin(dist / 1.4 * 2 * math.pi) * min(speed / 0.6, 1.0))
        keyframes(root, 'location', 0, frames, [p[0] for p in xy])
        keyframes(root, 'location', 1, frames, [p[1] for p in xy])
        keyframes(root, 'rotation_euler', 2, frames, unwrap(heading))
        keyframes(legs[0], 'rotation_euler', 1, frames, swing)
        keyframes(legs[1], 'rotation_euler', 1, frames, [-s for s in swing])


def build_overlay(run, col, frames):
    goal_mat = material('Goal', (0.1, 0.9, 0.3), emission=(0.1, 1.0, 0.3), strength=5.0)
    gx, gy = run['goal']
    bpy.ops.mesh.primitive_torus_add(major_radius=0.3, minor_radius=0.025,
                                     location=(gx, gy, 0.03))
    link(bpy.context.object, col, goal_mat).name = 'Goal'
    beacon = cylinder('GoalBeacon', 0.3, 2.0, (gx, gy, 1.0), col,
                      material('GoalBeam', (0.1, 0.9, 0.3), emission=(0.1, 1.0, 0.3),
                               strength=0.6, alpha=0.15))
    beacon.data.materials[0].surface_render_method = 'BLENDED'

    sub_mat = material('Subgoal', (1.0, 0.5, 0.05), emission=(1.0, 0.5, 0.05), strength=4.0)
    sub = cylinder('Subgoal', 0.09, 0.01, (0, 0, 0.012), col, sub_mat)
    subs = [f['subgoal'] for f in run['frames']]
    keyframes(sub, 'location', 0, frames, [s[0] for s in subs])
    keyframes(sub, 'location', 1, frames, [s[1] for s in subs])

    # Trail: a curve along the driven path, revealed as the robot drives.
    poses = [f['robot'] for f in run['frames']]
    curve = bpy.data.curves.new('Trail', 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = 0.025
    curve.bevel_factor_mapping_end = 'SPLINE'
    spline = curve.splines.new('POLY')
    spline.points.add(len(poses) - 1)
    for k, p in enumerate(poses):
        spline.points[k].co = (p[0], p[1], 0.02, 1)
    trail = bpy.data.objects.new('Trail', curve)
    col.objects.link(trail)
    curve.materials.append(material('Trail', (0.1, 0.5, 1.0), emission=(0.1, 0.5, 1.0),
                                    strength=3.0))
    keyframes(curve, 'bevel_factor_end', 0, frames,
              [k / (len(poses) - 1) for k in range(len(poses))])


def build_cameras(scene_data, col, frames, bounds):
    target = empty('CameraTarget', col)
    cam_data = bpy.data.cameras.new('ChaseCam')
    cam_data.lens = 22
    cam = bpy.data.objects.new('ChaseCam', cam_data)
    col.objects.link(cam)
    track = cam.constraints.new('TRACK_TO')
    track.target = target
    track.track_axis, track.up_axis = 'TRACK_NEGATIVE_Z', 'UP_Y'
    c, t = scene_data['camera'], scene_data['camera_target']
    for k in range(3):
        keyframes(cam, 'location', k, frames, [p[k] for p in c])
        keyframes(target, 'location', k, frames, [p[k] for p in t])

    x0, x1, y0, y1 = bounds
    top_data = bpy.data.cameras.new('TopCam')
    top_data.type = 'ORTHO'
    top_data.ortho_scale = max(x1 - x0, (y1 - y0) * 16 / 9) * 1.02
    top = bpy.data.objects.new('TopCam', top_data)
    top.location = ((x0 + x1) / 2, (y0 + y1) / 2, 30)
    col.objects.link(top)
    return cam, top


def setup_render(scene, n_frames):
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 16
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = int(math.ceil(n_frames + HOLD_SECONDS * FPS))
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.image_settings.file_format = 'PNG'
    world = scene.world or bpy.data.worlds.new('World')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.75, 0.80, 0.88, 1)
    bg.inputs['Strength'].default_value = 0.4
    sun_data = bpy.data.lights.new('Sun', 'SUN')
    sun_data.energy = 3.0
    sun_data.angle = math.radians(8)
    sun = bpy.data.objects.new('Sun', sun_data)
    sun.rotation_euler = (math.radians(25), math.radians(10), math.radians(30))
    scene.collection.objects.link(sun)


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('scene')
    parser.add_argument('blend')
    parser.add_argument('--render', help='comma-separated frames to render as PNG')
    parser.add_argument('--camera', default='chase', choices=['chase', 'top'])
    parser.add_argument('--percent', type=int, default=100, help='resolution percentage')
    parser.add_argument('--frames-dir', help='render the whole animation as PNGs here')
    parser.add_argument('--video', help='render the whole animation to this .mp4 (H.264)')
    args = parser.parse_args(argv)

    data = json.loads(Path(args.scene).read_text())
    run = data['run']
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    frames = step_frames(len(run['frames']))

    bounds = build_building(data, collection('Building'))
    build_doors(data, collection('Doors'))
    ceiling = collection('Ceiling')
    build_ceiling(data, ceiling, bounds)
    build_robot(run, collection('Robot'), frames)
    build_people(run, collection('People'), frames)
    build_overlay(run, collection('Overlay'), frames)
    chase, top = build_cameras(data, collection('Cameras'), frames, bounds)
    setup_render(scene, frames[-1])
    scene.camera = chase if args.camera == 'chase' else top
    ceiling.hide_render = args.camera == 'top'  # look down into the floor from above
    scene.render.resolution_percentage = args.percent
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.blend).resolve()))
    print(f'saved {args.blend}: frames 1-{scene.frame_end}')

    out_dir = Path(args.blend).resolve().parent
    if args.render:
        for f in [int(x) for x in args.render.split(',')]:
            scene.frame_set(f)
            scene.render.filepath = str(out_dir / f'test_{args.camera}_{f:05d}.png')
            bpy.ops.render.render(write_still=True)
            print('rendered', scene.render.filepath)
    if args.video:
        settings = scene.render.image_settings
        if hasattr(settings, 'media_type'):  # Blender 5: video is its own media type
            settings.media_type = 'VIDEO'
        settings.file_format = 'FFMPEG'
        scene.render.ffmpeg.format = 'MPEG4'
        scene.render.ffmpeg.codec = 'H264'
        scene.render.ffmpeg.constant_rate_factor = 'HIGH'
        scene.render.filepath = args.video
        bpy.ops.render.render(animation=True)
        print('wrote', args.video)
    if args.frames_dir:
        scene.render.filepath = str(Path(args.frames_dir).resolve()) + '/frame_'
        scene.render.use_overwrite = False
        scene.render.use_placeholder = True
        bpy.ops.render.render(animation=True)


if __name__ == '__main__':
    main()
