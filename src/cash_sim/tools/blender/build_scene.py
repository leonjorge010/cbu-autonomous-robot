"""Build the TEGR 2nd floor and replay a recorded run in Blender.

    blender --background --factory-startup --python build_scene.py -- SCENE.json OUT.blend \
        [--render FRAME[,FRAME...]] [--camera chase|top] [--tour] [--percent 50] [--frames-dir DIR]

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

WALL_HEIGHT = 3.4
CEILING_HEIGHT = 3.3      # open (black, exposed services) ceiling in the halls
SOFFIT_HEIGHT = 3.0       # white drywall ceiling: Stair 1 lobby, learning zones
LED_HEIGHT = 2.95         # the linear LED strip hanging down each hall
DOOR_WIDTH = 1.067        # 3'6" (tape-measured 2026-12-06)
DOOR_HEIGHT = 2.438       # 8'
TEXTURES = None           # textures/ next to SCENE.json (make_textures.py), set in main()
# Hall center lines (layout frame), for the LED strip and the ducts above it.
HALLS = {'south': ((12.9, 11.95), (50.9, 11.95)),
         'west': ((14.05, 13.0), (14.05, 60.4)),
         'north': ((13.3, 60.0), (50.6, 60.0))}
STAIR_LOBBY = (1.5, 12.9, 9.5, 20.5)        # x0, x1, y0, y1 under the white ceiling
COLORED_SERVICES_X = 36.0  # north hall east of here: teal duct, orange tray, red pipe
FPS = 24
# Area light power (W). 500/100 blew the cream walls out to white under AgX; 130/40 keeps
# their color and shading (tested 500, 220, 130 on the tour and chase frames).
LIGHT_ENERGY = 130        # under the open black hall ceiling
LIGHT_ENERGY_WHITE = 40   # under white ceilings (lobby, learning zones), which bounce more
CAMERA_FILL_ENERGY = 30   # W, see add_camera_fill
SHOT_LENS = 22            # mm, cut-away cameras (chase: 20)
PLAYBACK_SPEED = 1.5      # video seconds = sim seconds / PLAYBACK_SPEED (2.0 felt fast)
HOLD_SECONDS = 2.0        # freeze on the last frame
BEAM_MAX = 10.0           # the policy sees ranges clipped to 10 m
PANTS_COLORS = [(0.10, 0.14, 0.26), (0.08, 0.08, 0.09), (0.45, 0.40, 0.30),
                (0.25, 0.26, 0.28), (0.14, 0.20, 0.33)]
HAIR_COLORS = [(0.06, 0.04, 0.03), (0.25, 0.15, 0.08), (0.45, 0.32, 0.18),
               (0.03, 0.03, 0.03), (0.55, 0.45, 0.30)]
SKIN_COLORS = [(0.87, 0.68, 0.55), (0.62, 0.43, 0.30), (0.40, 0.26, 0.18),
               (0.80, 0.60, 0.45), (0.95, 0.78, 0.65)]
PERSON_HEIGHTS = [1.0, 0.95, 1.04, 0.97, 1.02, 0.93, 1.06, 0.99]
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


def srgb(r, g, b):
    """0-255 sRGB (as picked from the photos) to linear for Base Color."""
    return tuple(((c / 255 + 0.055) / 1.055) ** 2.4 if c > 10 else c / 255 / 12.92
                 for c in (r, g, b))


def textured(name, image, tile, roughness=0.6, bump=0.0, tint=None, tile_z=None,
             centered=False):
    """Material with an image box-projected in object space, one copy per tile meters.

    centered maps one copy onto a box of that size centered on its object origin (a
    picture rather than a pattern). Falls back to the tint (or mid grey) when the texture
    file is missing."""
    mat = material(name, tint or (0.5, 0.5, 0.5), roughness=roughness)
    path = TEXTURES / image if TEXTURES else None
    if path is None or not path.exists():
        print(f'warning: texture {image} not found, {name} is flat', file=sys.stderr)
        return mat
    nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']
    coords = nt.nodes.new('ShaderNodeTexCoord')
    mapping = nt.nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (1 / tile, 1 / tile, 1 / (tile_z or tile))
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    tex.projection, tex.projection_blend = 'BOX', 0.15
    if centered:
        mapping.inputs['Location'].default_value = (0.5, 0.5, 0.5)
        tex.extension = 'EXTEND'
    nt.links.new(coords.outputs['Object'], mapping.inputs['Vector'])
    nt.links.new(mapping.outputs['Vector'], tex.inputs['Vector'])
    color = tex.outputs['Color']
    if tint is not None:
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type, mix.blend_type = 'RGBA', 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        nt.links.new(color, mix.inputs['A'])
        mix.inputs['B'].default_value = (*tint, 1.0)
        color = mix.outputs['Result']
    nt.links.new(color, bsdf.inputs['Base Color'])
    if bump > 0:
        b = nt.nodes.new('ShaderNodeBump')
        b.inputs['Strength'].default_value = bump
        nt.links.new(tex.outputs['Color'], b.inputs['Height'])
        nt.links.new(b.outputs['Normal'], bsdf.inputs['Normal'])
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


def ellipsoid(name, radii, location, col, mat, parent=None):
    """Smooth ellipsoid with semi-axes radii (x, y, z), scale applied."""
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0, 0, 0), segments=24,
                                         ring_count=14)
    obj = bpy.context.object
    obj.name = name
    obj.scale = radii
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.object.shade_smooth()
    obj.location = location
    link(obj, col, mat)
    obj.parent = parent
    return obj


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
def is_stairwell(hole, keepout):
    """The hole that is Stair 1's open stairwell (railing, not a solid block)."""
    if 'stair_1' not in keepout:
        return False
    x0, y0, x1, y1 = keepout['stair_1']
    cx = sum(p[0] for p in hole) / len(hole)
    cy = sum(p[1] for p in hole) / len(hole)
    return x0 <= cx <= x1 and y0 <= cy <= y1


def wall_kind(mid, normal, partition_hole):
    """Which finish a wall face gets, from where it is and which way it faces.

    From the 2026-12-05 photos and walkthrough: the atrium side of the west hall and of the
    north hall up to Learning Zone 4 is a white egg-crate grille; the block inside Learning
    Zone 3 is a maple-clad partition (its TV is furniture); everything else is cream drywall
    (the charcoal panels are door surrounds, added with the doors; the triangle mosaic is
    part of the LZ3 bar counter in furniture.yaml).
    """
    x, y = mid
    nx, ny = normal
    if partition_hole and 15.5 < x < 17.6 and 36.4 < y < 42.5:
        return 'maple'
    if nx < -0.7 and 15.3 < x < 16.4 and 19.5 < y < 59.5 and not 33.6 < y < 44.7:
        return 'grille'
    if ny > 0.7 and 58.4 < y < 59.4 and 15.5 < x < 24.6:
        return 'grille'
    return 'wall'


def build_building(scene_data, col):
    fs = scene_data['free_space']
    keepout = scene_data.get('keepout', {})
    outer = fs['outer']
    xs, ys = [p[0] for p in outer], [p[1] for p in outer]
    pad = 1.0
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad

    mats = {'wall': material('Wall', srgb(226, 212, 186), roughness=0.75),
            'cap': material('WallTop', (0.30, 0.31, 0.34), roughness=0.9),
            'grille': textured('Grille', 'grille.png', 0.6, roughness=0.5, bump=0.3),
            'maple': material('PartitionMaple', srgb(205, 160, 105), roughness=0.45)}
    order = list(mats)
    mesh = bpy.data.meshes.new('Building')
    bm = bmesh.new()

    def loop(points):
        verts = [bm.verts.new((x, y, 0.0)) for x, y in points]
        return [bm.edges.new((verts[i], verts[(i + 1) % len(verts)]))
                for i in range(len(verts))]

    # Block = bounding rectangle with the corridor polygon as a hole; atrium blocks solid.
    edges = loop([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) + loop(outer)
    bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=True, edges=edges)
    stairwells = []
    partition_hole = 'learning_zone_3' in keepout
    for hole in fs.get('holes', []):
        if is_stairwell(hole, keepout):
            stairwells.append(hole)
            continue
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=True, edges=loop(hole))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        if f.normal.z < 0:
            f.normal_flip()
    ext = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    top = [g for g in ext['geom'] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=top, vec=(0, 0, WALL_HEIGHT))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Bottom faces of the block are never seen; drop them so the floor shows through cleanly.
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z < -0.9], context='FACES')
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new('Building', mesh)
    col.objects.link(obj)
    for name in order:
        mesh.materials.append(mats[name])
    for poly in mesh.polygons:
        if abs(poly.normal.z) > 0.9:
            poly.material_index = order.index('cap')
            continue
        c = poly.center
        poly.material_index = order.index(
            wall_kind((c.x, c.y), (poly.normal.x, poly.normal.y), partition_hole))

    floor = textured('Floor', 'floor_concrete.jpg', 1.2, roughness=0.22, bump=0.05,
                     tint=(0.95, 0.95, 0.95))
    bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, 0))
    plane = bpy.context.object
    plane.name = 'Floor'
    plane.scale = (x1 - x0, y1 - y0, 1)
    bpy.ops.object.transform_apply(location=False, scale=True)
    link(plane, col, floor)

    # Carpet in the learning zones (their keep-out rectangles).
    carpet = textured('Carpet', 'carpet.jpg', 0.6, roughness=0.95, bump=0.1)
    for name, (a, b, c, d) in keepout.items():
        if name.startswith('learning_zone'):
            box(f'Carpet_{name}', (c - a, d - b, 0.004), ((a + c) / 2, (b + d) / 2, 0.002),
                col, carpet)
    for k, hole in enumerate(stairwells):
        build_stairwell(hole, col, k)
    return (x0, x1, y0, y1)


def build_stairwell(hole, col, k):
    """Stair 1's open well: dark void below, slatted black railing with a maple cap."""
    xs, ys = [p[0] for p in hole], [p[1] for p in hole]
    void = material('StairVoid', (0.02, 0.02, 0.025), roughness=0.9)
    box(f'StairVoid{k}', (max(xs) - min(xs), max(ys) - min(ys), 0.004),
        ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 0.003), col, void)
    slats = material('RailingSlats', (0.02, 0.02, 0.02), roughness=0.4, metallic=0.6)
    nt = slats.node_tree
    coords = nt.nodes.new('ShaderNodeTexCoord')
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    scale = nt.nodes.new('ShaderNodeMath')
    scale.operation, scale.inputs[1].default_value = 'MULTIPLY', 1 / 0.09  # 9 cm slat pitch
    frac = nt.nodes.new('ShaderNodeMath')
    frac.operation = 'FRACT'
    cut = nt.nodes.new('ShaderNodeMath')
    cut.operation, cut.inputs[1].default_value = 'LESS_THAN', 0.45
    nt.links.new(coords.outputs['Object'], sep.inputs['Vector'])
    nt.links.new(sep.outputs['Z'], scale.inputs[0])
    nt.links.new(scale.outputs[0], frac.inputs[0])
    nt.links.new(frac.outputs[0], cut.inputs[0])
    nt.links.new(cut.outputs[0], nt.nodes['Principled BSDF'].inputs['Alpha'])
    maple = material('Maple', srgb(205, 160, 105), roughness=0.45)
    n = len(hole)
    for i in range(n):
        (ax, ay), (bx, by) = hole[i], hole[(i + 1) % n]
        length = math.hypot(bx - ax, by - ay)
        if length < 0.05:
            continue
        rot = math.atan2(by - ay, bx - ax)
        mid = ((ax + bx) / 2, (ay + by) / 2)
        box(f'Railing{k}_{i}', (length, 0.03, 1.0), (*mid, 0.5), col, slats, rot)
        box(f'RailCap{k}_{i}', (length + 0.08, 0.12, 0.05), (*mid, 1.05), col, maple, rot)


def build_doors(scene_data, col):
    """Doors as photographed: maple classroom doors with a tall narrow window in a dark
    frame, set in a floor-to-ceiling charcoal wallcovering panel; navy restroom doors;
    stainless elevators."""
    maple = material('DoorMaple', srgb(205, 160, 105), roughness=0.45)
    navy = material('RestroomDoor', srgb(28, 33, 58), roughness=0.4)
    frame = material('DoorFrame', (0.02, 0.02, 0.022), roughness=0.4, metallic=0.6)
    glass = material('DoorGlass', (0.01, 0.012, 0.015), roughness=0.05, metallic=0.2)
    steel = material('ElevatorSteel', (0.75, 0.76, 0.78), roughness=0.25, metallic=1.0)
    accent = textured('AccentWall', 'accent_wall.jpg', 0.7, roughness=0.7,
                      tint=(0.55, 0.55, 0.57))
    sign = material('Sign', (0.10, 0.12, 0.25), roughness=0.4)
    text_mat = material('SignText', (0.95, 0.95, 0.95), roughness=0.4)

    def at(c, n, t, out, along, z):
        return (c[0] + n.x * out + t.x * along, c[1] + n.y * out + t.y * along, z)

    for d in scene_data['doors']:
        c = d['center']
        n = Vector((math.cos(d['facing']), math.sin(d['facing']), 0))  # toward corridor
        rot = d['facing'] + math.pi / 2  # box x axis along the wall
        t = Vector((math.cos(rot), math.sin(rot), 0))
        if d['kind'] == 'elevator':
            # Wider and taller than a classroom door (photo elevator2_facing-elevator2).
            box(d['name'] + '_frame', (1.75, 0.06, 2.6), at(c, n, t, 0.01, 0, 1.3),
                col, steel, rot)
            for side in (-1, 1):
                box(d['name'] + f'_panel{side}', (0.66, 0.04, 2.45),
                    at(c, n, t, 0.04, side * 0.335, 1.225), col, steel, rot)
            continue
        restroom = d['name'].startswith('restroom')
        if not restroom:
            box(d['name'] + '_surround', (2.2, 0.02, WALL_HEIGHT),
                at(c, n, t, 0.005, 0, WALL_HEIGHT / 2), col, accent, rot)
        fw, fh = DOOR_WIDTH + 0.1, DOOR_HEIGHT + 0.05
        box(d['name'] + '_frame', (fw, 0.06, fh), at(c, n, t, 0.02, 0, fh / 2), col,
            frame, rot)
        box(d['name'] + '_panel', (DOOR_WIDTH, 0.04, DOOR_HEIGHT),
            at(c, n, t, 0.04, 0, DOOR_HEIGHT / 2), col, navy if restroom else maple, rot)
        if not restroom:
            box(d['name'] + '_window', (0.22, 0.012, 1.8), at(c, n, t, 0.06, 0.14, 1.4),
                col, frame, rot)
            box(d['name'] + '_glass', (0.17, 0.014, 1.73), at(c, n, t, 0.062, 0.14, 1.4),
                col, glass, rot)
        if d['label']:
            # Restroom signs: beside the door toward the back of their indent (+y).
            along = (0.78 if t.y > 0 else -0.78) if restroom else 0.85
            px, py, _ = at(c, n, t, 0.02, along, 0)
            box(d['name'] + '_sign', (0.30, 0.02, 0.18), (px, py, 1.5), col, sign, rot)
            bpy.ops.object.text_add(location=(px + n.x * 0.012, py + n.y * 0.012, 1.5))
            txt = bpy.context.object
            txt.name = d['name'] + '_label'
            txt.data.body = d['label']
            txt.data.size = 0.09 if len(d['label']) <= 4 else 0.06
            txt.data.align_x, txt.data.align_y = 'CENTER', 'CENTER'
            txt.rotation_euler = (math.pi / 2, 0, d['facing'] - math.pi / 2 + math.pi)
            link(txt, col, text_mat)


def run_along(name, p0, p1, offset, z, size, col, mat):
    """A box along the segment p0->p1, shifted sideways by offset; size = (width, height)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    mid = ((p0[0] + p1[0]) / 2 + nx * offset, (p0[1] + p1[1]) / 2 + ny * offset, z)
    return box(name, (length, size[0], size[1]), mid, col, mat, math.atan2(dy, dx))


def pipe_along(name, p0, p1, offset, z, radius, col, mat):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    mid = ((p0[0] + p1[0]) / 2 + nx * offset, (p0[1] + p1[1]) / 2 + ny * offset, z)
    return cylinder(name, radius, length, mid, col, mat,
                    rotation=(0, math.pi / 2, math.atan2(dy, dx)), vertices=16)


def build_ceiling(scene_data, col, bounds):
    """Ceilings as in the walkthrough video: the halls have an open ceiling painted black
    with grey ducts and pipes and one linear LED strip hanging along the hall; the north
    hall's east end has the services in color (teal duct, orange cable tray, red pipe); the
    Stair 1 lobby and the learning zones have white drywall/acoustic ceilings with downlights.
    Area lights on a grid (prepare_scene.py) do the actual lighting."""
    x0, x1, y0, y1 = bounds
    bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2,
                                                       CEILING_HEIGHT))
    ceil = bpy.context.object
    ceil.name = 'Ceiling'
    ceil.scale = (x1 - x0, y1 - y0, 1)
    ceil.rotation_euler.x = math.pi  # face down
    link(ceil, col, material('OpenCeiling', (0.012, 0.012, 0.013), roughness=0.85))

    duct = material('Duct', (0.05, 0.05, 0.055), roughness=0.5, metallic=0.4)
    teal = material('TealDuct', srgb(40, 150, 160), roughness=0.45)
    orange = material('CableTray', srgb(235, 105, 30), roughness=0.5)
    red = material('SprinklerPipe', srgb(170, 30, 35), roughness=0.4)
    led = material('LedStrip', (1, 1, 1), emission=(1.0, 0.97, 0.92), strength=25.0)
    housing = material('LedHousing', (0.03, 0.03, 0.03), roughness=0.4, metallic=0.5)
    for name, (p0, p1) in HALLS.items():
        segments = [(p0, p1)]
        if name == 'north':  # grey to the west, colored to the east
            segments = [(p0, (COLORED_SERVICES_X, p0[1])), ((COLORED_SERVICES_X, p0[1]), p1)]
        for k, (a, b) in enumerate(segments):
            colored = name == 'north' and k == 1
            if colored:
                run_along(f'Duct_{name}{k}', a, b, -0.55, 3.08, (0.75, 0.42), col, teal)
                run_along(f'Tray_{name}{k}', a, b, 0.75, 3.02, (0.30, 0.06), col, orange)
                pipe_along(f'Pipe_{name}{k}', a, b, 0.35, 3.18, 0.05, col, red)
            else:
                pipe_along(f'Duct_{name}{k}', a, b, -0.55, 3.10, 0.2, col, duct)
                pipe_along(f'Pipe_{name}{k}', a, b, 0.6, 3.15, 0.06, col, duct)
                pipe_along(f'Pipe2_{name}{k}', a, b, 0.8, 3.15, 0.04, col, duct)
        run_along(f'LedHousing_{name}', p0, p1, 0.15, LED_HEIGHT + 0.03, (0.07, 0.05), col,
                  housing)
        run_along(f'Led_{name}', p0, p1, 0.15, LED_HEIGHT, (0.05, 0.012), col, led)

    # White ceilings (a box from the soffit up to the open ceiling, so no gap shows).
    white = material('WhiteCeiling', srgb(232, 230, 224), roughness=0.9)
    downlight = material('Downlight', (1, 1, 1), emission=(1.0, 0.97, 0.92), strength=12.0)
    areas = {'stair_lobby': STAIR_LOBBY}
    for name, (a, b, c, d) in scene_data.get('keepout', {}).items():
        if name.startswith('learning_zone'):
            areas[name] = (a, c, b, d)
    for name, (a, c, b, d) in areas.items():
        h = CEILING_HEIGHT + 0.01 - SOFFIT_HEIGHT
        box(f'Soffit_{name}', (c - a, d - b, h), ((a + c) / 2, (b + d) / 2, SOFFIT_HEIGHT + h / 2),
            col, white)
        pitch = 1.5
        nx, ny = max(int((c - a) / pitch), 1), max(int((d - b) / pitch), 1)
        for i in range(nx):
            for j in range(ny):
                x = a + (i + 0.5) * (c - a) / nx
                y = b + (j + 0.5) * (d - b) / ny
                cylinder(f'Downlight_{name}_{i}_{j}', 0.07, 0.01, (x, y, SOFFIT_HEIGHT - 0.004),
                         col, downlight, vertices=16)

    for k, (x, y) in enumerate(scene_data['lights']):
        light = bpy.data.lights.new(f'Light{k}', 'AREA')
        light.shape, light.size, light.size_y = 'RECTANGLE', 0.6, 1.2
        light.energy = LIGHT_ENERGY_WHITE if any(a <= x <= c and b <= y <= d
                                                 for a, c, b, d in areas.values()) \
            else LIGHT_ENERGY
        light.color = (1.0, 0.96, 0.90)
        obj = bpy.data.objects.new(f'Light{k}', light)
        obj.location = (x, y, LED_HEIGHT - 0.02)
        col.objects.link(obj)


# ---------------------------------------------------------------- furniture
def build_furniture(items, col):
    """Furniture from furniture.yaml (placed by prepare_scene.py), after the photos.

    Each item is built in a local frame: u along its width, v out of its front (away from
    the wall for wall items), from its footprint center; z up from the floor."""
    if not items:
        return
    maple = material('FurnMaple', srgb(205, 160, 105), roughness=0.45)
    maple_lit = material('CaseBack', srgb(215, 175, 120), roughness=0.5,
                         emission=srgb(255, 220, 170), strength=0.6)
    glass = material('ShelfGlass', (0.8, 0.9, 0.9), roughness=0.02, alpha=0.25)
    glass.surface_render_method = 'BLENDED'
    led = material('CaseLed', (1, 1, 1), emission=(1.0, 0.93, 0.80), strength=8.0)
    exhibit = material('Exhibit', (0.25, 0.25, 0.27), roughness=0.4, metallic=0.6)
    navy = material('NavyFabric', srgb(30, 38, 70), roughness=0.9)
    dark = material('DarkMetal', (0.02, 0.02, 0.02), roughness=0.4, metallic=0.6)
    steel = material('FountainSteel', (0.7, 0.7, 0.72), roughness=0.25, metallic=1.0)
    lime = material('Lime', srgb(185, 220, 40), roughness=0.5)
    bin_black = material('BinBlack', (0.02, 0.018, 0.016), roughness=0.6)
    bin_green = material('BinLabel', srgb(20, 120, 60), roughness=0.5)
    bin_blue = material('BinBlue', srgb(20, 80, 170), roughness=0.5)
    white = material('TableTop', srgb(235, 235, 230), roughness=0.4)
    chair = material('Chair', srgb(150, 152, 158), roughness=0.5, metallic=0.3)
    tv = material('TvScreen', (0.02, 0.03, 0.05), roughness=0.1,
                  emission=(0.25, 0.35, 0.6), strength=0.8)

    for k, it in enumerate(items):
        cx, cy = it['center']
        f = it['facing']
        v = Vector((math.cos(f), math.sin(f), 0))
        u = Vector((-v.y, v.x, 0))
        rot = f - math.pi / 2           # box x axis along u
        w, dep = it['width'], it['depth']
        name = f"{it['kind']}{k}"

        def part(label, size, du, dv, z, mat, r=rot):
            return box(f'{name}_{label}', size, (cx + u.x * du + v.x * dv,
                                                  cy + u.y * du + v.y * dv, z), col, mat, r)

        def puck(label, radius, height, du, dv, z, mat):
            return cylinder(f'{name}_{label}', radius, height,
                            (cx + u.x * du + v.x * dv, cy + u.y * du + v.y * dv, z), col, mat,
                            vertices=20)

        back = -dep / 2                 # the wall side, for wall items
        kind = it['kind']
        if kind == 'display_case':
            part('back', (0.9, 0.01, 1.75), 0, back + 0.005, 1.37, maple_lit)
            for side in (-1, 1):
                part(f'side{side}', (0.1, dep, 2.25), side * 0.5, 0, 1.125, maple)
                part(f'led{side}', (0.015, 0.01, 1.7), side * 0.44, back + 0.03, 1.37, led)
            part('top', (1.1, dep, 0.12), 0, 0, 2.19, maple)
            part('base', (1.1, dep + 0.02, 0.5), 0, 0.01, 0.25, maple)
            for j, z in enumerate((0.95, 1.35, 1.75)):
                part(f'shelf{j}', (0.9, 0.05, 0.01), 0, back + 0.03, z, glass)
                part(f'item{j}', (0.18, 0.04, 0.16 + 0.05 * j), -0.2 + 0.2 * j, back + 0.03,
                     z + 0.09, exhibit)
            part('front', (0.9, 0.006, 1.68), 0, dep / 2 - 0.003, 1.37, glass)
        elif kind == 'bench_niche':
            part('back', (w - 0.2, 0.02, 1.9), 0, back + 0.01, 1.2, navy)
            for side in (-1, 1):
                part(f'side{side}', (0.1, dep, 2.3), side * (w / 2 - 0.05), 0, 1.15, maple)
            part('top', (w, dep, 0.12), 0, 0, 2.24, maple)
            part('seat', (w - 0.2, dep - 0.02, 0.42), 0, -0.01, 0.21, maple)
            part('cushion', (w - 0.24, dep - 0.08, 0.06), 0, 0.0, 0.45, navy)
        elif kind == 'fountain':
            for side, z in ((-1, 0.95), (1, 0.8)):
                part(f'bowl{side}', (0.45, dep, 0.22), side * 0.3, 0, z, steel)
        elif kind == 'mosaic_counter':
            mosaic = textured(f'Mosaic{k}', 'mosaic.jpg', w - 0.2, roughness=0.5, tile_z=1.9,
                              centered=True)
            part('mosaic', (w - 0.2, 0.02, 1.9), 0, back + 0.01, 1.25, mosaic)
            for side in (-1, 1):
                part(f'side{side}', (0.1, 0.45, 2.4), side * (w / 2 - 0.05), back + 0.225, 1.2,
                     maple)
            part('top', (w, 0.45, 0.12), 0, back + 0.225, 2.26, maple)
            part('counter', (w - 0.2, 0.4, 0.05), 0, back + 0.2, 1.05, maple)
            n_stools = max(int((w - 0.4) / 0.8), 1)
            for j in range(n_stools):
                du = -(w - 0.4) / 2 + (j + 0.5) * (w - 0.4) / n_stools
                puck(f'stool{j}', 0.17, 0.05, du, back + 0.6, 0.76, maple)
                puck(f'stoolleg{j}', 0.03, 0.74, du, back + 0.6, 0.37, dark)
        elif kind == 'accent_panel':
            part('frame', (w, dep, 2.5), 0, 0, 1.3, maple)
            navy_panel = textured(f'NavyPanel{k}', 'navy_panel.jpg', w - 0.2, roughness=0.9,
                                  tile_z=2.3, centered=True)
            part('panel', (w - 0.2, dep + 0.01, 2.3), 0, 0.005, 1.3, navy_panel)
        elif kind == 'lime_column':
            part('column', (w, dep, WALL_HEIGHT), 0, 0, WALL_HEIGHT / 2, lime)
        elif kind in ('couch', 'armchair'):
            part('base', (w, dep, 0.42), 0, 0, 0.23, navy)
            part('back', (w, 0.2, 0.42), 0, -dep / 2 + 0.1, 0.63, navy)
            for side in (-1, 1):
                part(f'arm{side}', (0.15, dep, 0.24), side * (w / 2 - 0.075), 0, 0.56, navy)
            part('legs', (w - 0.1, dep - 0.1, 0.03), 0, 0, 0.015, dark)
        elif kind == 'bin_black':
            part('body', (w, dep, 0.9), 0, 0, 0.45, bin_black)
            part('label', (0.16, 0.01, 0.16), 0, dep / 2 + 0.002, 0.65, bin_green)
            part('opening', (w - 0.1, 0.01, 0.08), 0, dep / 2 + 0.002, 0.82, dark)
        elif kind == 'bin_blue':
            part('body', (w, dep, 0.8), 0, 0, 0.4, bin_blue)
        elif kind == 'table':
            puck('top', 0.48, 0.03, 0, 0, 0.74, white)
            puck('stem', 0.04, 0.72, 0, 0, 0.37, dark)
            for j in range(4):
                a = j * math.pi / 2 + 0.3
                du, dv = 0.8 * math.cos(a), 0.8 * math.sin(a)
                facing = math.atan2(-dv * v.y - du * u.y, -dv * v.x - du * u.x)
                part(f'seat{j}', (0.45, 0.45, 0.05), du, dv, 0.46, chair, facing - math.pi / 2)
                bx = du + 0.22 * math.cos(a)
                by = dv + 0.22 * math.sin(a)
                part(f'chairback{j}', (0.45, 0.04, 0.42), bx, by, 0.7, chair,
                     facing - math.pi / 2)
                part(f'chairleg{j}', (0.04, 0.04, 0.44), du, dv, 0.22, dark)
        else:
            print(f'warning: unknown furniture kind {kind}', file=sys.stderr)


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


def build_person(i, col):
    """One walking person facing +x: (root, hips, shoulders) for build_people to animate.

    Ellipsoid limbs, rounded torso, neck, hair, hands and shoes; colors and height
    vary per person. The old cylinder-and-ball figure read poorly on camera.
    """
    shirt = material(f'Shirt{i}', PERSON_COLORS[i % len(PERSON_COLORS)], roughness=0.75)
    pants = material(f'Pants{i}', PANTS_COLORS[i % len(PANTS_COLORS)], roughness=0.85)
    skin = material(f'Skin{i}', SKIN_COLORS[(i * 3) % len(SKIN_COLORS)], roughness=0.55)
    hair = material(f'Hair{i}', HAIR_COLORS[(i * 2) % len(HAIR_COLORS)], roughness=0.7)
    shoe = material('Shoe', (0.05, 0.05, 0.06), roughness=0.5)
    root = empty(f'Person{i}', col)
    body = empty(f'Body{i}', col, root)
    body.scale = (PERSON_HEIGHTS[i % len(PERSON_HEIGHTS)],) * 3
    ellipsoid(f'Pelvis{i}', (0.11, 0.17, 0.10), (0, 0, 0.92), col, pants, body)
    ellipsoid(f'Torso{i}', (0.12, 0.19, 0.30), (0, 0, 1.22), col, shirt, body)
    ellipsoid(f'Shoulders{i}', (0.11, 0.22, 0.08), (0, 0, 1.43), col, shirt, body)
    neck = cylinder(f'Neck{i}', 0.045, 0.12, (0, 0, 1.52), col, skin, vertices=12)
    neck.parent = body
    ellipsoid(f'Head{i}', (0.095, 0.085, 0.115), (0.005, 0, 1.66), col, skin, body)
    ellipsoid(f'Hair{i}', (0.10, 0.092, 0.085), (-0.012, 0, 1.70), col, hair, body)
    hips, shoulders = [], []
    for side in (-1, 1):
        hip = empty(f'Hip{i}{side}', col, body, (0, side * 0.085, 0.9))
        ellipsoid(f'Thigh{i}{side}', (0.075, 0.075, 0.25), (0, 0, -0.22), col, pants, hip)
        ellipsoid(f'Shin{i}{side}', (0.058, 0.058, 0.24), (0, 0, -0.62), col, pants, hip)
        ellipsoid(f'Shoe{i}{side}', (0.13, 0.055, 0.045), (0.045, 0, -0.86), col, shoe, hip)
        hips.append(hip)
        shoulder = empty(f'Shoulder{i}{side}', col, body, (0, side * 0.215, 1.42))
        ellipsoid(f'UpperArm{i}{side}', (0.05, 0.05, 0.17), (0, side * 0.015, -0.15), col,
                  shirt, shoulder)
        ellipsoid(f'Forearm{i}{side}', (0.04, 0.04, 0.16), (0.02, side * 0.02, -0.44), col,
                  skin, shoulder)
        ellipsoid(f'Hand{i}{side}', (0.045, 0.035, 0.055), (0.025, side * 0.02, -0.62), col,
                  skin, shoulder)
        shoulders.append(shoulder)
    return root, hips, shoulders


def build_people(run, col, frames):
    peds = [f['pedestrians'] for f in run['frames']]
    n = len(peds[0])
    for i in range(n):
        root, legs, arms = build_person(i, col)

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
        # Arms swing opposite their side's leg, a bit less.
        keyframes(arms[0], 'rotation_euler', 1, frames, [-0.6 * s for s in swing])
        keyframes(arms[1], 'rotation_euler', 1, frames, [0.6 * s for s in swing])


def build_overlay(run, col, frames):
    """Goal ring and beacon (in the hall, in front of the goal's door), subgoal, trail."""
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

# Walk-through of the whole floor (--tour), roughly the route of the reference video:
# Elevator 1 / Stair 1 lobby, the south hall to 205 and back, up the west hall, along
# the north hall to 221. ('go', (x, y)) walks there; ('look', degrees, seconds) stands
# and looks that way (0 = east, 90 = north).
TOUR = [('go', (12.0, 12.0)), ('look', 180, 2.5),               # Elevator 1, 201
        ('go', (11.0, 15.5)), ('look', 180, 3.0),               # Stair 1 lobby
        ('go', (12.6, 12.3)), ('go', (34.0, 11.9)), ('look', 90, 3.0),  # Learning Zone 2
        ('go', (48.8, 11.9)), ('look', 180, 1.0),               # 205, turn around
        ('go', (14.05, 12.6)), ('go', (14.05, 35.0)),
        ('look', 15, 3.0),                                      # into LZ3, past its partition
        ('go', (14.05, 39.0)), ('look', 180, 3.0),              # mosaic
        ('go', (14.05, 59.2)), ('go', (16.6, 59.5)), ('look', 145, 3.0),  # 226 + goal
        ('go', (30.0, 59.5)), ('look', -90, 3.0),               # Learning Zone 4
        ('go', (43.0, 59.6)), ('look', -90, 2.5),               # Elevator 2
        ('go', (49.6, 59.8)), ('look', 0, 2.0)]                 # 221
TOUR_SPEED = 2.0          # m/s
TOUR_EYE, TOUR_TARGET = 1.6, 1.35  # camera and look-at heights (m)


def moving_average(values, window):
    half = window // 2
    return [sum(values[max(0, i - half):i + half + 1]) /
            len(values[max(0, i - half):i + half + 1]) for i in range(len(values))]


def tour_path():
    """Per-frame camera (x, y) and heading for TOUR, smoothed through the corners."""
    xs, ys, hs = [], [], []
    x, y, h = TOUR[0][1][0], TOUR[0][1][1], 0.0
    for step in TOUR:
        if step[0] == 'go':
            tx, ty = step[1]
            dist = math.hypot(tx - x, ty - y)
            if dist > 1e-6:
                h = math.atan2(ty - y, tx - x)
            n = max(1, round(dist / TOUR_SPEED * FPS))
            for k in range(1, n + 1):
                xs.append(x + (tx - x) * k / n)
                ys.append(y + (ty - y) * k / n)
                hs.append(h)
            x, y = tx, ty
        else:
            h = math.radians(step[1])
            for _ in range(round(step[2] * FPS)):
                xs.append(x)
                ys.append(y)
                hs.append(h)
    hs = unwrap(hs)
    return (moving_average(xs, FPS // 2), moving_average(ys, FPS // 2),
            moving_average(hs, int(FPS * 1.2)))


def build_tour_camera(col):
    xs, ys, hs = tour_path()
    frames = list(range(1, len(xs) + 1))
    target = empty('TourTarget', col)
    cam = bpy.data.objects.new('TourCam', bpy.data.cameras.new('TourCam'))
    cam.data.lens = 18
    col.objects.link(cam)
    track = cam.constraints.new('TRACK_TO')
    track.target = target
    track.track_axis, track.up_axis = 'TRACK_NEGATIVE_Z', 'UP_Y'
    keyframes(cam, 'location', 0, frames, xs)
    keyframes(cam, 'location', 1, frames, ys)
    keyframes(cam, 'location', 2, frames, [TOUR_EYE] * len(xs))
    keyframes(target, 'location', 0, frames, [x + 4 * math.cos(h) for x, h in zip(xs, hs)])
    keyframes(target, 'location', 1, frames, [y + 4 * math.sin(h) for y, h in zip(ys, hs)])
    keyframes(target, 'location', 2, frames, [TOUR_TARGET] * len(xs))
    return cam, len(xs)


def build_cameras(scene_data, col, frames, bounds):
    target = empty('CameraTarget', col)
    cam_data = bpy.data.cameras.new('ChaseCam')
    cam_data.lens = 20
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


def build_shot_cameras(scene, shots, col, frames, chase):
    """Cut-away cameras (prepare_scene.plan_shots), switched in by timeline markers:
    chase -> shot camera at a shot's first step -> chase after its last."""
    out = []
    for n, shot in enumerate(shots):
        k0, k1 = shot['start'], shot['end']
        target = empty(f'ShotTarget{n}', col)
        cam = bpy.data.objects.new(f'ShotCam{n}', bpy.data.cameras.new(f'ShotCam{n}'))
        cam.data.lens = SHOT_LENS
        col.objects.link(cam)
        cam.location = shot['camera']
        track = cam.constraints.new('TRACK_TO')
        track.target = target
        track.track_axis, track.up_axis = 'TRACK_NEGATIVE_Z', 'UP_Y'
        for k in range(3):
            keyframes(target, 'location', k, frames[k0:k1 + 1], [p[k] for p in shot['target']])
        first, last = round(frames[k0]), round(frames[k1])
        scene.timeline_markers.new(f'shot{n}', frame=first).camera = cam
        scene.timeline_markers.new(f'chase{n}', frame=last + 1).camera = chase
        out.append((cam, first, last))
    if out:
        scene.timeline_markers.new('chase', frame=1).camera = chase
    return out


def switch_keys(idblock, data_path, keys):
    """Constant (stepped) keys {frame: value} on a scalar property."""
    frames = sorted(keys)
    keyframes(idblock, data_path, 0, frames, [keys[f] for f in frames])
    fc = fcurve(idblock, data_path, 0)
    fc.keyframe_points.foreach_set('interpolation', [0] * len(frames))  # CONSTANT
    fc.update()


def add_camera_fill(camera):
    """Soft shadowless light riding with the camera.

    Ceiling lights are meters apart, so people walking right by the camera stood
    between them and EEVEE (no bounce light) drew them flat and washed out.
    """
    data = bpy.data.lights.new('CameraFill', 'AREA')
    data.shape, data.size = 'DISK', 1.5
    data.energy = CAMERA_FILL_ENERGY
    data.use_shadow = False
    fill = bpy.data.objects.new('CameraFill', data)
    camera.users_collection[0].objects.link(fill)
    fill.parent = camera
    return data


def setup_render(scene, n_frames):
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 16
    # The default 512 MB pool overflowed ('Shadow buffer full') on most frames,
    # which washed out people near the camera.
    scene.eevee.shadow_pool_size = '1024'
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = int(math.ceil(n_frames + HOLD_SECONDS * FPS))
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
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
    parser.add_argument('--tour', action='store_true',
                        help='walk-through of the whole floor (TOUR) instead of the run; '
                             'hides the robot, pedestrians and trail, keeps the goal marker')
    parser.add_argument('--percent', type=int, default=100, help='resolution percentage')
    parser.add_argument('--frames-dir', help='render the whole animation as PNGs here')
    parser.add_argument('--video', help='render the whole animation to this .mp4 (H.264)')
    parser.add_argument('--look', action='append', default=[], metavar='X,Y,Z,TX,TY,TZ',
                        help='also render a still (frame 1) from X,Y,Z looking at TX,TY,TZ '
                             '(layout frame); repeatable, written as look_N.png')
    args = parser.parse_args(argv)

    global TEXTURES
    TEXTURES = Path(args.scene).resolve().parent / 'textures'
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
    build_furniture(data.get('furniture', []), collection('Furniture'))
    build_overlay(run, collection('Overlay'), frames)
    chase, top = build_cameras(data, collection('Cameras'), frames, bounds)
    setup_render(scene, frames[-1])
    scene.camera = chase if args.camera == 'chase' else top
    if args.tour:
        scene.camera, scene.frame_end = build_tour_camera(collection('Cameras'))
        bpy.data.collections['Robot'].hide_render = True
        bpy.data.collections['People'].hide_render = True
        for name in ('Trail', 'Subgoal'):
            bpy.data.objects[name].hide_render = True
    ceiling.hide_render = args.camera == 'top'  # look down into the floor from above
    chase_fill = add_camera_fill(scene.camera)
    if args.camera == 'chase' and not args.tour and data.get('shots'):
        chase_keys = {1: CAMERA_FILL_ENERGY}
        shots = build_shot_cameras(scene, data['shots'], collection('Cameras'), frames, chase)
        for cam, first, last in shots:
            # One fill light on at a time: the inactive ones would light the hall.
            switch_keys(add_camera_fill(cam), 'energy',
                        {1: 0.0, first: CAMERA_FILL_ENERGY, last + 1: 0.0})
            chase_keys.update({first: 0.0, last + 1: CAMERA_FILL_ENERGY})
        switch_keys(chase_fill, 'energy', chase_keys)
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
    for i, spec in enumerate(args.look):
        x, y, z, tx, ty, tz = (float(v) for v in spec.split(','))
        cam = bpy.data.objects.new(f'LookCam{i}', bpy.data.cameras.new(f'LookCam{i}'))
        cam.data.lens = 20
        scene.collection.objects.link(cam)
        cam.location = (x, y, z)
        cam.rotation_euler = (Vector((tx, ty, tz)) - Vector((x, y, z))).to_track_quat(
            '-Z', 'Y').to_euler()
        scene.camera = cam
        scene.frame_set(1)
        scene.render.filepath = str(out_dir / f'look_{i}.png')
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
