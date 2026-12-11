import os
import json
import math
import random
import numpy as np
import bpy
import bmesh
import mathutils
from mathutils import Vector, Matrix

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
KIT = os.path.join(GAMEMAP, "solara_terrain_kit")
EXTRACTED = os.path.join(GAMEMAP, "extracted_assets")
POLYHAVEN = os.path.join(GAMEMAP, "polyhaven_cc0")
SCRATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build_previews")
os.makedirs(SCRATCH, exist_ok=True)
SCENE_BLEND = os.path.join(GAMEMAP, "solara_terrain_scene.blend")


def px_to_world(px, py):
    return ((px / 2047.0 - 0.5) * 600.0, (0.5 - py / 2047.0) * 600.0)


class TerrainSampler:
    def __init__(self, hm_path):
        self.hm = np.load(hm_path)
        self.H, self.W = self.hm.shape

    def z_at(self, wx, wy):
        u = np.clip(wx / 600.0 + 0.5, 0.0, 1.0)
        v = np.clip(0.5 - wy / 600.0, 0.0, 1.0)
        fx = u * (self.W - 1)
        fy = v * (self.H - 1)
        x0 = min(self.W - 2, max(0, int(math.floor(fx))))
        y0 = min(self.H - 2, max(0, int(math.floor(fy))))
        dx, dy = fx - x0, fy - y0
        z = (self.hm[y0, x0] * (1 - dx) * (1 - dy) +
             self.hm[y0, x0 + 1] * dx * (1 - dy) +
             self.hm[y0 + 1, x0] * (1 - dx) * dy +
             self.hm[y0 + 1, x0 + 1] * dx * dy)
        return float(z)

    def footprint_z(self, wx, wy, hw, hd):
        pts = [(wx, wy), (wx - hw, wy - hd), (wx + hw, wy - hd), (wx + hw, wy + hd), (wx - hw, wy + hd)]
        zs = [self.z_at(x, y) for x, y in pts]
        return min(zs), max(zs), sum(zs) / len(zs)


def load_image(path, colorspace="sRGB"):
    for img in bpy.data.images:
        if os.path.normcase(os.path.abspath(img.filepath)) == os.path.normcase(os.path.abspath(path)):
            img.colorspace_settings.name = colorspace
            return img
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def make_simple_mat(name, color, rough=0.65, metallic=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def make_textured_arch_mat(name, diff_path, rough_path, scale=0.4, val_mul=1.0, tint=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    diff = nt.nodes.new("ShaderNodeTexImage")
    diff.image = load_image(diff_path, "sRGB")
    diff.projection = "BOX"
    diff.projection_blend = 0.2
    nt.links.new(mp.outputs["Vector"], diff.inputs["Vector"])

    col_sock = diff.outputs["Color"]
    if abs(val_mul - 1.0) > 1e-3:
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Value"].default_value = val_mul
        nt.links.new(col_sock, hsv.inputs["Color"])
        col_sock = hsv.outputs["Color"]

    if tint is not None:
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = "MULTIPLY"
        mx.inputs["Factor"].default_value = 1.0
        in_a = next(s for s in mx.inputs if s.name == "A" and s.type == "RGBA")
        in_b = next(s for s in mx.inputs if s.name == "B" and s.type == "RGBA")
        res = next(s for s in mx.outputs if s.name == "Result" and s.type == "RGBA")
        nt.links.new(col_sock, in_a)
        in_b.default_value = (*tint, 1.0)
        col_sock = res

    rough = nt.nodes.new("ShaderNodeTexImage")
    rough.image = load_image(rough_path, "Non-Color")
    rough.projection = "BOX"
    rough.projection_blend = 0.2
    nt.links.new(mp.outputs["Vector"], rough.inputs["Vector"])

    nt.links.new(col_sock, bsdf.inputs["Base Color"])
    nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def make_glass_facade_mat():
    mat = bpy.data.materials.new("Arch_Glass_Facade")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Architectural curtain-wall glass with clean horizontal floor slab spandrels & window mullions
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 3.8
    brick.inputs["Brick Width"].default_value = 0.45
    brick.inputs["Row Height"].default_value = 0.28
    brick.inputs["Mortar Size"].default_value = 0.045
    brick.inputs["Color1"].default_value = (0.04, 0.09, 0.14, 1.0)
    brick.inputs["Color2"].default_value = (0.09, 0.16, 0.22, 1.0)
    brick.inputs["Mortar"].default_value = (0.45, 0.47, 0.49, 1.0)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])

    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["IOR"].default_value = 1.52
    bsdf.inputs["Specular IOR Level"].default_value = 0.80
    bsdf.inputs["Metallic"].default_value = 0.25
    return mat


def make_window_concrete_mat(name, base_col=(0.68, 0.65, 0.60)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 3.6
    brick.inputs["Brick Width"].default_value = 0.45
    brick.inputs["Row Height"].default_value = 0.32
    brick.inputs["Mortar Size"].default_value = 0.08
    brick.inputs["Color1"].default_value = (0.06, 0.09, 0.13, 1.0)
    brick.inputs["Color2"].default_value = (0.12, 0.15, 0.18, 1.0)
    brick.inputs["Mortar"].default_value = (*base_col, 1.0)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])

    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    # Glass is glossy, concrete spandrels are matte (using Mortar Fac!)
    mix_r = nt.nodes.new("ShaderNodeMix")
    mix_r.data_type = "FLOAT"
    in_a = next(s for s in mix_r.inputs if s.name == "A" and s.type == "VALUE")
    in_b = next(s for s in mix_r.inputs if s.name == "B" and s.type == "VALUE")
    out_r = next(s for s in mix_r.outputs if s.name == "Result" and s.type == "VALUE")
    nt.links.new(brick.outputs["Fac"], mix_r.inputs["Factor"])
    in_a.default_value = 0.12
    in_b.default_value = 0.82
    nt.links.new(out_r, bsdf.inputs["Roughness"])
    return mat


def make_materials():
    conc_dir = os.path.join(POLYHAVEN, "concrete_floor_02", "textures")
    pav_dir = os.path.join(POLYHAVEN, "concrete_pavement", "textures")
    asp_dir = os.path.join(EXTRACTED, "clean_asphalt_4k", "textures")
    bark_dir = os.path.join(EXTRACTED, "dead_tree_trunk_02_4k", "textures")

    mats = {
        "concrete": make_textured_arch_mat("Arch_Concrete", os.path.join(conc_dir, "concrete_floor_02_diff_2k.jpg"), os.path.join(conc_dir, "concrete_floor_02_rough_2k.jpg"), scale=0.45, val_mul=1.02),
        "concrete_warm": make_textured_arch_mat("Arch_Concrete_Warm", os.path.join(pav_dir, "concrete_pavement_diff_2k.jpg"), os.path.join(pav_dir, "concrete_pavement_rough_2k.exr"), scale=0.45, tint=(0.95, 0.90, 0.82)),
        "concrete_dark": make_textured_arch_mat("Arch_Concrete_Dark", os.path.join(conc_dir, "concrete_floor_02_diff_2k.jpg"), os.path.join(conc_dir, "concrete_floor_02_rough_2k.jpg"), scale=0.45, val_mul=0.62),
        "asphalt": make_textured_arch_mat("Arch_Asphalt", os.path.join(asp_dir, "clean_asphalt_diff_4k.jpg"), os.path.join(asp_dir, "clean_asphalt_rough_4k.exr"), scale=0.65, val_mul=0.62),
        "wood_pier": make_textured_arch_mat("Arch_Wood_Pier", os.path.join(bark_dir, "dead_tree_trunk_02_diff_4k.jpg"), os.path.join(bark_dir, "dead_tree_trunk_02_rough_4k.exr"), scale=0.8, val_mul=0.72, tint=(0.82, 0.68, 0.50)),
        "glass": make_glass_facade_mat(),
        "win_limestone": make_window_concrete_mat("Arch_Win_Limestone", (0.76, 0.72, 0.65)),
        "win_brick": make_window_concrete_mat("Arch_Win_Brick", (0.56, 0.36, 0.28)),
        "win_slate": make_window_concrete_mat("Arch_Win_Slate", (0.42, 0.45, 0.48)),
        "steel": make_simple_mat("Arch_Steel", (0.22, 0.24, 0.26), rough=0.36, metallic=0.82),
        "crane_orange": make_simple_mat("Arch_Crane_Orange", (0.72, 0.16, 0.04), rough=0.42, metallic=0.35),
        "obs_white": make_simple_mat("Arch_Obs_White", (0.88, 0.89, 0.90), rough=0.28, metallic=0.18, coat=0.25),
        "roof_terra": make_simple_mat("Arch_Roof_Terra", (0.44, 0.16, 0.08), rough=0.68),
        "roof_slate": make_simple_mat("Arch_Roof_Slate", (0.14, 0.15, 0.17), rough=0.72),
        "stucco_cream": make_simple_mat("Arch_Stucco_Cream", (0.78, 0.72, 0.62), rough=0.78),
        "stucco_tan": make_simple_mat("Arch_Stucco_Tan", (0.68, 0.58, 0.46), rough=0.78),
        "paint_white": make_simple_mat("Arch_Paint_White", (0.90, 0.90, 0.88), rough=0.55),
        "boat_hull": make_simple_mat("Arch_Boat_White", (0.90, 0.92, 0.94), rough=0.18, coat=0.45),
        "ship_hull": make_simple_mat("Arch_Ship_Hull", (0.10, 0.12, 0.14), rough=0.48, metallic=0.25),
        "ship_red": make_simple_mat("Arch_Ship_Red", (0.42, 0.07, 0.05), rough=0.52),
        "containers": [
            make_simple_mat("Arch_Cont_Red", (0.52, 0.10, 0.07), rough=0.52, metallic=0.35),
            make_simple_mat("Arch_Cont_Blue", (0.08, 0.20, 0.42), rough=0.52, metallic=0.35),
            make_simple_mat("Arch_Cont_Green", (0.10, 0.30, 0.16), rough=0.52, metallic=0.35),
            make_simple_mat("Arch_Cont_Orange", (0.68, 0.26, 0.05), rough=0.52, metallic=0.35),
            make_simple_mat("Arch_Cont_Grey", (0.42, 0.44, 0.46), rough=0.52, metallic=0.35),
        ],
    }
    return mats


def bm_add_box(bm, center, size, rot_z=0.0, mat_idx=0):
    sx, sy, sz = size
    m = Matrix.Translation(center) @ Matrix.Rotation(rot_z, 4, "Z") @ Matrix.Diagonal((sx, sy, sz, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat_idx
    return res["verts"]


def bm_add_cylinder(bm, p0, p1, r0, r1, segs=12, mat_idx=0):
    v0 = Vector(p0)
    v1 = Vector(p1)
    dv = v1 - v0
    L = dv.length
    if L < 1e-4:
        return
    mid = (v0 + v1) * 0.5
    quat = dv.normalized().to_track_quat("Z", "Y")
    m = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
    res = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r0, radius2=r1, depth=L, matrix=m)
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True


def bm_add_pitched_house(bm, cx, cy, z_base, w, d, wall_h, roof_h, rot_z, wall_mat_idx, roof_mat_idx):
    # Main wall box
    bm_add_box(bm, (cx, cy, z_base + wall_h * 0.5), (w, d, wall_h), rot_z=rot_z, mat_idx=wall_mat_idx)
    # Gable roof along longest axis
    if w >= d:
        lw, ld = w + 0.14, d + 0.16
        rz = rot_z
    else:
        lw, ld = d + 0.14, w + 0.16
        rz = rot_z + math.pi * 0.5
    m = Matrix.Translation((cx, cy, z_base + wall_h)) @ Matrix.Rotation(rz, 4, "Z")
    pts_local = [
        Vector((-lw * 0.5, -ld * 0.5, 0.0)), Vector((lw * 0.5, -ld * 0.5, 0.0)),
        Vector((lw * 0.5, ld * 0.5, 0.0)), Vector((-lw * 0.5, ld * 0.5, 0.0)),
        Vector((-lw * 0.42, 0.0, roof_h)), Vector((lw * 0.42, 0.0, roof_h)),
    ]
    vs = [bm.verts.new(m @ p) for p in pts_local]
    faces = [
        (vs[0], vs[1], vs[5], vs[4]),
        (vs[2], vs[3], vs[4], vs[5]),
        (vs[3], vs[0], vs[4]),
        (vs[1], vs[2], vs[5]),
        (vs[3], vs[2], vs[1], vs[0]),
    ]
    for fc in faces:
        f = bm.faces.new(fc)
        f.material_index = roof_mat_idx


def link_bm_obj(name, bm, mat_list, coll):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    for m in mat_list:
        obj.data.materials.append(m)
    coll.objects.link(obj)
    return obj


# ----------------------------------------------------------------------
# 1. BRIDGES
# ----------------------------------------------------------------------
def build_bridges(structures, sampler, mats, coll):
    bm = bmesh.new()
    # Materials: 0=concrete, 1=asphalt, 2=steel, 3=paint_white
    mat_list = [mats["concrete"], mats["asphalt"], mats["steel"], mats["paint_white"]]

    for b in structures["bridges"]:
        p0 = Vector((b["p0"][0], b["p0"][1], 0.0))
        p1 = Vector((b["p1"][0], b["p1"][1], 0.0))
        z0 = max(b["z0"], 2.4) if b["type"] != "cable_stayed" else 5.6
        z1 = max(b["z1"], 2.4) if b["type"] != "cable_stayed" else 5.4
        if b["name"] == "Bridge_Mid_River":
            z0, z1 = max(b["z0"], 11.0), max(b["z1"], 5.2)

        span_xy = (p1 - p0)
        L = span_xy.length
        tang = span_xy.normalized()
        side = Vector((-tang.y, tang.x, 0.0))
        yaw = math.atan2(tang.y, tang.x)

        width = 3.2 if b["type"] in ("cable_stayed", "arch_highway", "girder_highway", "viaduct") else (2.4 if b["type"] == "overpass" else 1.5)
        arch_rise = 1.1 if b["type"] in ("cable_stayed", "arch_highway") else 0.55
        n_segs = 18

        def deck_pt(t):
            xy = p0.lerp(p1, t)
            z = z0 * (1 - t) + z1 * t + arch_rise * 4.0 * t * (1.0 - t)
            return Vector((xy.x, xy.y, z))

        # Extrude deck + road + curbs + guardrails along segments
        for i in range(n_segs):
            t0 = i / n_segs
            t1 = (i + 1) / n_segs
            c0 = deck_pt(t0)
            c1 = deck_pt(t1)
            mid = (c0 + c1) * 0.5
            seg_v = c1 - c0
            seg_len = seg_v.length
            pitch = -math.atan2(seg_v.z, math.hypot(seg_v.x, seg_v.y))
            rot_m = Matrix.Translation(mid) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y")

            # Concrete box girder deck
            m_deck = rot_m @ Matrix.Diagonal((seg_len * 1.03, width, 0.48, 1.0))
            for v in bmesh.ops.create_cube(bm, size=1.0, matrix=m_deck)["verts"]:
                for f in v.link_faces: f.material_index = 0
            # Asphalt carriageway
            m_asp = rot_m @ Matrix.Translation((0, 0, 0.26)) @ Matrix.Diagonal((seg_len * 1.03, width * 0.78, 0.06, 1.0))
            for v in bmesh.ops.create_cube(bm, size=1.0, matrix=m_asp)["verts"]:
                for f in v.link_faces: f.material_index = 1
            # Side barriers
            for sgn in (-1, 1):
                m_rail = rot_m @ Matrix.Translation((0, sgn * width * 0.45, 0.42)) @ Matrix.Diagonal((seg_len * 1.03, 0.18, 0.34, 1.0))
                for v in bmesh.ops.create_cube(bm, size=1.0, matrix=m_rail)["verts"]:
                    for f in v.link_faces: f.material_index = 0

        # Abutment blocks at t=0 and t=1 reaching into ground
        for t_end in (0.0, 1.0):
            pe = deck_pt(t_end)
            bm_add_box(bm, (pe.x, pe.y, pe.z - 2.5), (1.8, width * 1.15, 5.0), rot_z=yaw, mat_idx=0)

        # Piers down to seabed/riverbed
        if b["type"] == "cable_stayed":
            for t_tw in (0.30, 0.70):
                pt = deck_pt(t_tw)
                # Pier base below water
                bm_add_box(bm, (pt.x, pt.y, pt.z * 0.5 - 1.2), (1.4, width * 1.1, pt.z + 2.5), rot_z=yaw, mat_idx=0)
                # Twin H-frame pylons rising 11.5m above deck
                top_z = pt.z + 11.5
                for sgn in (-1, 1):
                    leg_xy = pt + side * (sgn * width * 0.48)
                    bm_add_box(bm, (leg_xy.x, leg_xy.y, (pt.z + top_z) * 0.5), (0.65, 0.55, 11.5), rot_z=yaw, mat_idx=0)
                # Crossbeams
                for cz in (pt.z + 5.8, top_z - 0.7):
                    bm_add_box(bm, (pt.x, pt.y, cz), (0.55, width * 1.02, 0.65), rot_z=yaw, mat_idx=0)
                # Fan stay cables on both sides!
                for dc in (-0.22, -0.16, -0.10, -0.05, 0.05, 0.10, 0.16, 0.22):
                    tc = max(0.03, min(0.97, t_tw + dc))
                    pa = deck_pt(tc)
                    for sgn in (-1, 1):
                        anchor = pa + side * (sgn * width * 0.46) + Vector((0, 0, 0.4))
                        tower_top = pt + side * (sgn * width * 0.48) + Vector((0, 0, 10.6 - abs(dc) * 8.0))
                        bm_add_cylinder(bm, tower_top, anchor, 0.03, 0.03, segs=5, mat_idx=2)
        else:
            n_piers = max(2, int(L / 10.0))
            for k in range(1, n_piers):
                tp = k / n_piers
                pp = deck_pt(tp)
                gz = sampler.z_at(pp.x, pp.y)
                bot = min(gz - 1.5, -1.5)
                h = pp.z - bot
                for sgn in (-0.30, 0.30):
                    px_y = pp + side * (sgn * width)
                    bm_add_box(bm, (px_y.x, px_y.y, bot + h * 0.5), (0.65, 0.65, h), rot_z=yaw, mat_idx=0)

        if b["type"] == "truss_service":
            for i in range(0, 10):
                t0, t1 = i / 10.0, (i + 1) / 10.0
                c0, c1 = deck_pt(t0), deck_pt(t1)
                for sgn in (-1, 1):
                    b0 = c0 + side * (sgn * width * 0.45) + Vector((0, 0, 0.3))
                    b1 = c1 + side * (sgn * width * 0.45) + Vector((0, 0, 0.3))
                    t0_p = b0 + Vector((0, 0, 1.1))
                    t1_p = b1 + Vector((0, 0, 1.1))
                    bm_add_cylinder(bm, b0, t0_p, 0.05, 0.05, segs=5, mat_idx=2)
                    bm_add_cylinder(bm, t0_p, t1_p, 0.05, 0.05, segs=5, mat_idx=2)
                    bm_add_cylinder(bm, b0, t1_p, 0.04, 0.04, segs=5, mat_idx=2)

    return link_bm_obj("Solara_Bridges", bm, mat_list, coll)


# ----------------------------------------------------------------------
# 2. HYDROELECTRIC DAM
# ----------------------------------------------------------------------
def build_hydro_dam(sampler, mats, coll):
    bm = bmesh.new()
    mat_list = [mats["concrete"], mats["concrete_dark"], mats["asphalt"], mats["steel"], mats["glass"]]

    # Curved arch dam points from px (595,622) -> (685,562) -> (785,568)
    arc_px = [(592, 622), (620, 592), (655, 570), (695, 560), (740, 560), (788, 568)]
    arc_w = [Vector((*px_to_world(x, y), 19.6)) for x, y in arc_px]

    # Sample curved arch smoothly across 20 segments
    def eval_arc(t):
        f = t * (len(arc_w) - 1)
        i = min(len(arc_w) - 2, int(f))
        return arc_w[i].lerp(arc_w[i + 1], f - i)

    n_seg = 22
    crest_z = 19.6
    base_z = 7.5
    for i in range(n_seg):
        t0, t1 = i / n_seg, (i + 1) / n_seg
        p0, p1 = eval_arc(t0), eval_arc(t1)
        mid = (p0 + p1) * 0.5
        tang = (p1 - p0).normalized()
        yaw = math.atan2(tang.y, tang.x)
        seg_l = (p1 - p0).length * 1.06

        # Tapered concrete dam wall (thicker at bottom, downstream batter)
        for layer_k, (lz0, lz1, thick, off_ds) in enumerate([
            (base_z, 12.0, 5.2, -1.6),
            (12.0, 16.0, 3.6, -0.9),
            (16.0, crest_z, 2.2, -0.2),
        ]):
            dn = Vector((tang.y, -tang.x, 0.0))  # downstream normal (south-east)
            c = Vector((mid.x, mid.y, (lz0 + lz1) * 0.5)) + dn * off_ds
            bm_add_box(bm, c, (seg_l, thick, lz1 - lz0), rot_z=yaw, mat_idx=0)

        # Crest asphalt roadway + parapets
        bm_add_box(bm, (mid.x, mid.y, crest_z + 0.08), (seg_l, 1.5, 0.16), rot_z=yaw, mat_idx=2)
        for sgn in (-0.95, 0.95):
            dn = Vector((tang.y, -tang.x, 0.0))
            cp = Vector((mid.x, mid.y, crest_z + 0.25)) + dn * sgn
            bm_add_box(bm, cp, (seg_l, 0.22, 0.5), rot_z=yaw, mat_idx=0)

        # Buttress piers near central spillway
        if 6 <= i <= 15 and i % 2 == 0:
            dn = Vector((tang.y, -tang.x, 0.0))
            cp = Vector((mid.x, mid.y, (base_z + crest_z) * 0.5)) + dn * -1.8
            bm_add_box(bm, cp, (0.65, 4.2, crest_z - base_z + 0.4), rot_z=yaw, mat_idx=1)

    # Powerhouse building at dam tailrace px (702, 656)
    ph_x, ph_y = px_to_world(702, 656)
    bm_add_box(bm, (ph_x, ph_y, 11.2), (10.5, 5.2, 4.2), rot_z=math.radians(22), mat_idx=0)
    bm_add_box(bm, (ph_x, ph_y, 13.45), (10.8, 5.5, 0.35), rot_z=math.radians(22), mat_idx=1)
    bm_add_box(bm, (ph_x, ph_y, 11.8), (8.2, 5.3, 1.2), rot_z=math.radians(22), mat_idx=4)

    return link_bm_obj("Solara_Hydro_Dam", bm, mat_list, coll)


# ----------------------------------------------------------------------
# 3. MOUNT SOLARA SUMMIT OBSERVATORY
# ----------------------------------------------------------------------
def build_observatory(sampler, mats, coll):
    bm = bmesh.new()
    mat_list = [mats["obs_white"], mats["concrete"], mats["glass"], mats["steel"]]

    def add_dome(px, py, radius, rot_deg):
        wx, wy = px_to_world(px, py)
        z = sampler.z_at(wx, wy)
        # Concrete pad + cylindrical drum
        bm_add_cylinder(bm, (wx, wy, z - 0.8), (wx, wy, z + 0.5), radius * 1.28, radius * 1.25, segs=24, mat_idx=1)
        drum_h = radius * 0.72
        bm_add_cylinder(bm, (wx, wy, z + 0.5), (wx, wy, z + 0.5 + drum_h), radius, radius, segs=24, mat_idx=0)
        # Hemisphere dome
        m = Matrix.Translation((wx, wy, z + 0.5 + drum_h)) @ Matrix.Rotation(math.radians(rot_deg), 4, "Z")
        res = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=radius, matrix=m)
        for v in res["verts"]:
            if v.co.z < z + 0.45 + drum_h:
                v.co.z = z + 0.45 + drum_h
            for f in v.link_faces:
                f.material_index = 0
                f.smooth = True
        # Dark telescope slit band
        slit_c = Vector((wx, wy, z + 0.5 + drum_h + radius * 0.45)) + Vector((math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg)), 0)) * (radius * 0.48)
        bm_add_box(bm, slit_c, (radius * 0.9, radius * 0.26, radius * 0.85), rot_z=math.radians(rot_deg), mat_idx=2)

    add_dome(1235, 588, 4.4, -35)   # Main large observatory dome
    add_dome(1175, 528, 2.2, 120)   # West auxiliary dome
    add_dome(1292, 622, 2.4, -80)   # East auxiliary dome
    add_dome(1316, 650, 1.2, 40)    # Mini dome

    # Attached control wing & service building
    cx, cy = px_to_world(1268, 604)
    cz = sampler.z_at(cx, cy)
    bm_add_box(bm, (cx, cy, cz + 1.2), (10.5, 4.4, 3.0), rot_z=math.radians(-26), mat_idx=1)
    bm_add_box(bm, (cx, cy, cz + 1.6), (9.8, 4.55, 0.9), rot_z=math.radians(-26), mat_idx=2)

    sx, sy = px_to_world(1206, 558)
    sz = sampler.z_at(sx, sy)
    bm_add_box(bm, (sx, sy, sz + 0.8), (4.0, 2.8, 2.0), rot_z=math.radians(20), mat_idx=0)

    # Radio comms mast at east ridge
    rx, ry = px_to_world(1355, 575)
    rz = sampler.z_at(rx, ry)
    bm_add_cylinder(bm, (rx, ry, rz - 0.5), (rx, ry, rz + 7.5), 0.35, 0.08, segs=6, mat_idx=3)

    return link_bm_obj("Solara_Observatory", bm, mat_list, coll)


# ----------------------------------------------------------------------
# 4. NW CANYON AIRSTRIP
# ----------------------------------------------------------------------
def build_airstrip(sampler, mats, coll):
    bm = bmesh.new()
    mat_list = [mats["asphalt"], mats["paint_white"], mats["steel"], mats["concrete"], mats["glass"]]

    p0 = Vector((*px_to_world(338, 780), 21.85))
    p1 = Vector((*px_to_world(602, 962), 21.85))
    mid = (p0 + p1) * 0.5
    L = (p1 - p0).length
    yaw = math.atan2(p1.y - p0.y, p1.x - p0.x)
    tang = (p1 - p0).normalized()
    side = Vector((-tang.y, tang.x, 0.0))

    # Main runway asphalt deck
    bm_add_box(bm, (mid.x, mid.y, 21.83), (L, 7.6, 0.14), rot_z=yaw, mat_idx=0)
    # Parallel taxiway SW
    tax_mid = mid - side * 7.2
    bm_add_box(bm, (tax_mid.x, tax_mid.y, 21.82), (L * 0.82, 2.6, 0.14), rot_z=yaw, mat_idx=0)
    # Taxiway connectors
    for t_c in (0.14, 0.50, 0.86):
        cp = p0.lerp(p1, t_c) - side * 3.6
        bm_add_box(bm, (cp.x, cp.y, 21.82), (2.4, 7.2, 0.14), rot_z=yaw, mat_idx=0)

    # Crisp white centerline dashes + threshold piano bars
    n_dashes = 22
    for k in range(2, n_dashes - 2):
        dp = p0.lerp(p1, k / (n_dashes - 1))
        bm_add_box(bm, (dp.x, dp.y, 21.91), (2.2, 0.24, 0.02), rot_z=yaw, mat_idx=1)
    for t_end in (0.03, 0.97):
        tp = p0.lerp(p1, t_end)
        for sb in (-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4):
            bp = tp + side * sb
            bm_add_box(bm, (bp.x, bp.y, 21.91), (3.4, 0.35, 0.02), rot_z=yaw, mat_idx=1)

    # Hangars, Control Tower & Fuel Tanks (neatly clear of runway centerline!)
    for hpx, hpy, hw, hd, hh in [(404, 924, 9.2, 5.8, 3.1), (432, 944, 5.0, 3.8, 2.2), (496, 844, 7.6, 4.6, 2.5)]:
        hx, hy = px_to_world(hpx, hpy)
        hz = sampler.z_at(hx, hy)
        bm_add_box(bm, (hx, hy, hz + hh * 0.5 - 0.2), (hw, hd, hh + 0.4), rot_z=yaw, mat_idx=2)
        bm_add_box(bm, (hx, hy, hz + hh + 0.1), (hw + 0.2, hd + 0.2, 0.25), rot_z=yaw, mat_idx=3)

    # ATC Control Tower clear on NE apron at (468, 836)
    tx, ty = px_to_world(468, 836)
    tz = sampler.z_at(tx, ty)
    bm_add_box(bm, (tx, ty, tz + 2.4), (1.8, 1.8, 5.2), rot_z=yaw, mat_idx=3)
    bm_add_box(bm, (tx, ty, tz + 5.4), (2.5, 2.5, 1.2), rot_z=yaw, mat_idx=4)
    bm_add_box(bm, (tx, ty, tz + 6.1), (2.7, 2.7, 0.25), rot_z=yaw, mat_idx=3)

    # Fuel tanks at (386, 892)
    fx, fy = px_to_world(386, 892)
    fz = sampler.z_at(fx, fy)
    for k in (-1.0, 0.0, 1.0):
        tpos = Vector((fx, fy, fz + 0.7)) + side * (k * 1.1)
        bm_add_cylinder(bm, tpos - tang * 1.3, tpos + tang * 1.3, 0.45, 0.45, segs=12, mat_idx=1)

    return link_bm_obj("Solara_Airstrip", bm, mat_list, coll)


# ----------------------------------------------------------------------
# 5. FULL SE CITY, PORT TERMINAL, SHIPS, CRANES, MARINA & COASTAL VILLAS
# ----------------------------------------------------------------------
def build_city_and_port(structures, sampler, mats, coll):
    rng = random.Random(2026)

    # --- A. SE DOWNTOWN MID-RISE / HIGH-RISE BUILDINGS ---
    bm_dt = bmesh.new()
    # 0=concrete, 1=concrete_warm, 2=win_limestone, 3=glass, 4=roof_slate, 5=win_brick, 6=win_slate
    dt_mats = [mats["concrete"], mats["concrete_warm"], mats["win_limestone"], mats["glass"], mats["roof_slate"], mats["win_brick"], mats["win_slate"]]
    dt_center = Vector((73.0, -145.0))

    for blk in structures["downtown_blocks"]:
        wx, wy = blk["wx"], blk["wy"]
        w, d = max(2.0, blk["w"] * 0.88), max(2.0, blk["d"] * 0.88)
        rz = -math.radians(blk["angle_deg"])
        z_min, _, _ = sampler.footprint_z(wx, wy, w * 0.45, d * 0.45)
        # Skip any block overlapping harbor water!
        if z_min < 1.35:
            continue

        # Subdivide large downtown blocks into 1-3 distinct towers/mid-rises with varied heights & facades!
        n_split = 2 if max(w, d) > 5.2 else 1
        ux = Vector((math.cos(rz), math.sin(rz)))
        uy = Vector((-math.sin(rz), math.cos(rz)))
        for si in range(n_split):
            if n_split == 1:
                bx, by, bw, bd = wx, wy, w, d
            else:
                if w >= d:
                    off = (si - 0.5) * (w * 0.48)
                    bx, by = wx + ux.x * off, wy + ux.y * off
                    bw, bd = w * 0.44, d * rng.uniform(0.82, 0.96)
                else:
                    off = (si - 0.5) * (d * 0.48)
                    bx, by = wx + uy.x * off, wy + uy.y * off
                    bw, bd = w * rng.uniform(0.82, 0.96), d * 0.44

            zb_min, zb_max, _ = sampler.footprint_z(bx, by, bw * 0.42, bd * 0.42)
            if zb_min < 2.2 or (zb_max - zb_min) > 4.2:
                continue
            z_base = zb_min - 0.35

            dist_c = (Vector((bx, by)) - dt_center).length
            center_factor = max(0.20, 1.0 - dist_c / 80.0)
            podium_h = rng.uniform(1.1, 2.0)
            tower_h = rng.uniform(1.8, 7.2) * (0.50 + 0.85 * center_factor)

            podium_m = rng.choice([0, 1])
            facade_m = rng.choice([2, 3, 5, 6])
            bm_add_box(bm_dt, (bx, by, z_base + podium_h * 0.5), (bw, bd, podium_h), rot_z=rz, mat_idx=podium_m)

            tw, td = bw * rng.uniform(0.68, 0.84), bd * rng.uniform(0.68, 0.84)
            tz0 = z_base + podium_h
            bm_add_box(bm_dt, (bx, by, tz0 + tower_h * 0.5), (tw, td, tower_h), rot_z=rz, mat_idx=facade_m)

            # Stepped upper crown for taller towers
            top_z = tz0 + tower_h
            if tower_h > 4.2:
                crown_h = tower_h * rng.uniform(0.22, 0.35)
                cw, cd = tw * 0.74, td * 0.74
                bm_add_box(bm_dt, (bx, by, top_z + crown_h * 0.5), (cw, cd, crown_h), rot_z=rz, mat_idx=facade_m)
                bm_add_box(bm_dt, (bx, by, top_z + crown_h + 0.08), (cw * 1.04, cd * 1.04, 0.16), rot_z=rz, mat_idx=4)
                bm_add_box(bm_dt, (bx, by, top_z + crown_h + 0.36), (cw * 0.42, cd * 0.42, 0.45), rot_z=rz, mat_idx=podium_m)
            else:
                bm_add_box(bm_dt, (bx, by, top_z + 0.08), (tw * 1.03, td * 1.03, 0.16), rot_z=rz, mat_idx=4)
                bm_add_box(bm_dt, (bx, by, top_z + 0.32), (tw * 0.38, td * 0.38, 0.38), rot_z=rz, mat_idx=podium_m)

    link_bm_obj("Solara_City_Downtown", bm_dt, dt_mats, coll)

    # --- B. SE SUBURBAN BLOCKS & COASTAL VILLAS ---
    bm_sub = bmesh.new()
    # 0=stucco_cream, 1=stucco_tan, 2=concrete_warm, 3=roof_terra, 4=roof_slate
    sub_mats = [mats["stucco_cream"], mats["stucco_tan"], mats["concrete_warm"], mats["roof_terra"], mats["roof_slate"]]

    def populate_houses_in_block(wx, wy, w, d, rz):
        nx = max(1, min(4, int(round(w / 2.2))))
        ny = max(1, min(4, int(round(d / 2.2))))
        ux = Vector((math.cos(rz), math.sin(rz)))
        uy = Vector((-math.sin(rz), math.cos(rz)))
        cell_w = w / nx
        cell_d = d / ny
        for ix in range(nx):
            for iy in range(ny):
                if nx * ny > 2 and rng.random() < 0.14:
                    continue
                ox = (ix + 0.5 - nx * 0.5) * cell_w + rng.uniform(-0.15, 0.15)
                oy = (iy + 0.5 - ny * 0.5) * cell_d + rng.uniform(-0.15, 0.15)
                hx = wx + ux.x * ox + uy.x * oy
                hy = wy + ux.y * ox + uy.y * oy
                hw = max(1.0, min(2.4, cell_w * rng.uniform(0.62, 0.80)))
                hd = max(1.0, min(2.2, cell_d * rng.uniform(0.62, 0.80)))
                z_min, _, _ = sampler.footprint_z(hx, hy, hw * 0.5, hd * 0.5)
                if z_min < 1.2:
                    continue
                wh = rng.uniform(0.95, 1.85)
                rh = rng.uniform(0.45, 0.80)
                bm_add_pitched_house(bm_sub, hx, hy, z_min - 0.35, hw, hd, wh, rh, rz + rng.uniform(-0.08, 0.08), rng.choice([0, 1, 2]), rng.choice([3, 4]))

    for blk in structures["suburban_blocks"]:
        populate_houses_in_block(blk["wx"], blk["wy"], blk["w"] * 0.9, blk["d"] * 0.9, -math.radians(blk["angle_deg"]))

    for h in structures["coastal_houses"]:
        z_min, _, _ = sampler.footprint_z(h["wx"], h["wy"], h["w"] * 0.5, h["d"] * 0.5)
        if z_min < 0.8:
            continue
        bm_add_pitched_house(
            bm_sub, h["wx"], h["wy"], z_min - 0.35,
            min(2.6, h["w"]), min(2.4, h["d"]),
            rng.uniform(0.9, 1.5), rng.uniform(0.45, 0.72),
            -math.radians(h["angle_deg"]), rng.choice([0, 1]), 3
        )

    link_bm_obj("Solara_City_Residential", bm_sub, sub_mats, coll)

    # --- C. PORT WAREHOUSES, CONTAINERS, GANTRY CRANES & CARGO SHIPS ---
    bm_port = bmesh.new()
    # 0=concrete, 1=steel, 2=crane_orange, 3=ship_hull, 4=ship_red, 5=paint_white, 6..10=containers
    port_mats = [mats["concrete"], mats["steel"], mats["crane_orange"], mats["ship_hull"], mats["ship_red"], mats["paint_white"]] + mats["containers"]

    # Port Warehouses (SE port + NE coast warehouse)
    warehouses = [
        (1324, 1812, 12.0, 5.5, 2.8, 0.0),
        (1536, 1848, 8.5, 5.0, 2.6, 0.0),
        (1666, 1748, 12.5, 5.2, 2.8, 41.0),
        (1736, 1686, 11.5, 4.8, 2.6, 41.0),
        (1608, 344, 7.5, 4.5, 2.4, -25.0),
    ]
    for px, py, ww, wd, wh, ang_deg in warehouses:
        wx, wy = px_to_world(px, py)
        z_min, _, _ = sampler.footprint_z(wx, wy, ww * 0.4, wd * 0.4)
        bm_add_box(bm_port, (wx, wy, z_min + wh * 0.5 - 0.2), (ww, wd, wh + 0.4), rot_z=math.radians(ang_deg), mat_idx=0)
        bm_add_box(bm_port, (wx, wy, z_min + wh + 0.1), (ww + 0.2, wd + 0.2, 0.22), rot_z=math.radians(ang_deg), mat_idx=1)

    # Stacked Cargo Container Yards (South Port + Diagonal Pier)
    def add_container_yard(c_px, c_py, nx, ny, ang_deg):
        cx, cy = px_to_world(c_px, c_py)
        rz = math.radians(ang_deg)
        ux, uy = Vector((math.cos(rz), math.sin(rz))), Vector((-math.sin(rz), math.cos(rz)))
        for ix in range(nx):
            for iy in range(ny):
                if rng.random() < 0.12:
                    continue
                ox = (ix - (nx - 1) * 0.5) * 1.65
                oy = (iy - (ny - 1) * 0.5) * 0.65
                px_w = cx + ux.x * ox + uy.x * oy
                py_w = cy + ux.y * ox + uy.y * oy
                stacks = rng.randint(1, 3)
                for iz in range(stacks):
                    bm_add_box(bm_port, (px_w, py_w, 2.4 + (iz + 0.5) * 0.42), (1.35, 0.45, 0.40), rot_z=rz, mat_idx=rng.randint(6, 10))

    add_container_yard(1445, 1815, 11, 8, 0.0)
    add_container_yard(1690, 1785, 8, 6, 41.0)

    # 6 Tall Port Gantry Cranes (seated squarely on concrete port apron)
    cranes = [
        (1348, 1852, -90.0),
        (1450, 1868, -90.0),
        (1488, 1868, -90.0),
        (1692, 1790, -49.0),
        (1724, 1762, -49.0),
        (1790, 1692, -49.0),
    ]
    for cpx, cpy, ang_deg in cranes:
        cx, cy = px_to_world(cpx, cpy)
        rz = math.radians(ang_deg)
        ux = Vector((math.cos(rz), math.sin(rz), 0.0))  # boom points out over water
        uy = Vector((-math.sin(rz), math.cos(rz), 0.0))
        z0 = 2.4
        h_crane = 8.2
        # 4 portal legs
        for lx in (-1.2, 1.2):
            for ly in (-1.1, 1.1):
                lp = Vector((cx, cy, z0)) + ux * lx + uy * ly
                bm_add_box(bm_port, (lp.x, lp.y, z0 + h_crane * 0.5), (0.28, 0.28, h_crane), rot_z=rz, mat_idx=2)
        # Main horizontal boom cantilevered out over ship
        boom_c = Vector((cx, cy, z0 + h_crane * 0.72)) + ux * 2.2
        bm_add_box(bm_port, (boom_c.x, boom_c.y, boom_c.z), (9.5, 2.4, 0.45), rot_z=rz, mat_idx=2)
        # Upper apex A-frame & stays
        top_c = Vector((cx, cy, z0 + h_crane + 0.6))
        bm_add_box(bm_port, (top_c.x, top_c.y, top_c.z), (1.8, 2.2, 0.45), rot_z=rz, mat_idx=2)
        bm_add_cylinder(bm_port, top_c + uy * 0.9, boom_c + ux * 4.2 + uy * 0.9, 0.06, 0.06, segs=5, mat_idx=1)
        bm_add_cylinder(bm_port, top_c - uy * 0.9, boom_c + ux * 4.2 - uy * 0.9, 0.06, 0.06, segs=5, mat_idx=1)

    # 2 Large Container Ships moored at Z = 0.35m water
    def add_container_ship(spx, spy, length, width, ang_deg):
        sx, sy = px_to_world(spx, spy)
        rz = math.radians(ang_deg)
        ux = Vector((math.cos(rz), math.sin(rz), 0.0))
        uy = Vector((-math.sin(rz), math.cos(rz), 0.0))
        # Red lower hull + dark upper hull + pointed bow
        bm_add_box(bm_port, (sx, sy, 0.45), (length * 0.82, width, 1.4), rot_z=rz, mat_idx=4)
        bm_add_box(bm_port, (sx, sy, 1.55), (length * 0.82, width * 1.02, 1.1), rot_z=rz, mat_idx=3)
        bow = Vector((sx, sy, 1.25)) + ux * (length * 0.46)
        bm_add_cylinder(bm_port, bow - ux * 1.8, bow + ux * 2.4, width * 0.5, 0.15, segs=6, mat_idx=3)
        # White aft bridge superstructure
        stern = Vector((sx, sy, 2.1)) - ux * (length * 0.34)
        bm_add_box(bm_port, (stern.x, stern.y, 3.4), (3.6, width * 0.88, 2.8), rot_z=rz, mat_idx=5)
        bm_add_box(bm_port, (stern.x, stern.y, 4.9), (2.2, width * 1.06, 0.7), rot_z=rz, mat_idx=5)
        # Containers on ship deck!
        for ix in range(8):
            for iy in range(4):
                for iz in range(2):
                    cp = Vector((sx, sy, 2.35 + iz * 0.44)) + ux * ((ix - 2.8) * 2.3) + uy * ((iy - 1.5) * 0.82)
                    bm_add_box(bm_port, cp, (1.8, 0.65, 0.42), rot_z=rz, mat_idx=rng.randint(6, 10))

    add_container_ship(1452, 1898, 34.0, 4.6, 0.0)
    add_container_ship(1736, 1806, 29.0, 4.3, 41.0)

    link_bm_obj("Solara_Port_Terminal", bm_port, port_mats, coll)

    # --- D. MARINA FLOATING PIERS & MOORED YACHTS ---
    bm_mar = bmesh.new()
    mar_mats = [mats["wood_pier"], mats["boat_hull"], mats["steel"], mats["ship_hull"]]

    piers = [
        # Main Marina cove walkways & fingers
        ((1272, 1435), (1325, 1425), 1.0, True),
        ((1330, 1522), (1388, 1562), 0.9, True),
        ((1315, 1558), (1375, 1600), 0.9, True),
        ((1316, 1622), (1316, 1682), 0.85, True),
        ((1356, 1622), (1356, 1682), 0.85, True),
        ((1395, 1646), (1448, 1646), 0.85, True),
        # East cove harbor piers & North cove pier
        ((1820, 1515), (1868, 1515), 0.8, True),
        ((1820, 1545), (1865, 1545), 0.8, True),
        ((1442, 232), (1410, 180), 0.9, False),
        ((998, 1642), (1035, 1622), 0.75, False),  # SW cove pier
    ]
    for p0_px, p1_px, pw, add_boats in piers:
        x0, y0 = px_to_world(*p0_px)
        x1, y1 = px_to_world(*p1_px)
        p0, p1 = Vector((x0, y0, 0.65)), Vector((x1, y1, 0.65))
        mid = (p0 + p1) * 0.5
        L = (p1 - p0).length
        yaw = math.atan2(p1.y - p0.y, p1.x - p0.x)
        tang = (p1 - p0).normalized()
        side = Vector((-tang.y, tang.x, 0.0))
        bm_add_box(bm_mar, mid, (L, pw, 0.22), rot_z=yaw, mat_idx=0)
        # Support pilings
        for k in range(4):
            pk = p0.lerp(p1, k / 3.0)
            for sgn in (-0.42, 0.42):
                pp = pk + side * (sgn * pw)
                bm_add_cylinder(bm_mar, (pp.x, pp.y, -1.5), (pp.x, pp.y, 0.95), 0.08, 0.08, segs=6, mat_idx=0)
        if add_boats:
            n_boats = max(2, int(L / 2.6))
            for k in range(n_boats):
                bp_base = p0.lerp(p1, (k + 0.5) / n_boats)
                for sgn in (-1, 1):
                    if rng.random() < 0.22:
                        continue
                    blen = rng.uniform(1.8, 3.0)
                    bwid = blen * 0.34
                    bpos = bp_base + side * (sgn * (pw * 0.5 + blen * 0.65))
                    byaw = yaw + math.pi * 0.5 + rng.uniform(-0.08, 0.08)
                    # Hull + cabin
                    bm_add_box(bm_mar, (bpos.x, bpos.y, 0.45), (blen, bwid, 0.42), rot_z=byaw, mat_idx=1)
                    bm_add_box(bm_mar, (bpos.x, bpos.y, 0.78), (blen * 0.52, bwid * 0.74, 0.38), rot_z=byaw, mat_idx=1)

    link_bm_obj("Solara_Marina_Boats", bm_mar, mar_mats, coll)


def main():
    bpy.ops.wm.open_mainfile(filepath=SCENE_BLEND)
    scene = bpy.context.scene

    # Remove old architecture collection if re-running
    old_coll = bpy.data.collections.get("Solara_Architecture")
    if old_coll:
        for o in list(old_coll.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old_coll)

    arch_coll = bpy.data.collections.new("Solara_Architecture")
    scene.collection.children.link(arch_coll)

    with open(os.path.join(KIT, "solara_structures.json"), "r", encoding="utf-8") as f:
        structures = json.load(f)

    sampler = TerrainSampler(os.path.join(KIT, "solara_heightmap_refined.npy"))
    mats = make_materials()

    build_bridges(structures, sampler, mats, arch_coll)
    build_hydro_dam(sampler, mats, arch_coll)
    build_observatory(sampler, mats, arch_coll)
    build_airstrip(sampler, mats, arch_coll)
    build_city_and_port(structures, sampler, mats, arch_coll)

    print("Architecture objects built:", [o.name for o in arch_coll.objects])

    cam_port = bpy.data.objects.get("Cam_Port_Terminal")
    if not cam_port:
        cd = bpy.data.cameras.new("Cam_Port_Terminal")
        cd.lens = 38.0
        cd.clip_start = 0.3
        cd.clip_end = 10000.0
        cam_port = bpy.data.objects.new("Cam_Port_Terminal", cd)
        scene.collection.objects.link(cam_port)
    cam_port.location = (230.0, -320.0, 52.0)
    cam_port.rotation_euler = (Vector((145.0, -215.0, 4.0)) - cam_port.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.wm.save_as_mainfile(filepath=SCENE_BLEND)
    print("SAVED ARCHITECTURE:", SCENE_BLEND)

    if "--no-render" not in os.sys.argv:
        scene.cycles.samples = 36
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        for cam_name, out_name in [
            ("Cam_Hero_SE", "stage3_hero.png"),
            ("Cam_Harbor_City", "stage3_harbor.png"),
            ("Cam_Canyon_Dam", "stage3_canyon.png"),
            ("Cam_Port_Terminal", "stage3_port.png"),
        ]:
            scene.camera = bpy.data.objects[cam_name]
            scene.render.filepath = os.path.join(SCRATCH, out_name)
            bpy.ops.render.render(write_still=True)
            print("RENDERED:", out_name)


if __name__ == "__main__":
    main()
