import os
import math
import random
import bpy
import mathutils
from mathutils import Vector

# Reuse our verified custom tree & twig builders cleanly
import sys
SCRATCH = os.path.dirname(os.path.abspath(__file__))
if SCRATCH not in sys.path:
    sys.path.insert(0, SCRATCH)
import test_custom_trees as tct

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
KIT = os.path.join(GAMEMAP, "solara_terrain_kit")
EXTRACTED = os.path.join(GAMEMAP, "extracted_assets")
TREE_TEX = os.path.join(GAMEMAP, "solara_custom_trees")
SCENE_BLEND = os.path.join(GAMEMAP, "solara_terrain_scene.blend")


def load_img_gn(path, colorspace="Non-Color", alpha_mode="STRAIGHT"):
    for img in bpy.data.images:
        if os.path.normcase(os.path.abspath(img.filepath)) == os.path.normcase(os.path.abspath(path)):
            img.colorspace_settings.name = colorspace
            img.alpha_mode = alpha_mode
            return img
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    img.alpha_mode = alpha_mode
    return img


def get_or_create_collection(name, parent=None, exclude=False):
    coll = bpy.data.collections.get(name)
    if not coll:
        coll = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(coll)
    if exclude:
        def find_lc(lc):
            if lc.collection == coll:
                return lc
            for c in lc.children:
                r = find_lc(c)
                if r:
                    return r
            return None
        lc = find_lc(bpy.context.view_layer.layer_collection)
        if lc:
            lc.exclude = True
    return coll


def append_objects_from_blend(blend_path, obj_names, target_coll):
    appended = []
    with bpy.data.libraries.load(blend_path, link=False) as (data_from, data_to):
        wanted = [n for n in obj_names if n in data_from.objects]
        missing = [n for n in obj_names if n not in data_from.objects]
        if missing:
            print("WARNING missing in", blend_path, missing)
        data_to.objects = wanted
    for obj in data_to.objects:
        if obj is not None:
            target_coll.objects.link(obj)
            # Clear parent/location so origin is clean at (0,0,0)
            obj.parent = None
            obj.location = (0.0, 0.0, 0.0)
            obj.rotation_euler = (0.0, 0.0, 0.0)
            appended.append(obj)
    return appended


def build_pine_dense(name, seed, height, bark_mat, leaf_mat):
    import bmesh
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    trunk_pts = []
    lean_x = rng.uniform(-0.12, 0.12)
    lean_y = rng.uniform(-0.12, 0.12)
    for i in range(10):
        t = i / 9.0
        z = t * height * 0.96 - 0.12
        wx = lean_x * t + math.sin(t * 4.2 + seed) * 0.035
        wy = lean_y * t + math.cos(t * 3.5 + seed) * 0.035
        trunk_pts.append(Vector((wx, wy, z)))
    tct.add_tapered_limb(bm, trunk_pts, height * 0.045, height * 0.006, segs=7, mat_idx=0)

    tiers = 13
    for ti in range(tiers):
        ft = ti / (tiers - 1)
        tz = height * (0.18 + 0.77 * ft)
        tx = lean_x * (tz / height) + math.sin((tz / height) * 4.2 + seed) * 0.035
        ty = lean_y * (tz / height) + math.cos((tz / height) * 3.5 + seed) * 0.035
        origin = Vector((tx, ty, tz))

        tier_len = height * (0.37 * (1.0 - 0.80 * (ft ** 1.1))) * rng.uniform(0.88, 1.12)
        n_boughs = max(4, int(round(7 - 3 * ft)))
        base_yaw = rng.uniform(0, 2 * math.pi)
        for bi in range(n_boughs):
            yaw = base_yaw + (2 * math.pi * bi / n_boughs) + rng.uniform(-0.25, 0.25)
            droop = -0.14 + 0.48 * ft + rng.uniform(-0.08, 0.08)
            dir_v = Vector((math.cos(yaw), math.sin(yaw), droop)).normalized()
            p_mid = origin + dir_v * (tier_len * 0.55) + Vector((0, 0, -0.04 * tier_len))
            p_end = origin + dir_v * tier_len + Vector((0, 0, 0.05 * tier_len))
            tct.add_tapered_limb(bm, [origin, p_mid, p_end], height * 0.011 * (1 - 0.5 * ft), height * 0.003, segs=4, mat_idx=0)

            # Start needle sprays close to trunk (0.12) so no bare stick gaps
            for frac, cnt in [(0.14, 2), (0.45, 2), (0.80, 3)]:
                sp_pos = origin + dir_v * (tier_len * frac)
                s_len = tier_len * (0.58 if frac < 0.6 else 0.48) + height * 0.08
                tct.add_crossed_sprays(bm, uv_layer, sp_pos, dir_v, s_len, s_len * 0.88, count=cnt, rng=rng, mat_idx=1)

    apex_base = trunk_pts[-2]
    for ai in range(5):
        ang = 2 * math.pi * ai / 5.0
        d = Vector((0.26 * math.cos(ang), 0.26 * math.sin(ang), 1.0)).normalized()
        tct.add_crossed_sprays(bm, uv_layer, apex_base, d, height * 0.22, height * 0.16, count=2, rng=rng, mat_idx=1)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(bark_mat)
    obj.data.materials.append(leaf_mat)
    return obj


def build_oak_domed(name, seed, height, crown_spread, bark_mat, leaf_mat):
    import bmesh
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    fork_z = height * rng.uniform(0.28, 0.36)
    trunk_pts = [
        Vector((0, 0, -0.12)),
        Vector((rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), fork_z * 0.5)),
        Vector((rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09), fork_z)),
    ]
    tct.add_tapered_limb(bm, trunk_pts, height * 0.072, height * 0.042, segs=7, mat_idx=0)
    fork_top = trunk_pts[-1]

    # 5 outer limbs + 2 higher central dome limbs
    limb_specs = []
    base_yaw = rng.uniform(0, 2 * math.pi)
    for li in range(5):
        limb_specs.append((base_yaw + 2 * math.pi * li / 5.0 + rng.uniform(-0.28, 0.28), rng.uniform(0.40, 0.72), rng.uniform(0.32, 0.44)))
    for li in range(2):
        limb_specs.append((base_yaw + math.pi * li + rng.uniform(-0.5, 0.5), rng.uniform(0.92, 1.22), rng.uniform(0.30, 0.40)))

    for yaw, elev, lfrac in limb_specs:
        limb_dir = Vector((math.cos(yaw) * math.cos(elev), math.sin(yaw) * math.cos(elev), math.sin(elev))).normalized()
        limb_len = height * lfrac
        p1 = fork_top + limb_dir * (limb_len * 0.5)
        p2 = fork_top + limb_dir * limb_len
        p2.x *= crown_spread
        p2.y *= crown_spread
        tct.add_tapered_limb(bm, [fork_top, p1, p2], height * 0.032, height * 0.010, segs=5, mat_idx=0)

        for si in range(3):
            syaw = yaw + rng.uniform(-0.95, 0.95)
            selev = rng.uniform(0.20, 0.90)
            sdir = Vector((math.cos(syaw) * math.cos(selev), math.sin(syaw) * math.cos(selev), math.sin(selev))).normalized()
            slen = height * rng.uniform(0.18, 0.30)
            sp = p2 + sdir * slen
            tct.add_tapered_limb(bm, [p2, sp], height * 0.011, height * 0.004, segs=4, mat_idx=0)

            lobe_r = height * rng.uniform(0.18, 0.26) * crown_spread
            for k in range(14):
                u = rng.uniform(-0.80, 1.0)
                th = rng.uniform(0, 2 * math.pi)
                rr = (rng.random() ** 0.45) * lobe_r
                s_xy = math.sqrt(max(0.0, 1.0 - u * u))
                off = Vector((rr * s_xy * math.cos(th), rr * s_xy * math.sin(th), rr * u * 0.78))
                out_d = (off + Vector((0, 0, lobe_r * 0.35))).normalized()
                sp_len = height * rng.uniform(0.20, 0.30)
                tct.add_crossed_sprays(bm, uv_layer, sp + off * 0.65, out_d, sp_len, sp_len * 0.92, count=2, rng=rng, mat_idx=1)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(bark_mat)
    obj.data.materials.append(leaf_mat)
    return obj


def build_cypress_tree(name, seed, height, bark_mat, leaf_mat):
    import bmesh
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    trunk_pts = [Vector((0, 0, -0.10)), Vector((0.02, -0.02, height * 0.5)), Vector((0.0, 0.0, height * 0.94))]
    tct.add_tapered_limb(bm, trunk_pts, height * 0.038, height * 0.006, segs=6, mat_idx=0)

    tiers = 15
    for ti in range(tiers):
        ft = ti / (tiers - 1)
        tz = height * (0.12 + 0.82 * ft)
        rad = height * (0.11 * math.sin(ft * math.pi * 0.92 + 0.25))
        n_sprays = max(4, int(round(7 - 2 * ft)))
        for bi in range(n_sprays):
            yaw = (2 * math.pi * bi / n_sprays) + ft * 1.4 + rng.uniform(-0.2, 0.2)
            dir_v = Vector((math.cos(yaw) * 0.45, math.sin(yaw) * 0.45, 0.90)).normalized()
            pos = Vector((math.cos(yaw) * rad * 0.35, math.sin(yaw) * rad * 0.35, tz))
            s_len = height * (0.20 * (1.0 - 0.45 * ft))
            tct.add_crossed_sprays(bm, uv_layer, pos, dir_v, s_len, s_len * 0.72, count=2, rng=rng, mat_idx=1)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(bark_mat)
    obj.data.materials.append(leaf_mat)
    return obj


def build_shrub_bush(name, seed, radius, bark_mat, leaf_mat):
    import bmesh
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for i in range(18):
        th = rng.uniform(0, 2 * math.pi)
        elev = rng.uniform(0.15, 1.15)
        d = Vector((math.cos(th) * math.cos(elev), math.sin(th) * math.cos(elev), math.sin(elev))).normalized()
        pos = Vector((d.x * radius * 0.25, d.y * radius * 0.25, -0.03 + d.z * radius * 0.2))
        s_len = radius * rng.uniform(0.75, 1.15)
        tct.add_crossed_sprays(bm, uv_layer, pos, d, s_len, s_len * 0.95, count=2, rng=rng, mat_idx=1)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(bark_mat)
    obj.data.materials.append(leaf_mat)
    return obj


def gn_math(nt, op, a=None, b=None, a_val=0.0, b_val=0.0, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    if a is not None:
        nt.links.new(a, n.inputs[0])
    else:
        n.inputs[0].default_value = a_val
    if b is not None:
        nt.links.new(b, n.inputs[1])
    else:
        n.inputs[1].default_value = b_val
    return n.outputs["Value"]


def gn_map_range(nt, val_sock, fmin, fmax, tmin, tmax, clamp=True):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.data_type = "FLOAT"
    n.clamp = clamp
    nt.links.new(val_sock, n.inputs["Value"])
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    return n.outputs["Result"]


def gn_image(nt, img, uv_sock):
    n = nt.nodes.new("GeometryNodeImageTexture")
    n.inputs["Image"].default_value = img
    n.interpolation = "Linear"
    n.extension = "EXTEND"
    nt.links.new(uv_sock, n.inputs["Vector"])
    return n.outputs["Color"], n.outputs["Alpha"]


def gn_random(nt, data_type, min_v, max_v, seed=0):
    n = nt.nodes.new("FunctionNodeRandomValue")
    n.data_type = data_type
    n.inputs["Seed"].default_value = seed
    sock_type = {"FLOAT": "VALUE", "INT": "INT", "FLOAT_VECTOR": "VECTOR"}[data_type]
    in_min = next(s for s in n.inputs if s.name == "Min" and s.type == sock_type)
    in_max = next(s for s in n.inputs if s.name == "Max" and s.type == sock_type)
    out_val = next(s for s in n.outputs if s.name == "Value" and s.type == sock_type)
    in_min.default_value = min_v
    in_max.default_value = max_v
    return out_val


def build_scatter_layer(nt, geom_in, coll, density_sock, dist_min, density_max, seed,
                        scale_min, scale_max, align_normal=0.0, z_sink=-0.03, pitch_jitter=0.08):
    dist = nt.nodes.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "POISSON"
    nt.links.new(geom_in, dist.inputs["Mesh"])
    dist.inputs["Distance Min"].default_value = dist_min
    dist.inputs["Density Max"].default_value = density_max
    nt.links.new(density_sock, dist.inputs["Density Factor"])
    dist.inputs["Seed"].default_value = seed

    # Sink slightly along Z so pivots never float on slopes
    if abs(z_sink) > 1e-5:
        set_pos = nt.nodes.new("GeometryNodeSetPosition")
        nt.links.new(dist.outputs["Points"], set_pos.inputs["Geometry"])
        set_pos.inputs["Offset"].default_value = (0.0, 0.0, z_sink)
        pts_sock = set_pos.outputs["Geometry"]
    else:
        pts_sock = dist.outputs["Points"]

    # Rotation: optionally blend world up (0,0,1) with terrain Normal -> Z, then random Z spin + small pitch jitter
    rot_vec_align = nt.nodes.new("FunctionNodeAlignRotationToVector")
    rot_vec_align.axis = "Z"
    rot_vec_align.inputs["Factor"].default_value = align_normal
    nt.links.new(dist.outputs["Normal"], rot_vec_align.inputs["Vector"])

    rand_rot = gn_random(nt, "FLOAT_VECTOR", (-pitch_jitter, -pitch_jitter, 0.0), (pitch_jitter, pitch_jitter, 2.0 * math.pi), seed=seed + 101)
    rot_comb = nt.nodes.new("FunctionNodeRotateRotation")
    rot_comb.rotation_space = "LOCAL"
    nt.links.new(rot_vec_align.outputs["Rotation"], rot_comb.inputs["Rotation"])
    nt.links.new(rand_rot, rot_comb.inputs["Rotate By"])

    # Uniform scale (vector XYZ equal via single random float -> CombineXYZ)
    rand_s = gn_random(nt, "FLOAT", scale_min, scale_max, seed=seed + 202)
    comb_s = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(rand_s, comb_s.inputs["X"])
    nt.links.new(rand_s, comb_s.inputs["Y"])
    nt.links.new(rand_s, comb_s.inputs["Z"])

    cinfo = nt.nodes.new("GeometryNodeCollectionInfo")
    cinfo.inputs["Collection"].default_value = coll
    cinfo.inputs["Separate Children"].default_value = True
    cinfo.inputs["Reset Children"].default_value = True

    inst = nt.nodes.new("GeometryNodeInstanceOnPoints")
    nt.links.new(pts_sock, inst.inputs["Points"])
    nt.links.new(cinfo.outputs["Instances"], inst.inputs["Instance"])
    inst.inputs["Pick Instance"].default_value = True
    nt.links.new(rot_comb.outputs["Rotation"], inst.inputs["Rotation"])
    nt.links.new(comb_s.outputs["Vector"], inst.inputs["Scale"])
    return inst.outputs["Instances"]


def build_scatter_geonodes(terrain, colls):
    ng = bpy.data.node_groups.new("Solara_Island_Scatter", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nt = ng
    g_in = nt.nodes.new("NodeGroupInput")
    g_out = nt.nodes.new("NodeGroupOutput")

    uv_attr = nt.nodes.new("GeometryNodeInputNamedAttribute")
    uv_attr.data_type = "FLOAT_VECTOR"
    uv_attr.inputs["Name"].default_value = "UVMap"
    uv_sock = uv_attr.outputs["Attribute"]

    pos_n = nt.nodes.new("GeometryNodeInputPosition")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos_n.outputs["Position"], sep_pos.inputs["Vector"])
    z_sock = sep_pos.outputs["Z"]

    norm_n = nt.nodes.new("GeometryNodeInputNormal")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(norm_n.outputs["Normal"], sep_n.inputs["Vector"])
    nz_sock = sep_n.outputs["Z"]

    # Load masks
    img_tree = load_img_gn(os.path.join(KIT, "solara_tree_mask.png"), "Non-Color")
    img_grass = load_img_gn(os.path.join(KIT, "solara_grass_mask.png"), "Non-Color")
    img_water = load_img_gn(os.path.join(KIT, "solara_water_mask.png"), "Non-Color")
    img_splat = load_img_gn(os.path.join(KIT, "solara_splatmap_rgba.png"), "Non-Color", "CHANNEL_PACKED")
    img_beach = load_img_gn(os.path.join(KIT, "solara_beach_sand_mask.png"), "Non-Color")

    tree_col, _ = gn_image(nt, img_tree, uv_sock)
    grass_col, _ = gn_image(nt, img_grass, uv_sock)
    water_col, _ = gn_image(nt, img_water, uv_sock)
    splat_col, splat_alpha = gn_image(nt, img_splat, uv_sock)
    beach_col, _ = gn_image(nt, img_beach, uv_sock)

    sep_splat = nt.nodes.new("FunctionNodeSeparateColor")
    nt.links.new(splat_col, sep_splat.inputs["Color"])
    splat_r = sep_splat.outputs["Red"]
    splat_g = sep_splat.outputs["Green"]
    splat_b = sep_splat.outputs["Blue"]
    splat_a = splat_alpha

    # Clean exclusion mask: 1 on land away from water, roads/urban, and beaches
    not_water = gn_map_range(nt, water_col, 0.05, 0.20, 1.0, 0.0)
    not_road = gn_map_range(nt, splat_a, 0.06, 0.22, 1.0, 0.0)
    not_beach = gn_map_range(nt, beach_col, 0.15, 0.35, 1.0, 0.0)
    not_canyon = gn_map_range(nt, splat_b, 0.20, 0.45, 1.0, 0.0)
    valid_land = gn_math(nt, "MULTIPLY", not_water, not_road, clamp=True)
    valid_green = gn_math(nt, "MULTIPLY", valid_land, gn_math(nt, "MULTIPLY", not_beach, not_canyon, clamp=True), clamp=True)

    # Slope gates
    slope_tree = gn_map_range(nt, nz_sock, 0.62, 0.78, 0.0, 1.0)
    slope_grass = gn_map_range(nt, nz_sock, 0.72, 0.86, 0.0, 1.0)
    slope_log = gn_map_range(nt, nz_sock, 0.84, 0.94, 0.0, 1.0)

    # Elevation split: Pines prefer Z > 12m, Broadleaf/Cypress prefer Z < 22m
    pine_elev = gn_map_range(nt, z_sock, 9.0, 17.0, 0.15, 1.0)
    oak_elev = gn_map_range(nt, z_sock, 13.0, 24.0, 1.0, 0.12)
    above_sea = gn_map_range(nt, z_sock, 0.6, 1.8, 0.0, 1.0)

    tree_base = gn_math(nt, "MULTIPLY", gn_map_range(nt, tree_col, 0.12, 0.48, 0.0, 1.0), gn_math(nt, "MULTIPLY", valid_green, slope_tree, clamp=True), clamp=True)
    tree_base = gn_math(nt, "MULTIPLY", tree_base, above_sea, clamp=True)

    pine_dens = gn_math(nt, "MULTIPLY", tree_base, pine_elev, clamp=True)
    oak_dens = gn_math(nt, "MULTIPLY", tree_base, oak_elev, clamp=True)

    # Shrubs: scattered along tree margins + grass margins
    shrub_raw = gn_math(nt, "ADD", gn_math(nt, "MULTIPLY", tree_col, b_val=0.85), gn_math(nt, "MULTIPLY", grass_col, b_val=0.35), clamp=True)
    shrub_dens = gn_math(nt, "MULTIPLY", shrub_raw, gn_math(nt, "MULTIPLY", valid_green, slope_grass, clamp=True), clamp=True)

    # Grass tufts: open meadows & foliage density
    grass_dens = gn_math(nt, "MULTIPLY", gn_map_range(nt, grass_col, 0.20, 0.85, 0.0, 1.0), gn_math(nt, "MULTIPLY", valid_green, slope_grass, clamp=True), clamp=True)

    # Boulders split by biome: Granite on green cliffs (Splat G without Canyon B), Red Sandstone in Canyon (Splat B)
    boulder_slope = gn_math(nt, "MULTIPLY", gn_map_range(nt, nz_sock, 0.48, 0.68, 0.0, 1.0), gn_map_range(nt, nz_sock, 0.82, 0.96, 1.0, 0.15), clamp=True)
    boulder_gate = gn_math(nt, "MULTIPLY", valid_land, gn_math(nt, "MULTIPLY", not_beach, boulder_slope, clamp=True), clamp=True)
    granite_dens = gn_math(nt, "MULTIPLY", gn_math(nt, "MULTIPLY", splat_g, not_canyon, clamp=True), boulder_gate, clamp=True)
    canyon_boulder_dens = gn_math(nt, "MULTIPLY", gn_math(nt, "MULTIPLY", splat_b, b_val=0.70, clamp=True), boulder_gate, clamp=True)

    # Dead trunks: sparse on gentle forest floors
    dead_dens = gn_math(nt, "MULTIPLY", tree_base, slope_log, clamp=True)

    # Build scatter instance layers (scaled for 600m = 6km 1:10 world)
    inst_pines = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["pines"], pine_dens,
        dist_min=0.85, density_max=1.15, seed=11, scale_min=0.25, scale_max=0.48, align_normal=0.06, z_sink=-0.04, pitch_jitter=0.06
    )
    inst_oaks = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["broadleaf"], oak_dens,
        dist_min=0.95, density_max=0.85, seed=22, scale_min=0.24, scale_max=0.45, align_normal=0.06, z_sink=-0.04, pitch_jitter=0.07
    )
    inst_shrubs = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["shrubs"], shrub_dens,
        dist_min=1.35, density_max=0.22, seed=33, scale_min=0.24, scale_max=0.45, align_normal=0.25, z_sink=-0.03, pitch_jitter=0.12
    )
    inst_grass = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["grass"], grass_dens,
        dist_min=0.72, density_max=0.80, seed=44, scale_min=0.55, scale_max=1.10, align_normal=0.65, z_sink=-0.015, pitch_jitter=0.14
    )
    inst_boulders_g = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["boulders_granite"], granite_dens,
        dist_min=2.40, density_max=0.075, seed=55, scale_min=0.22, scale_max=0.62, align_normal=0.45, z_sink=-0.07, pitch_jitter=0.28
    )
    inst_boulders_c = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["boulders_canyon"], canyon_boulder_dens,
        dist_min=2.40, density_max=0.075, seed=59, scale_min=0.22, scale_max=0.62, align_normal=0.45, z_sink=-0.07, pitch_jitter=0.28
    )
    inst_dead = build_scatter_layer(
        nt, g_in.outputs["Geometry"], colls["deadwood"], dead_dens,
        dist_min=5.00, density_max=0.025, seed=66, scale_min=0.24, scale_max=0.42, align_normal=0.95, z_sink=-0.04, pitch_jitter=0.05
    )

    join = nt.nodes.new("GeometryNodeJoinGeometry")
    for s in [g_in.outputs["Geometry"], inst_pines, inst_oaks, inst_shrubs, inst_grass, inst_boulders_g, inst_boulders_c, inst_dead]:
        nt.links.new(s, join.inputs["Geometry"])
    nt.links.new(join.outputs["Geometry"], g_out.inputs["Geometry"])

    mod = terrain.modifiers.new("Solara_Scatter", "NODES")
    mod.node_group = ng
    return mod


def main():
    bpy.ops.wm.open_mainfile(filepath=SCENE_BLEND)
    scene = bpy.context.scene

    # Prototypes collection (excluded from active view layer so raw originals aren't rendered at origin)
    proto_root = get_or_create_collection("Solara_Prototypes", exclude=True)
    c_pines = get_or_create_collection("Proto_Pines", parent=proto_root)
    c_broad = get_or_create_collection("Proto_Broadleaf", parent=proto_root)
    c_shrubs = get_or_create_collection("Proto_Shrubs", parent=proto_root)
    c_grass = get_or_create_collection("Proto_Grass", parent=proto_root)
    c_boulders_g = get_or_create_collection("Proto_Boulders_Granite", parent=proto_root)
    c_boulders_c = get_or_create_collection("Proto_Boulders_Canyon", parent=proto_root)
    c_dead = get_or_create_collection("Proto_Deadwood", parent=proto_root)

    # Materials for custom trees & bushes
    bark_mat = tct.make_bark_material()
    pine_mat = tct.make_twig_material(
        "Solara_Pine_Twig",
        os.path.join(TREE_TEX, "pine_spray_diff.png"),
        os.path.join(TREE_TEX, "pine_spray_alpha.png"),
        os.path.join(TREE_TEX, "pine_spray_bump.png"),
        rough_val=0.56, hue_spread=0.025,
    )
    oak_mat = tct.make_twig_material(
        "Solara_Oak_Twig",
        os.path.join(TREE_TEX, "oak_twig_diff.png"),
        os.path.join(TREE_TEX, "oak_twig_alpha.png"),
        os.path.join(TREE_TEX, "oak_twig_bump.png"),
        rough_val=0.50, hue_spread=0.038,
    )

    for o in [
        build_pine_dense("Solara_Pine_01", 101, 4.4, bark_mat, pine_mat),
        build_pine_dense("Solara_Pine_02", 202, 3.8, bark_mat, pine_mat),
        build_pine_dense("Solara_Pine_03", 303, 3.3, bark_mat, pine_mat),
    ]:
        c_pines.objects.link(o)

    for o in [
        build_oak_domed("Solara_Oak_01", 401, 3.5, 1.05, bark_mat, oak_mat),
        build_oak_domed("Solara_Oak_02", 502, 3.0, 1.12, bark_mat, oak_mat),
        build_cypress_tree("Solara_Cypress_01", 603, 4.0, bark_mat, pine_mat),
    ]:
        c_broad.objects.link(o)

    for o in [
        build_shrub_bush("Solara_Bush_01", 701, 1.1, bark_mat, oak_mat),
        build_shrub_bush("Solara_Bush_02", 802, 0.85, bark_mat, oak_mat),
    ]:
        c_shrubs.objects.link(o)

    # Append Gamemap boulders, deadwood, and grass/weed packs
    append_objects_from_blend(os.path.join(EXTRACTED, "boulder_01_4k", "boulder_01_4k.blend"), ["boulder_01_LOD3"], c_boulders_g)
    append_objects_from_blend(os.path.join(EXTRACTED, "namaqualand_boulder_02_4k", "namaqualand_boulder_02_4k.blend"), ["namaqualand_boulder_02_LOD3"], c_boulders_c)
    append_objects_from_blend(os.path.join(EXTRACTED, "namaqualand_boulder_03_4k", "namaqualand_boulder_03_4k.blend"), ["namaqualand_boulder_03_LOD3"], c_boulders_c)
    append_objects_from_blend(os.path.join(EXTRACTED, "dead_tree_trunk_02_4k", "dead_tree_trunk_02_4k.blend"), ["dead_tree_trunk_02_LOD3"], c_dead)
    append_objects_from_blend(os.path.join(EXTRACTED, "grass_medium_01_4k", "grass_medium_01_4k.blend"), ["grass_medium_01_large_a_LOD2", "grass_medium_01_large_b_LOD2", "grass_medium_01_tall_a_LOD2"], c_grass)
    append_objects_from_blend(os.path.join(EXTRACTED, "grass_medium_02_4k", "grass_medium_02_4k.blend"), ["grass_medium_02_c", "grass_medium_02_d"], c_grass)
    append_objects_from_blend(os.path.join(EXTRACTED, "weed_plant_02_4k", "weed_plant_02_4k.blend"), ["weed_plant_02_a_LOD2", "weed_plant_02_b_LOD2"], c_grass)

    terrain = bpy.data.objects["Solara_Terrain"]
    # Remove any old scatter modifier if re-running
    for m in list(terrain.modifiers):
        if m.name == "Solara_Scatter":
            terrain.modifiers.remove(m)

    colls = {
        "pines": c_pines,
        "broadleaf": c_broad,
        "shrubs": c_shrubs,
        "grass": c_grass,
        "boulders_granite": c_boulders_g,
        "boulders_canyon": c_boulders_c,
        "deadwood": c_dead,
    }
    build_scatter_geonodes(terrain, colls)

    # Ensure high transparent bounces for overlapping leaf twig alpha cards
    scene.cycles.transparent_max_bounces = 32

    # Check evaluated instance counts via depsgraph!
    depsgraph = bpy.context.evaluated_depsgraph_get()
    inst_counts = {}
    for inst in depsgraph.object_instances:
        if inst.is_instance:
            nm = inst.object.name
            inst_counts[nm] = inst_counts.get(nm, 0) + 1
    total_inst = sum(inst_counts.values())
    print("TOTAL INSTANCES:", total_inst)
    for k, v in sorted(inst_counts.items()):
        print(f"  {k}: {v}")

    # Add a low-altitude forest/valley/cliff close-up verification camera
    cam_close = bpy.data.objects.get("Cam_Closeup_Forest")
    if not cam_close:
        cd = bpy.data.cameras.new("Cam_Closeup_Forest")
        cd.lens = 42.0
        cd.clip_start = 0.2
        cd.clip_end = 10000.0
        cam_close = bpy.data.objects.new("Cam_Closeup_Forest", cd)
        scene.collection.objects.link(cam_close)
    cam_close.location = (65.0, -35.0, 26.0)
    cam_close.rotation_euler = (Vector((30.0, 45.0, 19.0)) - cam_close.location).to_track_quat("-Z", "Y").to_euler()

    try:
        bpy.ops.file.make_paths_relative()
    except Exception as e:
        print("make_paths_relative warning:", e)
    bpy.ops.wm.save_as_mainfile(filepath=SCENE_BLEND)
    print("SAVED:", SCENE_BLEND)

    scene.cycles.samples = 36
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    for cam_name, out_name in [
        ("Cam_Hero_SE", "final_hero.png"),
        ("Cam_Closeup_Forest", "final_closeup.png"),
        ("Cam_Canyon_Dam", "final_canyon.png"),
        ("Cam_Harbor_City", "final_harbor.png"),
    ]:
        scene.camera = bpy.data.objects[cam_name]
        scene.render.filepath = os.path.join(SCRATCH, out_name)
        bpy.ops.render.render(write_still=True)
        print("RENDERED:", out_name)


if __name__ == "__main__":
    main()
