import os
import math
import random
import bpy
import bmesh
import mathutils

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
EXTRACTED = os.path.join(GAMEMAP, "extracted_assets")
POLYHAVEN = os.path.join(GAMEMAP, "polyhaven_cc0")
TREE_TEX = os.path.join(GAMEMAP, "solara_custom_trees")
SCRATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build_previews")
os.makedirs(SCRATCH, exist_ok=True)


def load_image(path, colorspace="sRGB"):
    for img in bpy.data.images:
        if os.path.normcase(os.path.abspath(img.filepath)) == os.path.normcase(os.path.abspath(path)):
            img.colorspace_settings.name = colorspace
            return img
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def make_bark_material():
    mat = bpy.data.materials.new("Solara_Tree_Bark")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bark_dir = os.path.join(EXTRACTED, "dead_tree_trunk_02_4k", "textures")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.5, 1.5, 1.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    diff = nt.nodes.new("ShaderNodeTexImage")
    diff.image = load_image(os.path.join(bark_dir, "dead_tree_trunk_02_diff_4k.jpg"), "sRGB")
    diff.projection = "BOX"
    diff.projection_blend = 0.25
    nt.links.new(mp.outputs["Vector"], diff.inputs["Vector"])

    hue = nt.nodes.new("ShaderNodeHueSaturation")
    hue.inputs["Value"].default_value = 0.36
    hue.inputs["Saturation"].default_value = 1.15
    nt.links.new(diff.outputs["Color"], hue.inputs["Color"])
    nt.links.new(hue.outputs["Color"], bsdf.inputs["Base Color"])

    rough = nt.nodes.new("ShaderNodeTexImage")
    rough.image = load_image(os.path.join(bark_dir, "dead_tree_trunk_02_rough_4k.exr"), "Non-Color")
    rough.projection = "BOX"
    rough.projection_blend = 0.25
    nt.links.new(mp.outputs["Vector"], rough.inputs["Vector"])
    nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.05
    nt.links.new(rough.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_twig_material(name, diff_path, alpha_path, bump_path, rough_val=0.52, hue_spread=0.03):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")

    diff = nt.nodes.new("ShaderNodeTexImage")
    diff.image = load_image(diff_path, "sRGB")
    diff.extension = "CLIP"
    nt.links.new(tc.outputs["UV"], diff.inputs["Vector"])

    alp = nt.nodes.new("ShaderNodeTexImage")
    alp.image = load_image(alpha_path, "Non-Color")
    alp.extension = "CLIP"
    nt.links.new(tc.outputs["UV"], alp.inputs["Vector"])

    bmp = nt.nodes.new("ShaderNodeTexImage")
    bmp.image = load_image(bump_path, "Non-Color")
    bmp.extension = "CLIP"
    nt.links.new(tc.outputs["UV"], bmp.inputs["Vector"])

    # Per-tree instance subtle hue & brightness diversity + height darkening inside crown
    sep_g = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep_g.inputs["Vector"])
    ao_z = nt.nodes.new("ShaderNodeMapRange")
    ao_z.inputs["From Min"].default_value = 0.15
    ao_z.inputs["From Max"].default_value = 0.95
    ao_z.inputs["To Min"].default_value = 0.68
    ao_z.inputs["To Max"].default_value = 1.18
    nt.links.new(sep_g.outputs["Z"], ao_z.inputs["Value"])

    hue_map = nt.nodes.new("ShaderNodeMapRange")
    hue_map.inputs["To Min"].default_value = 0.5 - hue_spread
    hue_map.inputs["To Max"].default_value = 0.5 + hue_spread
    nt.links.new(obj_info.outputs["Random"], hue_map.inputs["Value"])

    val_mul = nt.nodes.new("ShaderNodeMath")
    val_mul.operation = "MULTIPLY"
    val_rand = nt.nodes.new("ShaderNodeMapRange")
    val_rand.inputs["To Min"].default_value = 0.80
    val_rand.inputs["To Max"].default_value = 1.18
    nt.links.new(obj_info.outputs["Random"], val_rand.inputs["Value"])
    nt.links.new(ao_z.outputs["Result"], val_mul.inputs[0])
    nt.links.new(val_rand.outputs["Result"], val_mul.inputs[1])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    nt.links.new(hue_map.outputs["Result"], hsv.inputs["Hue"])
    nt.links.new(val_mul.outputs["Value"], hsv.inputs["Value"])
    nt.links.new(diff.outputs["Color"], hsv.inputs["Color"])

    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(alp.outputs["Color"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = rough_val
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    bsdf.inputs["Subsurface Weight"].default_value = 0.32
    bsdf.inputs["Subsurface Radius"].default_value = (0.35, 0.90, 0.22)
    bsdf.inputs["Subsurface Scale"].default_value = 0.04

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def add_tapered_limb(bm, pts, r0, r1, segs=7, mat_idx=0):
    rings = []
    n = len(pts)
    for i, p in enumerate(pts):
        t = i / max(1, n - 1)
        r = r0 * (1.0 - t) + r1 * t
        tang = (pts[i + 1] - p).normalized() if i < n - 1 else (p - pts[i - 1]).normalized()
        up = mathutils.Vector((1, 0, 0)) if abs(tang.z) > 0.9 else mathutils.Vector((0, 0, 1))
        b1 = tang.cross(up).normalized()
        b2 = tang.cross(b1).normalized()
        ring = [bm.verts.new(p + (b1 * math.cos(2 * math.pi * s / segs) + b2 * math.sin(2 * math.pi * s / segs)) * r) for s in range(segs)]
        rings.append(ring)
    for i in range(n - 1):
        for s in range(segs):
            s2 = (s + 1) % segs
            f = bm.faces.new((rings[i][s], rings[i][s2], rings[i + 1][s2], rings[i + 1][s]))
            f.material_index = mat_idx
            f.smooth = True


def add_twig_card(bm, uv_layer, origin, forward, up_hint, length, width, arch=0.14, roll=0.0, cup=0.10, mat_idx=1):
    """Adds a curved 2x2 quad grid UV-mapped [0,1]x[0,1] for realistic 3D twig volume."""
    fwd = forward.normalized()
    side = fwd.cross(up_hint)
    if side.length < 1e-4:
        side = fwd.cross(mathutils.Vector((1, 0, 0)))
    side.normalize()
    n_up = side.cross(fwd).normalized()

    # Roll around forward axis
    cr, sr = math.cos(roll), math.sin(roll)
    side_r = side * cr + n_up * sr
    up_r = -side * sr + n_up * cr

    # 3x3 grid of vertices -> 4 quads
    grid = []
    for iy, v in enumerate((0.0, 0.5, 1.0)):
        row = []
        for ix, u in enumerate((0.0, 0.5, 1.0)):
            dx = (u - 0.5) * width
            dz = math.sin(v * math.pi) * length * arch - abs(u - 0.5) * width * cup
            pos = origin + fwd * (v * length) + side_r * dx + up_r * dz
            row.append((bm.verts.new(pos), (u, v)))
        grid.append(row)

    for iy in range(2):
        for ix in range(2):
            v00, uv00 = grid[iy][ix]
            v10, uv10 = grid[iy][ix + 1]
            v11, uv11 = grid[iy + 1][ix + 1]
            v01, uv01 = grid[iy + 1][ix]
            f = bm.faces.new((v00, v10, v11, v01))
            f.material_index = mat_idx
            f.smooth = True
            for loop, uv in zip(f.loops, (uv00, uv10, uv11, uv01)):
                loop[uv_layer].uv = uv


def add_crossed_sprays(bm, uv_layer, origin, direction, length, width, count=3, rng=None, mat_idx=1):
    """Adds crossed/fanned botanical twig cards so spray looks volumetric from all angles."""
    for i in range(count):
        roll = (math.pi * i / count) + rng.uniform(-0.25, 0.25)
        jitter = mathutils.Vector((rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), rng.uniform(-0.15, 0.25)))
        d = (direction.normalized() + jitter).normalized()
        add_twig_card(bm, uv_layer, origin, d, mathutils.Vector((0, 0, 1)), length * rng.uniform(0.85, 1.15), width * rng.uniform(0.85, 1.15), arch=rng.uniform(0.08, 0.20), roll=roll, cup=0.14, mat_idx=mat_idx)


def build_pine_tree(name, seed, height, bark_mat, leaf_mat):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    trunk_pts = []
    lean_x = rng.uniform(-0.14, 0.14)
    lean_y = rng.uniform(-0.14, 0.14)
    for i in range(10):
        t = i / 9.0
        z = t * height * 0.96 - 0.12
        wx = lean_x * t + math.sin(t * 4.2 + seed) * 0.04
        wy = lean_y * t + math.cos(t * 3.5 + seed) * 0.04
        trunk_pts.append(mathutils.Vector((wx, wy, z)))
    add_tapered_limb(bm, trunk_pts, height * 0.048, height * 0.006, segs=8, mat_idx=0)

    tiers = 14
    for ti in range(tiers):
        ft = ti / (tiers - 1)
        tz = height * (0.20 + 0.75 * ft)
        tx = lean_x * (tz / height) + math.sin((tz / height) * 4.2 + seed) * 0.04
        ty = lean_y * (tz / height) + math.cos((tz / height) * 3.5 + seed) * 0.04
        origin = mathutils.Vector((tx, ty, tz))

        tier_len = height * (0.36 * (1.0 - 0.80 * (ft ** 1.1))) * rng.uniform(0.88, 1.12)
        n_boughs = max(4, int(round(7 - 3 * ft)))
        base_yaw = rng.uniform(0, 2 * math.pi)
        for bi in range(n_boughs):
            yaw = base_yaw + (2 * math.pi * bi / n_boughs) + rng.uniform(-0.25, 0.25)
            droop = -0.18 + 0.48 * ft + rng.uniform(-0.08, 0.08)
            dir_v = mathutils.Vector((math.cos(yaw), math.sin(yaw), droop)).normalized()
            p_end = origin + dir_v * tier_len
            add_tapered_limb(bm, [origin, origin + dir_v * (tier_len * 0.55), p_end], height * 0.012 * (1 - 0.5 * ft), height * 0.003, segs=4, mat_idx=0)

            # Overlapping needle sprays from inner branch to tip
            for frac, cnt in [(0.25, 2), (0.55, 2), (0.85, 3)]:
                sp_pos = origin + dir_v * (tier_len * frac)
                s_len = tier_len * (0.55 if frac < 0.7 else 0.48) + height * 0.08
                add_crossed_sprays(bm, uv_layer, sp_pos, dir_v, s_len, s_len * 0.85, count=cnt, rng=rng, mat_idx=1)

    # Pointed spire apex
    apex_base = trunk_pts[-2]
    for ai in range(5):
        ang = 2 * math.pi * ai / 5.0
        d = mathutils.Vector((0.28 * math.cos(ang), 0.28 * math.sin(ang), 1.0)).normalized()
        add_crossed_sprays(bm, uv_layer, apex_base, d, height * 0.22, height * 0.16, count=2, rng=rng, mat_idx=1)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(bark_mat)
    obj.data.materials.append(leaf_mat)
    return obj


def build_broadleaf_tree(name, seed, height, crown_spread, bark_mat, leaf_mat):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    fork_z = height * rng.uniform(0.30, 0.38)
    trunk_pts = [
        mathutils.Vector((0, 0, -0.10)),
        mathutils.Vector((rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), fork_z * 0.5)),
        mathutils.Vector((rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), fork_z)),
    ]
    add_tapered_limb(bm, trunk_pts, height * 0.072, height * 0.040, segs=8, mat_idx=0)

    fork_top = trunk_pts[-1]
    n_limbs = 5
    base_yaw = rng.uniform(0, 2 * math.pi)
    for li in range(n_limbs):
        yaw = base_yaw + (2 * math.pi * li / n_limbs) + rng.uniform(-0.30, 0.30)
        elev = rng.uniform(0.45, 0.85)
        limb_dir = mathutils.Vector((math.cos(yaw) * math.cos(elev), math.sin(yaw) * math.cos(elev), math.sin(elev))).normalized()
        limb_len = height * rng.uniform(0.32, 0.46)
        p1 = fork_top + limb_dir * (limb_len * 0.5)
        p2 = fork_top + limb_dir * limb_len
        p2.x *= crown_spread
        p2.y *= crown_spread
        add_tapered_limb(bm, [fork_top, p1, p2], height * 0.034, height * 0.011, segs=6, mat_idx=0)

        for si in range(4):
            syaw = yaw + rng.uniform(-0.95, 0.95)
            selev = rng.uniform(0.15, 0.85)
            sdir = mathutils.Vector((math.cos(syaw) * math.cos(selev), math.sin(syaw) * math.cos(selev), math.sin(selev))).normalized()
            slen = height * rng.uniform(0.20, 0.34)
            sp = p2 + sdir * slen
            sp.x += rng.uniform(-0.10, 0.10) * crown_spread
            sp.y += rng.uniform(-0.10, 0.10) * crown_spread
            add_tapered_limb(bm, [p2, sp], height * 0.012, height * 0.004, segs=4, mat_idx=0)

            # Fan 14-18 crossed oak-twig sprays per sub-branch crown lobe
            lobe_r = height * rng.uniform(0.18, 0.28) * crown_spread
            for k in range(16):
                u = rng.uniform(-0.85, 1.0)
                th = rng.uniform(0, 2 * math.pi)
                rr = (rng.random() ** 0.45) * lobe_r
                s_xy = math.sqrt(max(0.0, 1.0 - u * u))
                off = mathutils.Vector((rr * s_xy * math.cos(th), rr * s_xy * math.sin(th), rr * u * 0.72))
                out_d = (off + mathutils.Vector((0, 0, lobe_r * 0.35))).normalized()
                sp_len = height * rng.uniform(0.20, 0.30)
                add_crossed_sprays(bm, uv_layer, sp + off * 0.65, out_d, sp_len, sp_len * 0.92, count=2, rng=rng, mat_idx=1)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(bark_mat)
    obj.data.materials.append(leaf_mat)
    return obj


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0, 0, 0))
    ground = bpy.context.active_object
    gmat = bpy.data.materials.new("TestGround")
    gmat.use_nodes = True
    bsdf = next(n for n in gmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.09, 0.14, 0.045, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    ground.data.materials.append(gmat)

    bark_mat = make_bark_material()
    pine_mat = make_twig_material(
        "Solara_Pine_Twig",
        os.path.join(TREE_TEX, "pine_spray_diff.png"),
        os.path.join(TREE_TEX, "pine_spray_alpha.png"),
        os.path.join(TREE_TEX, "pine_spray_bump.png"),
        rough_val=0.56, hue_spread=0.025,
    )
    oak_mat = make_twig_material(
        "Solara_Oak_Twig",
        os.path.join(TREE_TEX, "oak_twig_diff.png"),
        os.path.join(TREE_TEX, "oak_twig_alpha.png"),
        os.path.join(TREE_TEX, "oak_twig_bump.png"),
        rough_val=0.50, hue_spread=0.035,
    )

    p1 = build_pine_tree("Pine_A", 11, 4.4, bark_mat, pine_mat); p1.location = (-5.5, 0, 0)
    p2 = build_pine_tree("Pine_B", 23, 3.8, bark_mat, pine_mat); p2.location = (-2.1, 0.8, 0)
    o1 = build_broadleaf_tree("Oak_A", 37, 3.4, 1.05, bark_mat, oak_mat); o1.location = (1.8, 0.2, 0)
    o2 = build_broadleaf_tree("Oak_B", 51, 2.9, 1.12, bark_mat, oak_mat); o2.location = (5.4, -0.3, 0)
    for o in [p1, p2, o1, o2]:
        scene.collection.objects.link(o)
        print(o.name, "polys:", len(o.data.polygons))

    world = bpy.data.worlds.new("TestWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = load_image(os.path.join(POLYHAVEN, "qwantani_morning_puresky_2k.exr"), "Linear Rec.709")
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.35

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 45.0
    cam = bpy.data.objects.new("Cam", cam_d)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -14.5, 3.2)
    cam.rotation_euler = (mathutils.Vector((0, 0, 1.8)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    for ct in ("OPTIX", "CUDA"):
        try:
            prefs.preferences.compute_device_type = ct
            prefs.preferences.get_devices()
            if any(d.type == ct for d in prefs.preferences.devices):
                for d in prefs.preferences.devices: d.use = True
                scene.cycles.device = "GPU"; break
        except Exception: pass
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 32
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.filepath = os.path.join(SCRATCH, "test_custom_trees_v2.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
