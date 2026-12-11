import os
import json
import math
import numpy as np
import bpy
import bmesh
import mathutils

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
KIT = os.path.join(GAMEMAP, "solara_terrain_kit")
EXTRACTED = os.path.join(GAMEMAP, "extracted_assets")
POLYHAVEN = os.path.join(GAMEMAP, "polyhaven_cc0")
SCRATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build_previews")
os.makedirs(SCRATCH, exist_ok=True)
OUT_BLEND = os.path.join(GAMEMAP, "solara_terrain_scene.blend")


def load_image(path, colorspace="sRGB", alpha_mode="STRAIGHT"):
    for img in bpy.data.images:
        if os.path.normcase(os.path.abspath(img.filepath)) == os.path.normcase(os.path.abspath(path)):
            img.colorspace_settings.name = colorspace
            img.alpha_mode = alpha_mode
            return img
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    img.alpha_mode = alpha_mode
    return img


def mix_socket(nt, data_type, factor_sock=None, factor_val=0.5, a_sock=None, b_sock=None, a_val=None, b_val=None, blend_type="MIX", clamp_result=True):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = data_type
    if data_type == "RGBA":
        n.blend_type = blend_type
    n.clamp_factor = True
    n.clamp_result = clamp_result
    sock_type = {"FLOAT": "VALUE", "VECTOR": "VECTOR", "RGBA": "RGBA"}[data_type]
    in_a = next(s for s in n.inputs if s.name == "A" and s.type == sock_type)
    in_b = next(s for s in n.inputs if s.name == "B" and s.type == sock_type)
    out_r = next(s for s in n.outputs if s.name == "Result" and s.type == sock_type)
    if factor_sock is not None:
        nt.links.new(factor_sock, n.inputs["Factor"])
    else:
        n.inputs["Factor"].default_value = factor_val
    if a_sock is not None:
        nt.links.new(a_sock, in_a)
    elif a_val is not None:
        in_a.default_value = a_val
    if b_sock is not None:
        nt.links.new(b_sock, in_b)
    elif b_val is not None:
        in_b.default_value = b_val
    return out_r, n


def add_tex(nt, path, colorspace="sRGB", vec_sock=None, box=False, box_blend=0.25):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = load_image(path, colorspace=colorspace)
    if box:
        t.projection = "BOX"
        t.projection_blend = box_blend
    if vec_sock is not None:
        nt.links.new(vec_sock, t.inputs["Vector"])
    return t


def build_mapping(nt, texcoord_sock, scale=1.0, rot_deg=0.0):
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_deg))
    nt.links.new(texcoord_sock, mp.inputs["Vector"])
    return mp.outputs["Vector"]


def add_pbr_set(nt, texcoord_sock, diff_path, rough_path, disp_path=None, nor_path=None, scale=45.0, rot_deg=0.0, box=False, tint=None, rough_bias=0.0, sat_mul=1.0, val_mul=1.0):
    vec = build_mapping(nt, texcoord_sock, scale=scale, rot_deg=rot_deg)
    diff = add_tex(nt, diff_path, "sRGB", vec, box=box)
    rough = add_tex(nt, rough_path, "Non-Color", vec, box=box)
    color_out = diff.outputs["Color"]

    if abs(sat_mul - 1.0) > 1e-3 or abs(val_mul - 1.0) > 1e-3:
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = sat_mul
        hsv.inputs["Value"].default_value = val_mul
        nt.links.new(color_out, hsv.inputs["Color"])
        color_out = hsv.outputs["Color"]

    if tint is not None:
        color_out, _ = mix_socket(nt, "RGBA", factor_val=1.0, a_sock=color_out, b_val=(tint[0], tint[1], tint[2], 1.0), blend_type="MULTIPLY")

    rough_out = rough.outputs["Color"]
    if abs(rough_bias) > 1e-4:
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = "ADD"
        m.use_clamp = True
        nt.links.new(rough_out, m.inputs[0])
        m.inputs[1].default_value = rough_bias
        rough_out = m.outputs["Value"]

    disp_out = add_tex(nt, disp_path, "Non-Color", vec, box=box).outputs["Color"] if (disp_path and os.path.exists(disp_path)) else None
    nor_out = add_tex(nt, nor_path, "Non-Color", vec, box=box).outputs["Color"] if (nor_path and os.path.exists(nor_path)) else None
    return {"color": color_out, "rough": rough_out, "disp": disp_out, "nor": nor_out}


def build_refined_terrain_mesh(hm_path, res=1024):
    """Creates a crisp res x res terrain mesh from the refined 2048x2048 float32 heightfield."""
    hm = np.load(hm_path)  # (2048, 2048), row 0 = +Y (north), col 0 = -X (west)
    H, W = hm.shape
    # Sample cleanly onto (res, res) grid
    ys_idx = np.linspace(0, H - 1, res)
    xs_idx = np.linspace(0, W - 1, res)
    yi = np.round(ys_idx).astype(np.int32)
    xi = np.round(xs_idx).astype(np.int32)
    # Bilinear resample via numpy indexing for smooth anti-aliased grid
    y0 = np.floor(ys_idx).astype(np.int32); y1 = np.minimum(y0 + 1, H - 1); fy = (ys_idx - y0)[:, None]
    x0 = np.floor(xs_idx).astype(np.int32); x1 = np.minimum(x0 + 1, W - 1); fx = (xs_idx - x0)[None, :]
    z_grid = (hm[np.ix_(y0, x0)] * (1 - fy) * (1 - fx) +
              hm[np.ix_(y0, x1)] * (1 - fy) * fx +
              hm[np.ix_(y1, x0)] * fy * (1 - fx) +
              hm[np.ix_(y1, x1)] * fy * fx).astype(np.float32)

    # Coordinate grid matching solara_terrain_mesh.glb: X in [-300,300], Y in [-300,300]
    u_arr = np.linspace(0.0, 1.0, res, dtype=np.float32)
    v_arr = np.linspace(1.0, 0.0, res, dtype=np.float32)  # row 0 = V=1.0 (+Y)
    xx = (u_arr - 0.5) * 600.0
    yy = (v_arr - 0.5) * 600.0
    X, Y = np.meshgrid(xx, yy)

    verts = np.column_stack([X.ravel(), Y.ravel(), z_grid.ravel()]).astype(np.float32)

    # Build quad indices vectorized
    r_idx = np.arange(res - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(res - 1, dtype=np.int32)[None, :]
    v00 = r_idx * res + c_idx
    v10 = v00 + 1
    v11 = (r_idx + 1) * res + (c_idx + 1)
    v01 = (r_idx + 1) * res + c_idx
    # Winding: +Z up -> (v01, v11, v10, v00) since row 0 is +Y and row+1 is -Y
    quads = np.stack([v01, v11, v10, v00], axis=-1).reshape(-1, 4)

    mesh = bpy.data.meshes.new("Solara_Terrain_Mesh")
    n_verts = len(verts)
    n_faces = len(quads)
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", verts.ravel())

    mesh.loops.add(n_faces * 4)
    mesh.loops.foreach_set("vertex_index", quads.ravel())

    mesh.polygons.add(n_faces)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_faces * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_faces, 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_faces, dtype=bool))

    # Build UVMap vectorized!
    uv_per_vert = np.column_stack([np.tile(u_arr, res), np.repeat(v_arr, res)]).astype(np.float32)
    loop_uvs = uv_per_vert[quads.ravel()].ravel()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", loop_uvs)

    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new("Solara_Terrain", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_pure_pbr_terrain_material():
    """Pure 4K PBR terrain shader using zero satellite photo textures."""
    mat = bpy.data.materials.new("Solara_Terrain_PBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # Refined masks (NO satellite albedo!)
    splat_img = load_image(os.path.join(KIT, "solara_splatmap_refined.png"), "Non-Color", "CHANNEL_PACKED")
    splat_tex = nt.nodes.new("ShaderNodeTexImage")
    splat_tex.image = splat_img
    nt.links.new(tc.outputs["UV"], splat_tex.inputs["Vector"])

    sep_splat = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(splat_tex.outputs["Color"], sep_splat.inputs["Color"])
    w_grass = sep_splat.outputs["Red"]
    w_cliff_map = sep_splat.outputs["Green"]
    w_canyon = sep_splat.outputs["Blue"]
    w_road_urban = splat_tex.outputs["Alpha"]

    ao_tex = add_tex(nt, os.path.join(KIT, "solara_ao_map.png"), "Non-Color", tc.outputs["UV"])
    beach_tex = add_tex(nt, os.path.join(KIT, "solara_beach_sand_mask.png"), "Non-Color", tc.outputs["UV"])
    salt_tex = add_tex(nt, os.path.join(KIT, "solara_salt_flat_mask.png"), "Non-Color", tc.outputs["UV"])
    conc_tex = add_tex(nt, os.path.join(KIT, "solara_concrete_mask.png"), "Non-Color", tc.outputs["UV"])
    water_tex = add_tex(nt, os.path.join(KIT, "solara_water_mask_refined.png"), "Non-Color", tc.outputs["UV"])

    # Steep slope auto-cliff boost: clamp((0.80 - Normal.Z) * 4.5)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    slope_sub = nt.nodes.new("ShaderNodeMath")
    slope_sub.operation = "SUBTRACT"
    slope_sub.inputs[0].default_value = 0.80
    nt.links.new(sep_n.outputs["Z"], slope_sub.inputs[1])
    slope_mul = nt.nodes.new("ShaderNodeMath")
    slope_mul.operation = "MULTIPLY"
    slope_mul.use_clamp = True
    nt.links.new(slope_sub.outputs["Value"], slope_mul.inputs[0])
    slope_mul.inputs[1].default_value = 4.5

    # Disable slope cliff override inside urban city concrete/roads & water
    not_road = nt.nodes.new("ShaderNodeMath")
    not_road.operation = "SUBTRACT"
    not_road.use_clamp = True
    not_road.inputs[0].default_value = 1.0
    nt.links.new(w_road_urban, not_road.inputs[1])

    slope_land = nt.nodes.new("ShaderNodeMath")
    slope_land.operation = "MULTIPLY"
    slope_land.use_clamp = True
    nt.links.new(slope_mul.outputs["Value"], slope_land.inputs[0])
    nt.links.new(not_road.outputs["Value"], slope_land.inputs[1])

    cliff_max = nt.nodes.new("ShaderNodeMath")
    cliff_max.operation = "MAXIMUM"
    cliff_max.use_clamp = True
    nt.links.new(w_cliff_map, cliff_max.inputs[0])
    nt.links.new(slope_land.outputs["Value"], cliff_max.inputs[1])
    w_cliff = cliff_max.outputs["Value"]

    # Procedural macro & micro variation noise (breaks up tiling cleanly with zero photo artifacts!)
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.035
    noise_macro.inputs["Detail"].default_value = 5.0
    noise_macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], noise_macro.inputs["Vector"])

    noise_med = nt.nodes.new("ShaderNodeTexNoise")
    noise_med.inputs["Scale"].default_value = 0.25
    noise_med.inputs["Detail"].default_value = 6.0
    noise_med.inputs["Roughness"].default_value = 0.60
    nt.links.new(tc.outputs["Object"], noise_med.inputs["Vector"])

    # --- 1. LUSH GRASS / MEADOWS / FOREST FLOOR ---
    moss_dir = os.path.join(EXTRACTED, "T_Mossy_Ground_02_4K", "T_Mossy_Ground_02_4K")
    gpath_dir = os.path.join(EXTRACTED, "grass_path_2_4k", "textures")
    mud_dir = os.path.join(EXTRACTED, "brown_mud_03_4k", "textures")
    pbr_moss = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(moss_dir, "T_Mossy_Ground_02_4K_BaseColor.png"),
        os.path.join(moss_dir, "T_Mossy_Ground_02_4K_Roughness.png"),
        os.path.join(moss_dir, "T_Mossy_Ground_02_4K_Height.png"),
        os.path.join(moss_dir, "T_Mossy_Ground_02_4K_Normal.png"),
        scale=220.0, rough_bias=0.14, sat_mul=0.82, val_mul=0.52, tint=(0.72, 0.85, 0.55)
    )
    pbr_gpath = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(gpath_dir, "grass_path_2_diff_4k.jpg"),
        os.path.join(gpath_dir, "grass_path_2_rough_4k.jpg"),
        os.path.join(gpath_dir, "grass_path_2_disp_4k.png"),
        os.path.join(gpath_dir, "grass_path_2_nor_gl_4k.exr"),
        scale=175.0, rot_deg=31.0, rough_bias=0.10, sat_mul=1.1, val_mul=0.72, tint=(0.68, 0.88, 0.52)
    )
    pbr_mud = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(mud_dir, "brown_mud_03_diff_4k.jpg"),
        os.path.join(mud_dir, "brown_mud_03_spec_4k.png"),
        os.path.join(mud_dir, "brown_mud_03_disp_4k.png"),
        os.path.join(mud_dir, "brown_mud_03_nor_gl_4k.exr"),
        scale=190.0, rot_deg=17.0, rough_bias=0.35, val_mul=0.70
    )
    grass_col, _ = mix_socket(nt, "RGBA", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_moss["color"], b_sock=pbr_gpath["color"])
    # Subtle macro meadow/forest floor variation with dark organic earth under trees
    earth_fac = nt.nodes.new("ShaderNodeMapRange")
    earth_fac.inputs["From Min"].default_value = 0.55
    earth_fac.inputs["From Max"].default_value = 0.80
    earth_fac.clamp = True
    nt.links.new(noise_macro.outputs["Fac"], earth_fac.inputs["Value"])
    grass_col, _ = mix_socket(nt, "RGBA", factor_sock=earth_fac.outputs["Result"], a_sock=grass_col, b_sock=pbr_mud["color"])
    grass_rough, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_moss["rough"], b_sock=pbr_gpath["rough"])
    grass_disp, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_moss["disp"], b_sock=pbr_gpath["disp"])
    grass_nor, _ = mix_socket(nt, "RGBA", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_moss["nor"], b_sock=pbr_gpath["nor"])

    # Fractured rock micro-detail noise + Voronoi cracks for sharp granite/canyon relief
    rock_detail = nt.nodes.new("ShaderNodeTexNoise")
    rock_detail.inputs["Scale"].default_value = 3.2
    rock_detail.inputs["Detail"].default_value = 10.0
    rock_detail.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], rock_detail.inputs["Vector"])

    rock_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    rock_vor.feature = "DISTANCE_TO_EDGE"
    rock_vor.inputs["Scale"].default_value = 1.45
    nt.links.new(tc.outputs["Object"], rock_vor.inputs["Vector"])

    rock_cracks = nt.nodes.new("ShaderNodeMapRange")
    rock_cracks.inputs["From Min"].default_value = 0.0
    rock_cracks.inputs["From Max"].default_value = 0.25
    rock_cracks.clamp = True
    nt.links.new(rock_vor.outputs["Distance"], rock_cracks.inputs["Value"])

    # --- 2. GRANITE / LIMESTONE CLIFF ROCK (BOX-PROJECTED) ---
    rock1_dir = os.path.join(EXTRACTED, "rocky_terrain_02_4k", "textures")
    rock2_dir = os.path.join(EXTRACTED, "rock_ground_02_4k", "textures")
    pbr_rock1 = add_pbr_set(
        nt, tc.outputs["Object"],
        os.path.join(rock1_dir, "rocky_terrain_02_diff_4k.jpg"),
        os.path.join(rock1_dir, "rocky_terrain_02_rough_4k.exr"),
        os.path.join(rock1_dir, "rocky_terrain_02_disp_4k.png"),
        scale=0.14, box=True, rough_bias=0.06, val_mul=0.90
    )
    pbr_rock2 = add_pbr_set(
        nt, tc.outputs["Object"],
        os.path.join(rock2_dir, "rock_ground_02_diff_4k.jpg"),
        os.path.join(rock2_dir, "rock_ground_02_rough_4k.jpg"),
        os.path.join(rock2_dir, "rock_ground_02_disp_4k.png"),
        scale=0.68, rot_deg=41.0, box=True, rough_bias=0.06, val_mul=0.92
    )
    cliff_col, _ = mix_socket(nt, "RGBA", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_rock1["color"], b_sock=pbr_rock2["color"])
    # Darken rock crevices slightly along Voronoi cracks
    cliff_col, _ = mix_socket(nt, "RGBA", factor_val=0.32, a_sock=cliff_col, b_sock=rock_cracks.outputs["Result"], blend_type="MULTIPLY")
    cliff_rough, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_rock1["rough"], b_sock=pbr_rock2["rough"])
    cliff_disp, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_rock1["disp"], b_sock=pbr_rock2["disp"])
    cliff_disp, _ = mix_socket(nt, "FLOAT", factor_val=0.45, a_sock=cliff_disp, b_sock=rock_detail.outputs["Fac"])
    cliff_disp, _ = mix_socket(nt, "FLOAT", factor_val=0.38, a_sock=cliff_disp, b_sock=rock_cracks.outputs["Result"])

    # --- 3. RED-ROCK CANYON SANDSTONE (BOX-PROJECTED) ---
    red1_dir = os.path.join(EXTRACTED, "cracked_red_ground_4k", "textures")
    red2_dir = os.path.join(EXTRACTED, "red_mud_stones_4k", "textures")
    pbr_red1 = add_pbr_set(
        nt, tc.outputs["Object"],
        os.path.join(red1_dir, "cracked_red_ground_diff_4k.jpg"),
        os.path.join(red1_dir, "cracked_red_ground_rough_4k.exr"),
        os.path.join(red1_dir, "cracked_red_ground_disp_4k.png"),
        scale=0.45, box=True, rough_bias=0.12, sat_mul=1.15, val_mul=0.95
    )
    pbr_red2 = add_pbr_set(
        nt, tc.outputs["Object"],
        os.path.join(red2_dir, "red_mud_stones_diff_4k.jpg"),
        os.path.join(red2_dir, "red_mud_stones_rough_4k.jpg"),
        os.path.join(red2_dir, "red_mud_stones_disp_4k.png"),
        scale=0.68, rot_deg=18.0, box=True, rough_bias=0.12, sat_mul=1.15, val_mul=0.95
    )
    canyon_col, _ = mix_socket(nt, "RGBA", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_red1["color"], b_sock=pbr_red2["color"])
    red_strata_col, _ = mix_socket(nt, "RGBA", factor_val=1.0, a_sock=pbr_rock2["color"], b_val=(0.82, 0.42, 0.28, 1.0), blend_type="MULTIPLY")
    canyon_col, _ = mix_socket(nt, "RGBA", factor_sock=slope_land.outputs["Value"], a_sock=canyon_col, b_sock=red_strata_col)
    canyon_col, _ = mix_socket(nt, "RGBA", factor_val=0.25, a_sock=canyon_col, b_sock=rock_cracks.outputs["Result"], blend_type="MULTIPLY")
    canyon_rough, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_red1["rough"], b_sock=pbr_red2["rough"])
    canyon_disp, _ = mix_socket(nt, "FLOAT", factor_sock=slope_land.outputs["Value"], a_sock=pbr_red1["disp"], b_sock=pbr_rock2["disp"])
    canyon_disp, _ = mix_socket(nt, "FLOAT", factor_val=0.45, a_sock=canyon_disp, b_sock=rock_detail.outputs["Fac"])

    # --- 4. SALT FLAT (CRACKED ALKALI CRUST) ---
    salt_dir = os.path.join(EXTRACTED, "mud_cracked_dry_03_4k", "textures")
    pbr_salt = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(salt_dir, "mud_cracked_dry_03_diff_4k.jpg"),
        os.path.join(salt_dir, "mud_cracked_dry_03_rough_4k.exr"),
        os.path.join(salt_dir, "mud_cracked_dry_03_disp_4k.png"),
        os.path.join(salt_dir, "mud_cracked_dry_03_nor_gl_4k.exr"),
        scale=200.0, rough_bias=0.14
    )
    salt_col, _ = mix_socket(nt, "RGBA", factor_val=0.72, a_sock=pbr_salt["color"], b_val=(0.85, 0.83, 0.78, 1.0), blend_type="SCREEN")

    # --- 5. BEACH SAND & UNDERWATER SEABED SAND ---
    beach_dir = os.path.join(EXTRACTED, "aerial_beach_01_4k", "textures")
    sand_dir = os.path.join(EXTRACTED, "sand_01_4k", "textures")
    pbr_beach = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(beach_dir, "aerial_beach_01_diff_4k.jpg"),
        os.path.join(beach_dir, "aerial_beach_01_rough_4k.jpg"),
        os.path.join(beach_dir, "aerial_beach_01_disp_4k.png"),
        os.path.join(beach_dir, "aerial_beach_01_nor_gl_4k.exr"),
        scale=95.0, rough_bias=0.10, val_mul=1.08
    )
    pbr_sand = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(sand_dir, "sand_01_diff_4k.jpg"),
        os.path.join(sand_dir, "sand_01_rough_4k.jpg"),
        os.path.join(sand_dir, "sand_01_disp_4k.png"),
        os.path.join(sand_dir, "sand_01_nor_gl_4k.exr"),
        scale=250.0, rot_deg=23.0, rough_bias=0.10, val_mul=1.10
    )
    beach_col, _ = mix_socket(nt, "RGBA", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_beach["color"], b_sock=pbr_sand["color"])
    beach_rough, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_beach["rough"], b_sock=pbr_sand["rough"])
    beach_disp, _ = mix_socket(nt, "FLOAT", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_beach["disp"], b_sock=pbr_sand["disp"])
    beach_nor, _ = mix_socket(nt, "RGBA", factor_sock=noise_med.outputs["Fac"], a_sock=pbr_beach["nor"], b_sock=pbr_sand["nor"])

    # --- 6. CLEAN ASPHALT HIGHWAYS / ROADS / RUNWAY ---
    asp_dir = os.path.join(EXTRACTED, "aerial_asphalt_01_4k", "textures")
    pbr_asp = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(asp_dir, "aerial_asphalt_01_diff_4k.jpg"),
        os.path.join(asp_dir, "aerial_asphalt_01_rough_4k.jpg"),
        os.path.join(asp_dir, "aerial_asphalt_01_disp_4k.png"),
        os.path.join(asp_dir, "aerial_asphalt_01_nor_gl_4k.exr"),
        scale=160.0, rough_bias=0.05, val_mul=0.68
    )

    # --- 7. URBAN CONCRETE / PORT QUAY / CITY STREETS ---
    conc_dir = os.path.join(POLYHAVEN, "concrete_floor_02", "textures")
    pbr_conc = add_pbr_set(
        nt, tc.outputs["UV"],
        os.path.join(conc_dir, "concrete_floor_02_diff_2k.jpg"),
        os.path.join(conc_dir, "concrete_floor_02_rough_2k.jpg"),
        os.path.join(conc_dir, "concrete_floor_02_disp_2k.png"),
        os.path.join(conc_dir, "concrete_floor_02_nor_gl_2k.exr"),
        scale=200.0, rough_bias=0.08, val_mul=0.88
    )

    road_col, _ = mix_socket(nt, "RGBA", factor_sock=conc_tex.outputs["Color"], a_sock=pbr_asp["color"], b_sock=pbr_conc["color"])
    road_rough, _ = mix_socket(nt, "FLOAT", factor_sock=conc_tex.outputs["Color"], a_sock=pbr_asp["rough"], b_sock=pbr_conc["rough"])
    road_disp, _ = mix_socket(nt, "FLOAT", factor_sock=conc_tex.outputs["Color"], a_sock=pbr_asp["disp"], b_sock=pbr_conc["disp"])
    road_nor, _ = mix_socket(nt, "RGBA", factor_sock=conc_tex.outputs["Color"], a_sock=pbr_asp["nor"], b_sock=pbr_conc["nor"])

    # --- COMPOSITE ALL TERRAIN LAYERS ---
    # Start on neutral cliff rock (NOT grass) and mix grass explicitly via w_grass so roads in canyon/rock never get green outlines!
    col = cliff_col
    rough = cliff_rough
    disp = cliff_disp
    nor = (0.5, 0.5, 1.0, 1.0)
    flat_nor = (0.5, 0.5, 1.0, 1.0)

    # First layer grass explicitly by w_grass
    col, _ = mix_socket(nt, "RGBA", factor_sock=w_grass, a_sock=col, b_sock=grass_col)
    rough, _ = mix_socket(nt, "FLOAT", factor_sock=w_grass, a_sock=rough, b_sock=grass_rough)
    disp, _ = mix_socket(nt, "FLOAT", factor_sock=w_grass, a_sock=disp, b_sock=grass_disp)
    nor, _ = mix_socket(nt, "RGBA", factor_sock=w_grass, a_val=flat_nor, b_sock=grass_nor)

    seabed_mask = nt.nodes.new("ShaderNodeMath")
    seabed_mask.operation = "MAXIMUM"
    seabed_mask.use_clamp = True
    nt.links.new(beach_tex.outputs["Color"], seabed_mask.inputs[0])
    nt.links.new(water_tex.outputs["Color"], seabed_mask.inputs[1])

    for w_sock, layer_col, layer_rough, layer_disp, layer_nor in [
        (w_cliff, cliff_col, cliff_rough, cliff_disp, None),
        (w_canyon, canyon_col, canyon_rough, canyon_disp, None),
        (salt_tex.outputs["Color"], salt_col, pbr_salt["rough"], pbr_salt["disp"], pbr_salt["nor"]),
        (seabed_mask.outputs["Value"], beach_col, beach_rough, beach_disp, beach_nor),
        (w_road_urban, road_col, road_rough, road_disp, road_nor),
    ]:
        col, _ = mix_socket(nt, "RGBA", factor_sock=w_sock, a_sock=col, b_sock=layer_col)
        rough, _ = mix_socket(nt, "FLOAT", factor_sock=w_sock, a_sock=rough, b_sock=layer_rough)
        disp, _ = mix_socket(nt, "FLOAT", factor_sock=w_sock, a_sock=disp, b_sock=layer_disp)
        if layer_nor is not None:
            nor, _ = mix_socket(nt, "RGBA", factor_sock=w_sock, a_sock=nor, b_sock=layer_nor)
        else:
            nor, _ = mix_socket(nt, "RGBA", factor_sock=w_sock, a_sock=nor, b_val=flat_nor)

    # Apply Macro AO map (attenuated slightly so shadows stay natural)
    ao_factor, _ = mix_socket(nt, "RGBA", factor_val=0.45, a_val=(1.0, 1.0, 1.0, 1.0), b_sock=ao_tex.outputs["Color"])
    land_col, _ = mix_socket(nt, "RGBA", factor_val=1.0, a_sock=col, b_sock=ao_factor, blend_type="MULTIPLY")

    norm_node = nt.nodes.new("ShaderNodeNormalMap")
    norm_node.space = "TANGENT"
    norm_node.inputs["Strength"].default_value = 0.85
    nt.links.new(nor, norm_node.inputs["Color"])

    land_bump = nt.nodes.new("ShaderNodeBump")
    land_bump.inputs["Strength"].default_value = 0.78
    land_bump.inputs["Distance"].default_value = 0.22
    nt.links.new(disp, land_bump.inputs["Height"])
    nt.links.new(norm_node.outputs["Normal"], land_bump.inputs["Normal"])

    nt.links.new(land_col, bsdf.inputs["Base Color"])
    nt.links.new(rough, bsdf.inputs["Roughness"])
    nt.links.new(land_bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_water_material(name="Solara_Water_PBR", deep_tint=(0.015, 0.085, 0.12), shallow_tint=(0.14, 0.48, 0.54), use_transmission=True):
    """Physical coastal/river/reservoir water shader with real refraction over carved seabed."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Dual-scale wind ripples
    wave1 = nt.nodes.new("ShaderNodeTexNoise")
    wave1.inputs["Scale"].default_value = 1.4
    wave1.inputs["Detail"].default_value = 6.0
    wave1.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], wave1.inputs["Vector"])

    wave2 = nt.nodes.new("ShaderNodeTexNoise")
    wave2.inputs["Scale"].default_value = 5.8
    wave2.inputs["Detail"].default_value = 4.0
    wave2.inputs["Roughness"].default_value = 0.50
    nt.links.new(tc.outputs["Object"], wave2.inputs["Vector"])

    wave_h, _ = mix_socket(nt, "FLOAT", factor_val=0.35, a_sock=wave1.outputs["Fac"], b_sock=wave2.outputs["Fac"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.04
    nt.links.new(wave_h, bump.inputs["Height"])

    if use_transmission:
        # Smoothly blend turquoise coastal transmission -> deep navy ocean at outer edge (radius/box > 250m) so ZERO square seam!
        sep_w = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep_w.inputs["Vector"])
        ax = nt.nodes.new("ShaderNodeMath"); ax.operation = "ABSOLUTE"; nt.links.new(sep_w.outputs["X"], ax.inputs[0])
        ay = nt.nodes.new("ShaderNodeMath"); ay.operation = "ABSOLUTE"; nt.links.new(sep_w.outputs["Y"], ay.inputs[0])
        m_box = nt.nodes.new("ShaderNodeMath"); m_box.operation = "MAXIMUM"
        nt.links.new(ax.outputs["Value"], m_box.inputs[0])
        nt.links.new(ay.outputs["Value"], m_box.inputs[1])
        deep_fac = nt.nodes.new("ShaderNodeMapRange")
        deep_fac.inputs["From Min"].default_value = 240.0
        deep_fac.inputs["From Max"].default_value = 295.0
        deep_fac.clamp = True
        nt.links.new(m_box.outputs["Value"], deep_fac.inputs["Value"])

        w_col, _ = mix_socket(nt, "RGBA", factor_sock=deep_fac.outputs["Result"], a_val=(*shallow_tint, 1.0), b_val=(*deep_tint, 1.0))
        w_trans, _ = mix_socket(nt, "FLOAT", factor_sock=deep_fac.outputs["Result"], a_val=0.72, b_val=0.0)
        nt.links.new(w_col, bsdf.inputs["Base Color"])
        nt.links.new(w_trans, bsdf.inputs["Transmission Weight"])
        bsdf.inputs["Roughness"].default_value = 0.035
        bsdf.inputs["IOR"].default_value = 1.333
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
        bsdf.inputs["Coat Weight"].default_value = 0.25
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    else:
        bsdf.inputs["Base Color"].default_value = (*deep_tint, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.04
        bsdf.inputs["IOR"].default_value = 1.333
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
        bsdf.inputs["Coat Weight"].default_value = 0.30
        bsdf.inputs["Coat Roughness"].default_value = 0.02

    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_water_meshes(structures):
    water_coll = bpy.data.collections.new("Solara_Water")
    bpy.context.scene.collection.children.link(water_coll)

    mat_island_water = build_water_material("Solara_Coastal_Water", deep_tint=(0.012, 0.045, 0.072), shallow_tint=(0.14, 0.45, 0.52), use_transmission=True)
    mat_deep_ocean = build_water_material("Solara_Deep_Ocean", deep_tint=(0.012, 0.045, 0.072), use_transmission=False)

    # 1. Inner Ocean + Harbor Water Plane at Z = 0.35m covering [-300, 300] (seabed dips to -1.6m, land rises above 0.35m!)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=64, y_segments=64, size=300.0)
    for v in bm.verts:
        v.co.z = 0.35
    m_inner = bpy.data.meshes.new("Ocean_Inner_Mesh")
    bm.to_mesh(m_inner)
    bm.free()
    o_inner = bpy.data.objects.new("Water_Ocean_Harbor", m_inner)
    water_coll.objects.link(o_inner)
    o_inner.data.materials.append(mat_island_water)

    # 2. Outer Ocean Horizon Skirt [-300,300] -> [-2600,2600] at Z = 0.35m (opaque deep ocean so fast & zero horizon seam)
    bm2 = bmesh.new()
    inner = 299.9
    outer = 2600.0
    iv = [bm2.verts.new((-inner, -inner, 0.35)), bm2.verts.new((inner, -inner, 0.35)),
          bm2.verts.new((inner, inner, 0.35)), bm2.verts.new((-inner, inner, 0.35))]
    ov = [bm2.verts.new((-outer, -outer, 0.35)), bm2.verts.new((outer, -outer, 0.35)),
          bm2.verts.new((outer, outer, 0.35)), bm2.verts.new((-outer, outer, 0.35))]
    for i in range(4):
        j = (i + 1) % 4
        bm2.faces.new((ov[i], ov[j], iv[j], iv[i]))
    m_outer = bpy.data.meshes.new("Ocean_Horizon_Mesh")
    bm2.to_mesh(m_outer)
    bm2.free()
    o_outer = bpy.data.objects.new("Water_Ocean_Horizon", m_outer)
    water_coll.objects.link(o_outer)
    o_outer.data.materials.append(mat_deep_ocean)

    # 3. NW Reservoir Water Sheet at Z = 18.2m (bounded within NW reservoir gorge behind the dam!)
    # X: [-165, -45], Y: [120, 225] (where dam sits around Y=120..135; terrain rises above 18.2m around basin walls!)
    bm3 = bmesh.new()
    # Polygon tightly bounded behind the dam curve & north bridge
    res_poly = [
        (-155, 220), (-65, 220), (-55, 165), (-65, 132), (-100, 128), (-132, 118), (-155, 150)
    ]
    rv = [bm3.verts.new((x, y, 18.2)) for (x, y) in res_poly]
    bm3.faces.new(rv)
    bmesh.ops.subdivide_edges(bm3, edges=bm3.edges[:], cuts=8, use_grid_fill=True)
    m_res = bpy.data.meshes.new("Reservoir_Water_Mesh")
    bm3.to_mesh(m_res)
    bm3.free()
    o_res = bpy.data.objects.new("Water_NW_Reservoir", m_res)
    water_coll.objects.link(o_res)
    o_res.data.materials.append(mat_island_water)

    # 4. River Water Ribbon descending smoothly along river_ribbon polyline
    pts = structures["river_ribbon"]
    bm4 = bmesh.new()
    left_vs = []
    right_vs = []
    for i, p in enumerate(pts):
        pos = mathutils.Vector((p["wx"], p["wy"], p["wz"]))
        if i < len(pts) - 1:
            tang = mathutils.Vector((pts[i + 1]["wx"] - p["wx"], pts[i + 1]["wy"] - p["wy"], 0.0)).normalized()
        else:
            tang = mathutils.Vector((p["wx"] - pts[i - 1]["wx"], p["wy"] - pts[i - 1]["wy"], 0.0)).normalized()
        side = mathutils.Vector((-tang.y, tang.x, 0.0)) * (p["half_w"] * 1.45)
        left_vs.append(bm4.verts.new(pos + side))
        right_vs.append(bm4.verts.new(pos - side))
    for i in range(len(pts) - 1):
        bm4.faces.new((left_vs[i], right_vs[i], right_vs[i + 1], left_vs[i + 1]))
    m_riv = bpy.data.meshes.new("River_Water_Mesh")
    bm4.to_mesh(m_riv)
    bm4.free()
    o_riv = bpy.data.objects.new("Water_River_Ribbon", m_riv)
    water_coll.objects.link(o_riv)
    o_riv.data.materials.append(mat_island_water)


def setup_world_and_lighting():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Solara_Sky_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(125.0))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])

    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = load_image(os.path.join(POLYHAVEN, "qwantani_morning_puresky_2k.exr"), "Linear Rec.709")
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.35


def add_camera(name, loc, target, lens=35.0):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start = 0.3
    cd.clip_end = 10000.0
    cam = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (mathutils.Vector(target) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return cam


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with open(os.path.join(KIT, "solara_structures.json"), "r", encoding="utf-8") as f:
        structures = json.load(f)

    terrain = build_refined_terrain_mesh(os.path.join(KIT, "solara_heightmap_refined.npy"), res=1024)
    mat_terrain = build_pure_pbr_terrain_material()
    terrain.data.materials.append(mat_terrain)

    build_water_meshes(structures)
    setup_world_and_lighting()

    cam_hero = add_camera("Cam_Hero_SE", (345.0, -375.0, 195.0), (0.0, 10.0, 15.0), lens=35.0)
    cam_top = add_camera("Cam_TopDown", (0.0, 0.0, 680.0), (0.0, 0.0, 0.0), lens=35.0)
    cam_canyon = add_camera("Cam_Canyon_Dam", (-235.0, -30.0, 88.0), (-65.0, 105.0, 18.0), lens=38.0)
    cam_harbor = add_camera("Cam_Harbor_City", (205.0, -235.0, 68.0), (85.0, -110.0, 8.0), lens=35.0)
    cam_closeup = add_camera("Cam_Closeup_Forest", (65.0, -35.0, 26.0), (30.0, 45.0, 19.0), lens=42.0)
    bpy.context.scene.camera = cam_hero

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    for ct in ("OPTIX", "CUDA"):
        try:
            prefs.preferences.compute_device_type = ct
            prefs.preferences.get_devices()
            if any(d.type == ct for d in prefs.preferences.devices):
                for d in prefs.preferences.devices:
                    d.use = True
                scene.cycles.device = "GPU"
                break
        except Exception:
            pass
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 32
    scene.render.resolution_x = 1152
    scene.render.resolution_y = 648
    scene.render.image_settings.file_format = "PNG"

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print("SAVED TERRAIN+WATER:", OUT_BLEND)

    if "--no-render" not in os.sys.argv:
        for cam, fn in [(cam_hero, "stage2_hero.png"), (cam_harbor, "stage2_harbor.png"), (cam_canyon, "stage2_canyon.png")]:
            scene.camera = cam
            scene.render.filepath = os.path.join(SCRATCH, fn)
            bpy.ops.render.render(write_still=True)
            print("RENDERED:", fn)


if __name__ == "__main__":
    main()
