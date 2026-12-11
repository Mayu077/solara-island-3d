import os
import sys
import math
import bpy
from mathutils import Vector

SCRATCH = os.path.dirname(os.path.abspath(__file__))
if SCRATCH not in sys.path:
    sys.path.insert(0, SCRATCH)
import test_custom_trees as tct
import add_foliage_and_scatter as afs

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
KIT = os.path.join(GAMEMAP, "solara_terrain_kit")
EXTRACTED = os.path.join(GAMEMAP, "extracted_assets")
TREE_TEX = os.path.join(GAMEMAP, "solara_custom_trees")
SCENE_BLEND = os.path.join(GAMEMAP, "solara_terrain_scene.blend")


def build_scatter_refined(terrain, colls):
    ng = bpy.data.node_groups.new("Solara_Island_Scatter_Refined", "GeometryNodeTree")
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

    # Refined masks (zero trees in water, city, port, airstrip, or bridges!)
    img_tree = afs.load_img_gn(os.path.join(KIT, "solara_tree_mask_refined.png"), "Non-Color")
    img_grass = afs.load_img_gn(os.path.join(KIT, "solara_grass_mask_refined.png"), "Non-Color")
    img_water = afs.load_img_gn(os.path.join(KIT, "solara_water_mask_refined.png"), "Non-Color")
    img_splat = afs.load_img_gn(os.path.join(KIT, "solara_splatmap_refined.png"), "Non-Color", "CHANNEL_PACKED")
    img_beach = afs.load_img_gn(os.path.join(KIT, "solara_beach_sand_mask.png"), "Non-Color")

    tree_col, _ = afs.gn_image(nt, img_tree, uv_sock)
    grass_col, _ = afs.gn_image(nt, img_grass, uv_sock)
    water_col, _ = afs.gn_image(nt, img_water, uv_sock)
    splat_col, splat_alpha = afs.gn_image(nt, img_splat, uv_sock)
    beach_col, _ = afs.gn_image(nt, img_beach, uv_sock)

    sep_splat = nt.nodes.new("FunctionNodeSeparateColor")
    nt.links.new(splat_col, sep_splat.inputs["Color"])
    splat_g = sep_splat.outputs["Green"]
    splat_b = sep_splat.outputs["Blue"]
    splat_a = splat_alpha

    not_water = afs.gn_map_range(nt, water_col, 0.04, 0.16, 1.0, 0.0)
    not_road = afs.gn_map_range(nt, splat_a, 0.05, 0.18, 1.0, 0.0)
    not_beach = afs.gn_map_range(nt, beach_col, 0.15, 0.35, 1.0, 0.0)
    not_canyon = afs.gn_map_range(nt, splat_b, 0.18, 0.40, 1.0, 0.0)
    valid_land = afs.gn_math(nt, "MULTIPLY", not_water, not_road, clamp=True)
    valid_green = afs.gn_math(nt, "MULTIPLY", valid_land, afs.gn_math(nt, "MULTIPLY", not_beach, not_canyon, clamp=True), clamp=True)

    slope_tree = afs.gn_map_range(nt, nz_sock, 0.62, 0.78, 0.0, 1.0)
    slope_grass = afs.gn_map_range(nt, nz_sock, 0.72, 0.86, 0.0, 1.0)
    slope_log = afs.gn_map_range(nt, nz_sock, 0.84, 0.94, 0.0, 1.0)

    pine_elev = afs.gn_map_range(nt, z_sock, 9.0, 17.0, 0.15, 1.0)
    oak_elev = afs.gn_map_range(nt, z_sock, 13.0, 24.0, 1.0, 0.12)
    above_sea = afs.gn_map_range(nt, z_sock, 0.8, 2.0, 0.0, 1.0)

    tree_base = afs.gn_math(nt, "MULTIPLY", afs.gn_map_range(nt, tree_col, 0.12, 0.48, 0.0, 1.0), afs.gn_math(nt, "MULTIPLY", valid_green, slope_tree, clamp=True), clamp=True)
    tree_base = afs.gn_math(nt, "MULTIPLY", tree_base, above_sea, clamp=True)

    pine_dens = afs.gn_math(nt, "MULTIPLY", tree_base, pine_elev, clamp=True)
    oak_dens = afs.gn_math(nt, "MULTIPLY", tree_base, oak_elev, clamp=True)

    shrub_raw = afs.gn_math(nt, "ADD", afs.gn_math(nt, "MULTIPLY", tree_col, b_val=0.85), afs.gn_math(nt, "MULTIPLY", grass_col, b_val=0.35), clamp=True)
    shrub_dens = afs.gn_math(nt, "MULTIPLY", shrub_raw, afs.gn_math(nt, "MULTIPLY", valid_green, slope_grass, clamp=True), clamp=True)

    grass_dens = afs.gn_math(nt, "MULTIPLY", afs.gn_map_range(nt, grass_col, 0.20, 0.85, 0.0, 1.0), afs.gn_math(nt, "MULTIPLY", valid_green, slope_grass, clamp=True), clamp=True)

    boulder_slope = afs.gn_math(nt, "MULTIPLY", afs.gn_map_range(nt, nz_sock, 0.48, 0.68, 0.0, 1.0), afs.gn_map_range(nt, nz_sock, 0.82, 0.96, 1.0, 0.15), clamp=True)
    boulder_gate = afs.gn_math(nt, "MULTIPLY", valid_land, afs.gn_math(nt, "MULTIPLY", not_beach, afs.gn_math(nt, "MULTIPLY", above_sea, boulder_slope, clamp=True), clamp=True), clamp=True)
    granite_dens = afs.gn_math(nt, "MULTIPLY", afs.gn_math(nt, "MULTIPLY", splat_g, not_canyon, clamp=True), boulder_gate, clamp=True)
    canyon_boulder_dens = afs.gn_math(nt, "MULTIPLY", afs.gn_math(nt, "MULTIPLY", splat_b, b_val=0.70, clamp=True), boulder_gate, clamp=True)

    dead_dens = afs.gn_math(nt, "MULTIPLY", tree_base, slope_log, clamp=True)

    inst_pines = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["pines"], pine_dens, dist_min=0.90, density_max=1.10, seed=11, scale_min=0.25, scale_max=0.48, align_normal=0.06, z_sink=-0.04, pitch_jitter=0.06)
    inst_oaks = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["broadleaf"], oak_dens, dist_min=1.00, density_max=0.80, seed=22, scale_min=0.24, scale_max=0.45, align_normal=0.06, z_sink=-0.04, pitch_jitter=0.07)
    inst_shrubs = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["shrubs"], shrub_dens, dist_min=1.40, density_max=0.20, seed=33, scale_min=0.24, scale_max=0.45, align_normal=0.25, z_sink=-0.03, pitch_jitter=0.12)
    inst_grass = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["grass"], grass_dens, dist_min=0.75, density_max=0.75, seed=44, scale_min=0.55, scale_max=1.08, align_normal=0.65, z_sink=-0.015, pitch_jitter=0.14)
    inst_boulders_g = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["boulders_granite"], granite_dens, dist_min=2.45, density_max=0.075, seed=55, scale_min=0.22, scale_max=0.60, align_normal=0.45, z_sink=-0.07, pitch_jitter=0.28)
    inst_boulders_c = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["boulders_canyon"], canyon_boulder_dens, dist_min=2.45, density_max=0.075, seed=59, scale_min=0.22, scale_max=0.60, align_normal=0.45, z_sink=-0.07, pitch_jitter=0.28)
    inst_dead = afs.build_scatter_layer(nt, g_in.outputs["Geometry"], colls["deadwood"], dead_dens, dist_min=5.20, density_max=0.025, seed=66, scale_min=0.24, scale_max=0.42, align_normal=0.95, z_sink=-0.04, pitch_jitter=0.05)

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

    proto_root = afs.get_or_create_collection("Solara_Prototypes", exclude=True)
    # Clear old proto objects if re-running
    for ch in list(proto_root.children):
        for o in list(ch.objects):
            bpy.data.objects.remove(o, do_unlink=True)
    c_pines = afs.get_or_create_collection("Proto_Pines", parent=proto_root)
    c_broad = afs.get_or_create_collection("Proto_Broadleaf", parent=proto_root)
    c_shrubs = afs.get_or_create_collection("Proto_Shrubs", parent=proto_root)
    c_grass = afs.get_or_create_collection("Proto_Grass", parent=proto_root)
    c_boulders_g = afs.get_or_create_collection("Proto_Boulders_Granite", parent=proto_root)
    c_boulders_c = afs.get_or_create_collection("Proto_Boulders_Canyon", parent=proto_root)
    c_dead = afs.get_or_create_collection("Proto_Deadwood", parent=proto_root)

    bark_mat = tct.make_bark_material()
    pine_mat = tct.make_twig_material("Solara_Pine_Twig", os.path.join(TREE_TEX, "pine_spray_diff.png"), os.path.join(TREE_TEX, "pine_spray_alpha.png"), os.path.join(TREE_TEX, "pine_spray_bump.png"), rough_val=0.56, hue_spread=0.025)
    oak_mat = tct.make_twig_material("Solara_Oak_Twig", os.path.join(TREE_TEX, "oak_twig_diff.png"), os.path.join(TREE_TEX, "oak_twig_alpha.png"), os.path.join(TREE_TEX, "oak_twig_bump.png"), rough_val=0.50, hue_spread=0.038)

    for o in [afs.build_pine_dense("Solara_Pine_01", 101, 4.4, bark_mat, pine_mat), afs.build_pine_dense("Solara_Pine_02", 202, 3.8, bark_mat, pine_mat), afs.build_pine_dense("Solara_Pine_03", 303, 3.3, bark_mat, pine_mat)]:
        c_pines.objects.link(o)
    for o in [afs.build_oak_domed("Solara_Oak_01", 401, 3.5, 1.05, bark_mat, oak_mat), afs.build_oak_domed("Solara_Oak_02", 502, 3.0, 1.12, bark_mat, oak_mat), afs.build_cypress_tree("Solara_Cypress_01", 603, 4.0, bark_mat, pine_mat)]:
        c_broad.objects.link(o)
    for o in [afs.build_shrub_bush("Solara_Bush_01", 701, 1.1, bark_mat, oak_mat), afs.build_shrub_bush("Solara_Bush_02", 802, 0.85, bark_mat, oak_mat)]:
        c_shrubs.objects.link(o)

    afs.append_objects_from_blend(os.path.join(EXTRACTED, "boulder_01_4k", "boulder_01_4k.blend"), ["boulder_01_LOD3"], c_boulders_g)
    afs.append_objects_from_blend(os.path.join(EXTRACTED, "namaqualand_boulder_02_4k", "namaqualand_boulder_02_4k.blend"), ["namaqualand_boulder_02_LOD3"], c_boulders_c)
    afs.append_objects_from_blend(os.path.join(EXTRACTED, "namaqualand_boulder_03_4k", "namaqualand_boulder_03_4k.blend"), ["namaqualand_boulder_03_LOD3"], c_boulders_c)
    afs.append_objects_from_blend(os.path.join(EXTRACTED, "dead_tree_trunk_02_4k", "dead_tree_trunk_02_4k.blend"), ["dead_tree_trunk_02_LOD3"], c_dead)
    afs.append_objects_from_blend(os.path.join(EXTRACTED, "grass_medium_01_4k", "grass_medium_01_4k.blend"), ["grass_medium_01_large_a_LOD2", "grass_medium_01_large_b_LOD2", "grass_medium_01_tall_a_LOD2"], c_grass)
    afs.append_objects_from_blend(os.path.join(EXTRACTED, "grass_medium_02_4k", "grass_medium_02_4k.blend"), ["grass_medium_02_c", "grass_medium_02_d"], c_grass)
    afs.append_objects_from_blend(os.path.join(EXTRACTED, "weed_plant_02_4k", "weed_plant_02_4k.blend"), ["weed_plant_02_a_LOD2", "weed_plant_02_b_LOD2"], c_grass)

    terrain = bpy.data.objects["Solara_Terrain"]
    for m in list(terrain.modifiers):
        if m.name == "Solara_Scatter":
            terrain.modifiers.remove(m)

    colls = {"pines": c_pines, "broadleaf": c_broad, "shrubs": c_shrubs, "grass": c_grass, "boulders_granite": c_boulders_g, "boulders_canyon": c_boulders_c, "deadwood": c_dead}
    build_scatter_refined(terrain, colls)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    inst_counts = {}
    for inst in depsgraph.object_instances:
        if inst.is_instance:
            nm = inst.object.name
            inst_counts[nm] = inst_counts.get(nm, 0) + 1
    print("TOTAL INSTANCES:", sum(inst_counts.values()))
    for k, v in sorted(inst_counts.items()):
        print(f"  {k}: {v}")

    try:
        bpy.ops.file.make_paths_relative()
    except Exception as e:
        print("make_paths_relative warning:", e)
    bpy.ops.wm.save_as_mainfile(filepath=SCENE_BLEND)
    print("SAVED FINAL SCENE:", SCENE_BLEND)

    rdir = os.path.join(GAMEMAP, "renders")
    os.makedirs(rdir, exist_ok=True)
    scene.cycles.samples = 40
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    for cam_name, out_name in [
        ("Cam_Hero_SE", "solara_hero.png"),
        ("Cam_Harbor_City", "solara_harbor_city.png"),
        ("Cam_Port_Terminal", "solara_port_terminal.png"),
        ("Cam_Canyon_Dam", "solara_canyon_airstrip.png"),
        ("Cam_Closeup_Forest", "solara_forest_closeup.png"),
    ]:
        scene.camera = bpy.data.objects[cam_name]
        scene.render.filepath = os.path.join(rdir, out_name)
        bpy.ops.render.render(write_still=True)
        print("RENDERED:", out_name)


if __name__ == "__main__":
    main()
