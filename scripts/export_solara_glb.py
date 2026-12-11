import os
import sys
import time
import bpy

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
OUT_GLB = os.path.join(GAMEMAP, "solara_island_scene.glb")
SCRATCH = os.path.join(SCRIPTS_DIR, "_build_previews")
os.makedirs(SCRATCH, exist_ok=True)

t0 = time.time()
terrain = bpy.data.objects["Solara_Terrain"]

# Ensure cycles OPTIX/CUDA/CPU for fast deterministic bake
scene = bpy.context.scene
scene.render.engine = "CYCLES"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type != "CPU")
    scene.cycles.device = "GPU"
except Exception as e:
    print("GPU fallback:", e)
    scene.cycles.device = "CPU"

scene.cycles.samples = 4
scene.cycles.use_denoising = False
scene.cycles.bake_type = "DIFFUSE"

# Temporarily disable Geometry Nodes scatter during bake so self-ray/eval is clean
gn_mods = [m for m in terrain.modifiers if m.type == "NODES"]
for m in gn_mods:
    m.show_viewport = False
    m.show_render = False

# Select only Solara_Terrain
bpy.ops.object.select_all(action="DESELECT")
terrain.select_set(True)
bpy.context.view_layer.objects.active = terrain

orig_mat = terrain.data.materials[0]
nt = orig_mat.node_tree

def bake_pass(img_name, width, height, bake_type, colorspace, pass_filter=None, file_fmt="PNG", filepath=None):
    img = bpy.data.images.new(img_name, width=width, height=height, alpha=False)
    img.colorspace_settings.name = colorspace
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node
    for n in nt.nodes:
        n.select = (n == tex_node)

    scene.render.bake.use_clear = True
    scene.render.bake.margin = 4
    kwargs = {"type": bake_type}
    if pass_filter is not None:
        kwargs["pass_filter"] = pass_filter
    t_b = time.time()
    bpy.ops.object.bake(**kwargs)
    print(f"Baked {bake_type} {width}x{height} in {time.time()-t_b:.1f}s")
    if filepath:
        img.filepath_raw = filepath
        img.file_format = file_fmt
        if file_fmt == "JPEG":
            scene.render.image_settings.quality = 90
        img.save()
    nt.nodes.remove(tex_node)
    return img

img_diff_path = os.path.join(SCRATCH, "glb_bake_albedo.jpg")
img_rough_path = os.path.join(SCRATCH, "glb_bake_rough.png")
img_norm_path = os.path.join(SCRATCH, "glb_bake_normal.png")

img_diff = bake_pass("GLB_Albedo", 4096, 4096, "DIFFUSE", "sRGB", pass_filter={"COLOR"}, file_fmt="JPEG", filepath=img_diff_path)
img_rough = bake_pass("GLB_Rough", 2048, 2048, "ROUGHNESS", "Non-Color", file_fmt="PNG", filepath=img_rough_path)
img_norm = bake_pass("GLB_Norm", 2048, 2048, "NORMAL", "Non-Color", file_fmt="PNG", filepath=img_norm_path)

# Reload saved compressed images so glTF embeds compact JPEG/PNG cleanly
bpy.data.images.remove(img_diff)
bpy.data.images.remove(img_rough)
bpy.data.images.remove(img_norm)

img_diff = bpy.data.images.load(img_diff_path)
img_diff.colorspace_settings.name = "sRGB"
img_rough = bpy.data.images.load(img_rough_path)
img_rough.colorspace_settings.name = "Non-Color"
img_norm = bpy.data.images.load(img_norm_path)
img_norm.colorspace_settings.name = "Non-Color"

# Replace terrain material with clean glTF-compatible Principled BSDF
gltf_mat = bpy.data.materials.new("Solara_Terrain_GLTF")
gltf_mat.use_nodes = True
gnt = gltf_mat.node_tree
gnt.nodes.clear()
out_n = gnt.nodes.new("ShaderNodeOutputMaterial")
bsdf = gnt.nodes.new("ShaderNodeBsdfPrincipled")
gnt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

t_col = gnt.nodes.new("ShaderNodeTexImage")
t_col.image = img_diff
gnt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

t_rgh = gnt.nodes.new("ShaderNodeTexImage")
t_rgh.image = img_rough
gnt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

t_nrm = gnt.nodes.new("ShaderNodeTexImage")
t_nrm.image = img_norm
nrm_map = gnt.nodes.new("ShaderNodeNormalMap")
nrm_map.inputs["Strength"].default_value = 0.85
gnt.links.new(t_nrm.outputs["Color"], nrm_map.inputs["Color"])
gnt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

terrain.data.materials[0] = gltf_mat

# Simplify procedural Arch / Water materials so glTF gets clean solid colors
def simplify_mat(mat_name, base_rgba, metallic=None, roughness=None, alpha=None):
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.use_nodes:
        return
    pnt = mat.node_tree
    pbsdf = next((n for n in pnt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not pbsdf:
        return
    # Remove links into Base Color and set clean RGBA
    for l in list(pnt.links):
        if l.to_node == pbsdf and l.to_socket.name in ("Base Color", "Roughness", "Normal", "Metallic"):
            pnt.links.remove(l)
    pbsdf.inputs["Base Color"].default_value = base_rgba
    if metallic is not None:
        pbsdf.inputs["Metallic"].default_value = metallic
    if roughness is not None:
        pbsdf.inputs["Roughness"].default_value = roughness
    if alpha is not None:
        pbsdf.inputs["Alpha"].default_value = alpha
        mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else "HASHED"

simplify_mat("Solara_Coastal_Water", (0.025, 0.16, 0.21, 1.0), metallic=0.05, roughness=0.06)
simplify_mat("Solara_Deep_Ocean", (0.012, 0.055, 0.095, 1.0), metallic=0.05, roughness=0.07)
simplify_mat("Arch_Glass_Facade", (0.07, 0.14, 0.19, 1.0), metallic=0.35, roughness=0.12)
simplify_mat("Arch_Asphalt", (0.12, 0.12, 0.13, 1.0), metallic=0.0, roughness=0.82)
simplify_mat("Arch_Concrete", (0.52, 0.51, 0.49, 1.0), metallic=0.0, roughness=0.78)
simplify_mat("Arch_Concrete_Dark", (0.31, 0.30, 0.29, 1.0), metallic=0.0, roughness=0.80)
simplify_mat("Arch_Concrete_Warm", (0.60, 0.56, 0.50, 1.0), metallic=0.0, roughness=0.75)

# Also inspect remaining Arch_* mats so none have procedural Base Color links
for m in bpy.data.materials:
    if m.name.startswith("Arch_") and m.use_nodes:
        pbsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if pbsdf and pbsdf.inputs["Base Color"].is_linked:
            print("Unlinking procedural Base Color on:", m.name)
            for l in list(m.node_tree.links):
                if l.to_node == pbsdf and l.to_socket.name == "Base Color":
                    # keep default value if reasonable, else inspect colorramp
                    from_n = l.from_node
                    if from_n.type == "VALTORGB" and len(from_n.color_ramp.elements) > 0:
                        els = from_n.color_ramp.elements
                        col = els[len(els)//2].color
                        pbsdf.inputs["Base Color"].default_value = tuple(col)
                    m.node_tree.links.remove(l)

# Check if GN gpu instancing works & stays compact: first select Terrain + Water + Architecture
bpy.ops.object.select_all(action="DESELECT")
export_objs = [terrain]
for col_name in ("Solara_Water", "Solara_Architecture"):
    col = bpy.data.collections.get(col_name)
    if col:
        for o in col.objects:
            if o.type == "MESH":
                export_objs.append(o)

for o in export_objs:
    o.hide_viewport = False
    o.hide_set(False)
    o.select_set(True)

# Re-enable GN modifier? Wait: test without GN scatter first to verify terrain+water+arch GLB cleanly,
# then test with export_gpu_instances=True if Blender 5.1 exports GN instances compactly!
bpy.ops.export_scene.gltf(
    filepath=OUT_GLB,
    export_format="GLB",
    use_selection=True,
    export_apply=True,
    export_materials="EXPORT",
    export_image_format="AUTO",
    export_jpeg_quality=90,
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=6,
    export_normals=True,
    export_texcoords=True,
    export_tangents=False,
    export_cameras=False,
    export_lights=False,
    export_animations=False,
)

sz = os.path.getsize(OUT_GLB)
print(f"Exported {OUT_GLB}: {sz / (1024*1024):.2f} MiB ({sz} bytes) in {time.time()-t0:.1f}s")
