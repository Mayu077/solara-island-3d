# Solara Island 3D — Complete PBR Terrain, Architecture & Biome Scene

A complete open-world 3D island environment built in **Blender 5.1** from the `solara_terrain_kit` heightfield/masks, pure procedural 4K PBR terrain shading (no baked satellite photo), physical 3D ocean/river/reservoir water, full 3D island architecture, and `40,365` Geometry Nodes foliage & scatter instances.

---

## Showcase Renders (`renders/`)

| Hero Coastal View | Harbor & Downtown Skyline |
| :---: | :---: |
| ![Solara Hero](renders/solara_hero.png) | ![Harbor City](renders/solara_harbor_city.png) |

| Container Port Terminal | Red Canyon, Dam & Airstrip | Forest & Coastal Slope Closeup |
| :---: | :---: | :---: |
| ![Port Terminal](renders/solara_port_terminal.png) | ![Canyon Airstrip](renders/solara_canyon_airstrip.png) | ![Forest Closeup](renders/solara_forest_closeup.png) |

---

## What's Included

| Path | Description | Size |
| :--- | :--- | :--- |
| `solara_terrain_scene.blend` | Complete Blender 5.1 scene (relative `//` texture links, Cycles + Geometry Nodes scatter, lighting & 6 cameras) | `39.78 MiB` |
| `solara_island_scene.glb` | Combined Draco-compressed glTF 2.0 export (Terrain + Water + All Architecture with Cycles-baked 4K albedo / 2K roughness & normal maps) | `32.65 MiB` |
| `solara_terrain_mesh.glb` | Base sculpted terrain mesh | `3.85 MiB` |
| `caldera_terrabanana_mesh.glb` | Original TerraBanana caldera mesh | `3.85 MiB` |
| `solara_terrain_kit/` | Source 16-bit heightmap, RGBA splatmap, water/foliage/AO maps + refined elevation arrays, masks & `solara_structures.json` (`18` files + `solara_terrain_kit.zip`) | `23.99 MB` (+ `3.91 MB` zip) |
| `renders/` | 5 final `1280x720` Cycles OPTIX renders (`solara_*.png`) + 4 early pre-refinement renders (`final_*.png`) | `14.66 MB` |
| `solara_custom_trees/` | Custom botanical foliage spray textures (`pine_spray_*.png`, `oak_twig_*.png`) | `0.16 MB` |
| `extracted_assets/` | 24 unpacked 4K PBR terrain, road, sand, cliff, grass, boulder, and deadwood texture/asset packs | `1.80 GB` |
| `polyhaven_cc0/` | Poly Haven CC0 concrete materials, `qwantani_morning_puresky_2k.exr` sky HDRI, and supplemental foliage packs | `299.17 MB` |
| `scripts/` | Reproducible Python & Blender build pipeline scripts | — |

> **Raw Source Archives (`.zip` / `.blend.zip`)**: All raw texture archives (~`4.49 GB` total, several exceeding GitHub's `100 MiB` per-file Git limit) are hosted cleanly as downloadable release assets on [`v1.0-assets`](https://github.com/Mayu077/solara-island-3d/releases/tag/v1.0-assets).

---

## Scene Breakdown

- **Refined 1024x1024 Terrain (`Solara_Terrain`)**:
  - `600m x 600m` scene scale (`1:10` of the `6000m x 6000m` / `0-650m` spec in `solara_terrain_kit/README.txt`).
  - Elevation carving & flattening for rivers, reservoir gorge, canyon airstrip, observatory plateau, coastal marina cove, harbor quay, and bridge abutments without losing natural ridge detail.
  - Pure 4K PBR shader (`Solara_Terrain_PBR`) blending moss/grassland, coastal beaches, craggy cliffs, red canyon rock/sand, salt flats, worn/clean asphalt highways, and concrete urban ground — zero satellite albedo texture baked into the ground shader.
- **Physical 3D Water (`Solara_Water`)**:
  - Separate meshes for harbor/coastal ocean (`Water_Ocean_Harbor`), distant horizon ocean (`Water_Ocean_Horizon`), northwest canyon reservoir (`Water_NW_Reservoir`), and winding river ribbon (`Water_River_Ribbon`).
- **3D Architecture (`Solara_Architecture`)**:
  - `Solara_Bridges`, `Solara_Hydro_Dam`, `Solara_Observatory`, `Solara_Airstrip`, `Solara_City_Downtown` (39 extracted downtown structures), `Solara_City_Residential` (104 suburban + 49 coastal houses), `Solara_Port_Terminal` (cranes, ships, shipping containers, quay), and `Solara_Marina_Boats`.
- **Biome Foliage & Scatter (`Solara_Island_Scatter_Refined`)**:
  - `40,365` Geometry Nodes instances across 7 prototype collections (`Proto_Pines`, `Proto_Broadleaf`, `Proto_Shrubs`, `Proto_Grass`, `Proto_Boulders_Granite`, `Proto_Boulders_Canyon`, `Proto_Deadwood`), masked cleanly away from water, bridges, airstrip, city, and port footprints.

---

## Rebuilding from Scripts

Requires **Blender 5.1+** and Python packages in [`scripts/requirements.txt`](scripts/requirements.txt) for step 1:

```bash
# 1. Generate refined terrain heightmap, splat/foliage masks, and solara_structures.json
pip install -r scripts/requirements.txt
python scripts/refine_solara_terrain.py

# 2. Build terrain mesh, PBR shader, physical water, and HDRI lighting in Blender
blender -b --factory-startup --python scripts/build_solara_terrain_and_water.py

# 3. Generate bridges, dam, observatory, airstrip, downtown, suburban/coastal housing, port & marina
blender -b solara_terrain_scene.blend --python scripts/build_solara_architecture.py

# 4. Build Geometry Nodes scatter (40,365 instances), save .blend, and render showcase views
blender -b solara_terrain_scene.blend --python scripts/add_scatter_final.py

# Optional: Bake Cycles terrain maps and export combined Draco GLB (solara_island_scene.glb)
blender -b solara_terrain_scene.blend --python scripts/export_solara_glb.py
```

---

## Credits & Licenses

- **Terrain Kit & Layout**: Traced & sculpted with TerraBanana from the Solara Island heightmap/splatmap kit.
- **CC0 PBR Materials, Foliage & HDRI**: [Poly Haven](https://polyhaven.com/) (CC0).
