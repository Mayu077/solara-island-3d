SOLARA — 6 km x 6 km Open-World Terrain Kit
============================================
Generated with the Nano Banana 3 -> AAA Splatmap Terrain Pipeline.

World Scale Specification:
- Horizontal Extent: 6,000 m x 6,000 m (36 km^2)
- Vertical Elevation Range: 0 m (Sea Level) to 650 m (Mount Solara Summit)
- Resolution: 2048 x 2048 px (~2.93 m/px macro DEM; pair with tiled 4m PBR materials)

Files Included:
1. solara_heightmap_16bit.png  - 16-bit grayscale DEM for UE5 Landscape / Blender Displace / Three.js
2. solara_splatmap_rgba.png    - RGBA Biome Weight Map:
     R = Lush Grass / Meadows / Forest Floor
     G = Granite / Limestone Cliff Rock
     B = Red-Rock Canyon Sandstone / Beaches
     A = Paved Highways / Roads / Bridges / Urban Concrete
3. solara_water_mask.png       - Ocean, Harbor Bay, River, and Hydro Reservoir mask
4. solara_foliage_density.png  - Auto-masked Foliage / Tree PCG scatter map (avoids roads, water, cliffs)
5. solara_ao_map.png           - Horizon-based macro Ambient Occlusion
6. solara_satellite_albedo.jpg - Master macro color tint / minimap reference

Unreal Engine 5 Import Tips:
- Landscape Scale: X = 293.0, Y = 293.0, Z = 127.0 (gives ~6 km x 6 km x 650 m)
- Split solara_splatmap_rgba.png channels into Landscape Layer Weightmaps.
- Drive PCG Forest/Grass Spawners with solara_foliage_density.png.

Blender Import Tips:
- Add Plane scaled to 6000m x 6000m, Subdivide (or Adaptive Subdivision), Displace Modifier with solara_heightmap_16bit.png (Strength = 650m).
- Use solara_splatmap_rgba.png with Separate Color to mix your seamless PBR materials, and Geometry Nodes Distribute Points on Faces weighted by solara_foliage_density.png.
