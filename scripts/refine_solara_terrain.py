import os
import json
import math
import cv2
import numpy as np
from PIL import Image

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
GAMEMAP = os.path.dirname(SCRIPTS_DIR)
KIT = os.path.join(GAMEMAP, "solara_terrain_kit")
SCRATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build_previews")
os.makedirs(SCRATCH, exist_ok=True)


def px_to_world(px, py):
    return ((px / 2047.0 - 0.5) * 600.0, (0.5 - py / 2047.0) * 600.0)


def draw_oriented_box(mask, p0, p1, half_width_px, val=1):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    nx, ny = -dy / L * half_width_px, dx / L * half_width_px
    pts = np.array([
        [x0 + nx, y0 + ny],
        [x1 + nx, y1 + ny],
        [x1 - nx, y1 - ny],
        [x0 - nx, y0 - ny],
    ], dtype=np.int32)
    cv2.fillConvexPoly(mask, pts, val)


def main():
    hm = cv2.imread(os.path.join(KIT, "solara_heightmap_16bit.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0 * 65.0
    wm = cv2.imread(os.path.join(KIT, "solara_water_mask.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    sp = cv2.imread(os.path.join(KIT, "solara_splatmap_rgba.png"), cv2.IMREAD_UNCHANGED)  # BGRA
    ao = cv2.imread(os.path.join(KIT, "solara_ao_map.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    sat = cv2.imread(os.path.join(KIT, "solara_satellite_albedo.jpg"))

    H, W = hm.shape
    sp_f = sp.astype(np.float32) / 255.0
    splat_b, splat_g, splat_r, splat_a = sp_f[:, :, 0], sp_f[:, :, 1], sp_f[:, :, 2], sp_f[:, :, 3]

    # ------------------------------------------------------------------
    # 1. EXTRACT CITY BLOCKS, SUBURBAN BLOCKS, AND SW VILLAS BEFORE SMOOTHING
    # ------------------------------------------------------------------
    hm_city_hp = hm - cv2.GaussianBlur(hm, (0, 0), 8.0)

    # Carve marina cove & ships FIRST so building extractor excludes all water/marina pixels!
    marina_water_poly = np.array([[1258, 1430], [1375, 1425], [1470, 1595], [1465, 1690], [1305, 1690], [1305, 1620], [1265, 1620], [1258, 1540]], dtype=np.int32)
    marina_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(marina_mask, [marina_water_poly], 1)

    # SE City ROI (strictly on dry land east of marina_mask and north of port quay y=1755)
    city_poly = np.array([
        [1275, 1280], [1345, 1175], [1480, 1135], [1665, 1140], [1745, 1210],
        [1785, 1340], [1795, 1465], [1685, 1650], [1545, 1755], [1470, 1745], [1470, 1585], [1375, 1420], [1265, 1420]
    ], dtype=np.int32)
    city_roi = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(city_roi, [city_poly], 1)
    city_roi[marina_mask == 1] = 0

    # Elevated building blocks inside SE city (excluding water, marina, and low shoreline)
    bmask = ((hm_city_hp > 0.075) & (city_roi == 1) & (wm < 0.2) & (marina_mask == 0) & (hm > 2.2)).astype(np.uint8)
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(bmask)

    downtown_blocks = []
    suburban_blocks = []
    for i in range(1, num_l):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 28 or area > 3500:
            continue
        ys, xs = np.where(lbl == i)
        # Skip if any significant fraction overlaps marina or water
        if (wm[ys, xs] > 0.1).mean() > 0.05 or (marina_mask[ys, xs] > 0).any():
            continue
        pts = np.column_stack([xs, ys]).astype(np.int32)
        rect = cv2.minAreaRect(pts)
        (cx, cy), (rw, rh), ang = rect
        if min(rw, rh) < 4.0:
            continue
        if max(rw, rh) / max(1.0, min(rw, rh)) > 4.8:
            continue
        # Classify green park vs concrete/roof block using sat BGR
        rgb = sat[ys, xs]
        bm, gm, rm = rgb.mean(axis=0)
        if (gm - rm > 12) and (gm - bm > 20):
            continue  # skip green park blobs

        wx, wy = px_to_world(cx, cy)
        w_m = rw * (600.0 / 2047.0)
        h_m = rh * (600.0 / 2047.0)
        is_suburb = (cy < 1410) or (cx > 1600 and cy < 1530) or (cx < 1345 and cy < 1430)
        rec = {
            "px": float(cx), "py": float(cy),
            "wx": round(wx, 3), "wy": round(wy, 3),
            "w": round(w_m, 3), "d": round(h_m, 3),
            "angle_deg": round(float(ang), 2),
            "area_px": int(area),
        }
        if is_suburb:
            suburban_blocks.append(rec)
        else:
            downtown_blocks.append(rec)

    # Also detect SW coastal village houses (x in [230..470], y in [1310..1760]) + NE village (x in [1670..1780], y in [300..410])
    sw_houses = []
    for (x0, y0, x1, y1) in [(230, 1310, 480, 1770), (540, 1660, 740, 1775), (1670, 300, 1785, 420)]:
        roi_sub = np.zeros((H, W), dtype=np.uint8)
        roi_sub[y0:y1, x0:x1] = 1
        hp_sub = hm - cv2.GaussianBlur(hm, (0, 0), 5.0)
        # Houses in SW are non-road holes or warm terracotta roofs in sat (R > B + 12) or hp peaks
        warm_roof = ((sat[:, :, 2].astype(np.int16) - sat[:, :, 0].astype(np.int16) > 14) & (sat[:, :, 2] > 95)).astype(np.uint8)
        house_mask = (((hp_sub > 0.08) | (warm_roof == 1)) & (roi_sub == 1) & (wm < 0.3) & (splat_a < 0.45)).astype(np.uint8)
        house_mask = cv2.morphologyEx(house_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        nl, lb, st, _ = cv2.connectedComponentsWithStats(house_mask)
        for i in range(1, nl):
            ar = st[i, cv2.CC_STAT_AREA]
            if 14 <= ar <= 350:
                ys, xs = np.where(lb == i)
                rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.int32))
                (cx, cy), (rw, rh), ang = rect
                if min(rw, rh) < 2.5 or max(rw, rh) / max(1.0, min(rw, rh)) > 3.5:
                    continue
                wx, wy = px_to_world(cx, cy)
                sw_houses.append({
                    "px": float(cx), "py": float(cy),
                    "wx": round(wx, 3), "wy": round(wy, 3),
                    "w": round(max(1.2, rw * 600.0 / 2047.0), 3),
                    "d": round(max(1.2, rh * 600.0 / 2047.0), 3),
                    "angle_deg": round(float(ang), 2),
                })

    print(f"Extracted: downtown={len(downtown_blocks)}, suburban={len(suburban_blocks)}, coastal_houses={len(sw_houses)}")

    # ------------------------------------------------------------------
    # 2. DEFINE BRIDGES, SHIPS, MARINA SLIPS -> CARVE UNDERWATER
    # ------------------------------------------------------------------
    bridge_cut_mask = np.zeros((H, W), dtype=np.uint8)
    # All bridge water crossings (endpoints placed squarely on land abutments!)
    bridges_spec = [
        {"name": "Bridge_Harbor_North", "p0": (1085, 1712), "p1": (1296, 1712), "hw": 14, "type": "cable_stayed", "target_z": 5.5},
        {"name": "Bridge_Harbor_South", "p0": (1085, 1747), "p1": (1296, 1747), "hw": 14, "type": "cable_stayed", "target_z": 5.5},
        {"name": "Bridge_River_Mouth", "p0": (1030, 1348), "p1": (1172, 1270), "hw": 15, "type": "arch_highway", "target_z": None},
        {"name": "Bridge_Mid_River", "p0": (768, 824), "p1": (868, 854), "hw": 13, "type": "girder_highway", "target_z": None},
        {"name": "Bridge_Dam_Service", "p0": (780, 744), "p1": (824, 776), "hw": 9, "type": "truss_service", "target_z": None},
        {"name": "Bridge_North_Reservoir", "p0": (618, 274), "p1": (772, 316), "hw": 16, "type": "girder_highway", "target_z": None},
        {"name": "Bridge_North_Creek", "p0": (1276, 326), "p1": (1358, 324), "hw": 14, "type": "viaduct", "target_z": None},
        {"name": "Bridge_SW_Creek", "p0": (924, 1420), "p1": (962, 1442), "hw": 11, "type": "overpass", "target_z": None},
    ]
    for b in bridges_spec:
        draw_oriented_box(bridge_cut_mask, b["p0"], b["p1"], b["hw"], 1)

    # Also carve out the 2 container ships & marina slips painted into splat_A/water edge!
    ship_cut_mask = np.zeros((H, W), dtype=np.uint8)
    draw_oriented_box(ship_cut_mask, (1375, 1894), (1525, 1894), 24, 1)  # South container ship
    draw_oriented_box(ship_cut_mask, (1655, 1842), (1772, 1742), 24, 1)  # East container ship

    # Carve water under bridges/ships/marina slips & strip fake bridge/ship splat_A from terrain
    wm_ref = wm.copy()
    # Bridge crossings only become water where closed_water was water
    wm_bin = (wm > 0.5).astype(np.uint8)
    wm_closed = cv2.morphologyEx(wm_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))
    bridge_over_water = ((bridge_cut_mask == 1) & (wm_closed == 1))
    wm_ref[bridge_over_water] = 1.0
    wm_ref[ship_cut_mask == 1] = 1.0
    wm_ref[marina_mask == 1] = 1.0

    # Clean splatmap A on water pixels (so submerged boats/bridges don't paint concrete underwater!)
    sp_ref = sp_f.copy()
    water_bool = (wm_ref > 0.5)
    sp_ref[water_bool, 3] = 0.0
    sp_ref[water_bool, 2] = 0.0
    sp_ref[water_bool, 1] = 0.0
    sp_ref[water_bool, 0] = 0.0

    # ------------------------------------------------------------------
    # 3. REFINE & SHARPEN TERRAIN HEIGHTFIELD
    # ------------------------------------------------------------------
    hm_ref = hm.copy()

    # 3A. De-quantize 8-bit steps in hm first + kill isolated spikes, then sharpen ridges & ravines cleanly!
    hm_base = cv2.GaussianBlur(cv2.medianBlur(hm, 5), (0, 0), 2.2)
    natural_mask = ((wm_ref < 0.2) & (splat_a < 0.35) & (city_roi == 0)).astype(np.float32)
    natural_blur = cv2.GaussianBlur(natural_mask, (0, 0), 5.0)

    detail_8 = np.clip(hm_base - cv2.GaussianBlur(hm_base, (0, 0), 9.0), -3.5, 3.5)
    detail_3 = np.clip(hm_base - cv2.GaussianBlur(hm_base, (0, 0), 3.2), -2.0, 2.0)
    gully = np.clip(1.0 - ao, 0.0, 0.55)

    gx = cv2.Sobel(hm_base, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hm_base, cv2.CV_32F, 0, 1, ksize=3)
    slope = np.sqrt(gx * gx + gy * gy)
    steep_rock = np.clip((slope - 0.34) / 0.30, 0.0, 1.0) * np.clip(splat_g + splat_b, 0.0, 1.0)
    strata = np.sin(hm_base * 1.9) * 0.28 * steep_rock

    # Sharpen ridges & gullies without amplifying contour banding or needle spikes!
    hm_sharp = hm_base + natural_blur * (0.72 * detail_8 + 0.45 * detail_3 - 1.55 * gully + strata)
    hm_ref = np.clip(hm_sharp, 0.0, 68.0)

    # 3B. Remove city building shadow bumps inside SE city & SW villas!
    hm_city_smooth = cv2.GaussianBlur(hm_base, (0, 0), 24.0)
    city_blend = cv2.GaussianBlur(city_roi.astype(np.float32), (0, 0), 20.0) * (1.0 - wm_ref)
    hm_ref = hm_ref * (1.0 - city_blend) + hm_city_smooth * city_blend

    sw_roi = np.zeros((H, W), dtype=np.float32)
    sw_roi[1310:1770, 230:480] = 1.0
    sw_roi_b = cv2.GaussianBlur(sw_roi, (0, 0), 10.0) * (1.0 - wm_ref)
    hm_ref = hm_ref * (1.0 - sw_roi_b * 0.75) + cv2.GaussianBlur(hm_base, (0, 0), 12.0) * (sw_roi_b * 0.75)

    # Smooth waterfront apron behind marina (x 1255..1485, y 1415..1745) cleanly down to Z=2.6m
    marina_prom = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(marina_prom, [np.array([[1255, 1415], [1405, 1415], [1495, 1580], [1495, 1745], [1265, 1745]], dtype=np.int32)], 1)
    mar_land = ((marina_prom == 1) & (~water_bool)).astype(np.float32)
    mar_b = np.maximum(mar_land * 0.85, cv2.GaussianBlur(mar_land, (0, 0), 16.0)) * (1.0 - wm_ref)
    hm_ref = hm_ref * (1.0 - mar_b) + 2.6 * mar_b

    # 3C. Flatten SE Port Quay & Breakwater to Z = 2.4m (crisp quay edge above 0.35m water!)
    port_quay = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(port_quay, [np.array([[1280, 1745], [1600, 1745], [1760, 1620], [1845, 1690], [1645, 1882], [1280, 1882]], dtype=np.int32)], 1)
    draw_oriented_box(port_quay, (1735, 1902), (1855, 1785), 11, 1)
    cv2.fillPoly(port_quay, [np.array([[1795, 1455], [1895, 1455], [1895, 1650], [1795, 1650]], dtype=np.int32)], 1)
    draw_oriented_box(port_quay, (1442, 235), (1408, 178), 7, 1)
    draw_oriented_box(port_quay, (1368, 212), (1432, 166), 7, 1)

    port_land = (port_quay == 1) & (~water_bool)
    port_b = np.maximum(port_land.astype(np.float32), cv2.GaussianBlur(port_land.astype(np.float32), (0, 0), 3.0)) * (1.0 - wm_ref)
    hm_ref = hm_ref * (1.0 - port_b) + 2.4 * port_b

    # 3D. Flatten NW Airstrip Plateau (100% flat inner strip + smooth outer embankment) to Z = 21.8m
    air_inner = np.zeros((H, W), dtype=np.uint8)
    draw_oriented_box(air_inner, (332, 776), (608, 968), 24, 1)
    air_outer = np.zeros((H, W), dtype=np.uint8)
    draw_oriented_box(air_outer, (325, 770), (615, 974), 34, 1)
    air_b = np.maximum(air_inner.astype(np.float32), cv2.GaussianBlur(air_outer.astype(np.float32), (0, 0), 14.0))
    hm_ref = hm_ref * (1.0 - air_b) + 21.8 * air_b

    # 3E. Level Road Surfaces & Prevent Coastal Roads From Sinking Into Water
    road_only = ((sp_ref[:, :, 3] > 0.45) & (~water_bool) & (city_roi == 0) & (port_quay == 0)).astype(np.float32)
    hm_road_sm = cv2.GaussianBlur(hm_ref, (0, 0), 3.5)
    road_b = cv2.GaussianBlur(road_only, (0, 0), 2.0)
    hm_ref = hm_ref * (1.0 - road_b) + hm_road_sm * road_b
    low_road = (sp_ref[:, :, 3] > 0.35) & (~water_bool) & (hm_ref < 1.85)
    if low_road.any():
        low_b = cv2.GaussianBlur(low_road.astype(np.float32), (0, 0), 5.0)
        hm_ref = np.maximum(hm_ref, 1.85 * low_b + hm_ref * (1.0 - low_b))

    # Raise abutment pads for harbor twin bridges & SW creek bridge cleanly to deck height
    abut_mask = np.zeros((H, W), dtype=np.float32)
    for px, py, tz in [(1082, 1712, 5.5), (1082, 1747, 5.5), (1298, 1712, 5.2), (1298, 1747, 5.2), (914, 1417, 2.8), (980, 1454, 2.8)]:
        cv2.circle(abut_mask, (px, py), 14, 1.0, -1)
        m_b = cv2.GaussianBlur(abut_mask, (0, 0), 8.0) * (1.0 - wm_ref)
        hm_ref = np.maximum(hm_ref, tz * m_b + hm_ref * (1.0 - m_b))
        abut_mask.fill(0.0)

    # 3F. Carve Water Basins (Ocean/Harbor, NW Reservoir, Sloping River Gorge)
    # Identify NW Reservoir (y < 605, x in [520..850])
    res_roi = np.zeros((H, W), dtype=bool)
    res_roi[240:605, 500:860] = True
    res_water = water_bool & res_roi

    # Identify River Gorge (y in [580..1380], x in [670..1200] where water_bool)
    riv_roi = np.zeros((H, W), dtype=bool)
    riv_roi[575:1375, 670:1200] = True
    riv_water = water_bool & riv_roi & (~res_water)

    # Remaining water = Ocean & Harbor Bay
    ocean_water = water_bool & (~res_water) & (~riv_water)

    # Carve Ocean/Harbor seabed: sandy shallow near shore -> -1.8m offshore
    dist_ocean = cv2.distanceTransform(ocean_water.astype(np.uint8), cv2.DIST_L2, 5)
    ocean_depth = np.clip(dist_ocean / 24.0, 0.15, 1.0) * 1.95
    target_ocean_z = 0.35 - ocean_depth
    # Smoothly apply across water edge (1.5px transition for beaches, steep 1px for port quay!)
    ocean_w = cv2.GaussianBlur(ocean_water.astype(np.float32), (0, 0), 1.2)
    hm_ref = hm_ref * (1.0 - ocean_w) + target_ocean_z * ocean_w

    # Carve NW Reservoir bed: water level = 18.2m, bed = 14.5m..17.2m
    dist_res = cv2.distanceTransform(res_water.astype(np.uint8), cv2.DIST_L2, 5)
    target_res_z = 18.2 - np.clip(dist_res / 14.0, 0.25, 1.0) * 3.6
    res_w = cv2.GaussianBlur(res_water.astype(np.float32), (0, 0), 1.5)
    hm_ref = hm_ref * (1.0 - res_w) + target_res_z * res_w

    # River spline from Dam tailrace (700, 635) down to Harbor Bay mouth (1115, 1380)
    river_pts_px = [
        (705, 630, 10.8, 12.0),
        (745, 685, 9.6, 13.0),
        (795, 765, 8.2, 13.0),
        (838, 845, 7.0, 14.0),
        (830, 945, 5.8, 14.0),
        (828, 1030, 4.7, 15.0),
        (875, 1095, 3.8, 16.0),
        (960, 1140, 2.9, 17.0),
        (1045, 1205, 2.0, 18.0),
        (1092, 1275, 1.2, 20.0),
        (1125, 1345, 0.6, 22.0),
        (1135, 1410, 0.35, 26.0),
    ]
    # Compute smooth river water surface elevation field over riv_water pixels via inverse-distance to spline samples
    dens_pts = []
    for k in range(len(river_pts_px) - 1):
        x0, y0, z0, w0 = river_pts_px[k]
        x1, y1, z1, w1 = river_pts_px[k + 1]
        for s in np.linspace(0, 1, 16, endpoint=False):
            dens_pts.append((x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, z0 + (z1 - z0) * s))
    dens_pts.append(river_pts_px[-1][:3])
    dens_arr = np.array(dens_pts, dtype=np.float32)

    ry, rx = np.where(riv_water)
    if len(rx) > 0:
        dx = rx[:, None] - dens_arr[None, :, 0]
        dy = ry[:, None] - dens_arr[None, :, 1]
        nearest = np.argmin(dx * dx + dy * dy, axis=1)
        riv_surf_z = np.zeros((H, W), dtype=np.float32)
        riv_surf_z[ry, rx] = dens_arr[nearest, 2]
        riv_surf_z = cv2.GaussianBlur(riv_surf_z, (0, 0), 6.0)
        dist_riv = cv2.distanceTransform(riv_water.astype(np.uint8), cv2.DIST_L2, 5)
        target_riv_bed = riv_surf_z - np.clip(dist_riv / 8.0, 0.35, 1.0) * 1.4
        riv_w = cv2.GaussianBlur(riv_water.astype(np.float32), (0, 0), 1.5)
        hm_ref = hm_ref * (1.0 - riv_w) + target_riv_bed * riv_w

    # Ensure beaches outside water stay slightly above 0.35m unless sloping smoothly into water
    # Clamp terrain Z >= -2.0
    hm_ref = np.clip(hm_ref, -2.0, 68.0)

    # Save refined heightmap (float32 npy for exact precision in Blender!) + refined masks
    np.save(os.path.join(KIT, "solara_heightmap_refined.npy"), hm_ref.astype(np.float32))
    cv2.imwrite(os.path.join(KIT, "solara_water_mask_refined.png"), (wm_ref * 255).astype(np.uint8))
    sp_out = np.clip(sp_ref * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(KIT, "solara_splatmap_refined.png"), sp_out)

    # Also update tree/grass/city masks so scatter NEVER spawns inside city buildings, ports, or bridges!
    city_excl = np.clip(1.0 - city_blend, 0, 1) * (1.0 - port_b) * (1.0 - air_b) * (1.0 - wm_ref)
    for mname in ["solara_tree_mask.png", "solara_grass_mask.png"]:
        mp = os.path.join(KIT, mname)
        if os.path.exists(mp):
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            m_clean = np.clip(m * city_excl, 0, 1)
            cv2.imwrite(mp.replace(".png", "_refined.png"), (m_clean * 255).astype(np.uint8))

    # Build river water ribbon polyline in world coordinates
    river_world = []
    for px, py, zw, hw in river_pts_px:
        wx, wy = px_to_world(px, py)
        river_world.append({"wx": round(wx, 3), "wy": round(wy, 3), "wz": round(zw, 3), "half_w": round(hw * 600.0 / 2047.0, 3)})

    # Convert bridge endpoints to world coords with ground Z sampled at abutments
    bridges_world = []
    for b in bridges_spec:
        (x0, y0), (x1, y1) = b["p0"], b["p1"]
        wx0, wy0 = px_to_world(x0, y0)
        wx1, wy1 = px_to_world(x1, y1)
        z0 = float(hm_ref[min(H - 1, max(0, y0)), min(W - 1, max(0, x0))])
        z1 = float(hm_ref[min(H - 1, max(0, y1)), min(W - 1, max(0, x1))])
        bridges_world.append({
            "name": b["name"], "type": b["type"],
            "p0": [round(wx0, 3), round(wy0, 3)], "z0": round(z0, 3),
            "p1": [round(wx1, 3), round(wy1, 3)], "z1": round(z1, 3),
            "half_w_px": b["hw"],
        })

    structures = {
        "downtown_blocks": downtown_blocks,
        "suburban_blocks": suburban_blocks,
        "coastal_houses": sw_houses,
        "bridges": bridges_world,
        "river_ribbon": river_world,
    }
    with open(os.path.join(KIT, "solara_structures.json"), "w", encoding="utf-8") as f:
        json.dump(structures, f, indent=2)

    # Save shaded relief check image (hillshade of hm_ref!)
    gx_r = cv2.Sobel(hm_ref, cv2.CV_32F, 1, 0, ksize=3) * 1.8
    gy_r = cv2.Sobel(hm_ref, cv2.CV_32F, 0, 1, ksize=3) * 1.8
    nz = 1.0 / np.sqrt(gx_r * gx_r + gy_r * gy_r + 1.0)
    nx, ny = -gx_r * nz, -gy_r * nz
    lx, ly, lz = -0.55, -0.45, 0.70
    shade = np.clip(nx * lx + ny * ly + nz * lz, 0.12, 1.0)
    shade_rgb = cv2.cvtColor((shade * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    shade_rgb[water_bool] = [140, 95, 35]  # blue water basins
    cv2.imwrite(os.path.join(SCRATCH, "refined_relief_check.jpg"), cv2.resize(shade_rgb, (1024, 1024)))
    print("Saved refined heightmap, masks, and solara_structures.json!")


if __name__ == "__main__":
    main()
