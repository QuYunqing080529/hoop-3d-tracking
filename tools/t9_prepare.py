#!/usr/bin/env python3
"""T9 step 0/1: baginfo table, A-K error, depth search regions."""
import json
import math
import os

import cv2
import numpy as np

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T9"
BAGINFO = BASE + "/data/baginfo"
os.makedirs(OUT, exist_ok=True)

TASK_BAGS = [
    "Stream_20261204_234019_315",
    "Stream_20261204_233735_531",
    "Stream_20261204_233804_453",
    "Stream_20261204_233830_707",
    "Stream_20261204_234216_895",
]
FRAMES = {
    "A": {
        "name": "f0096",
        "bag": "Stream_20261204_234019_315",
        "image": BASE + "/data/frames/234019_315/f0096.png",
        "clicks": BASE + "/data/frames/234019_315/clicks_A.json",
        "depth": BASE + "/work/T7/depth_A.npy",
        "depth_meta": BASE + "/work/T7/depth_A.json",
    },
    "B": {
        "name": "f0294",
        "bag": "Stream_20261204_233735_531",
        "image": BASE + "/data/frames/233735_531/f0294.png",
        "clicks": BASE + "/data/frames/233735_531/clicks_B.json",
        "depth": BASE + "/work/T7/depth_B.npy",
        "depth_meta": BASE + "/work/T7/depth_B.json",
    },
    "C": {
        "name": "f0140",
        "bag": "Stream_20261204_233804_453",
        "image": BASE + "/data/frames/233804_453/f0140.png",
        "clicks": BASE + "/data/frames/233804_453/clicks_C.json",
        "depth": BASE + "/work/T7/depth_C.npy",
        "depth_meta": BASE + "/work/T7/depth_C.json",
    },
}
W_M = 1.050
H_M = 0.750


def line_through(p0, p1):
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    a, b = -dy / L, dx / L
    return a, b, -(a * x0 + b * y0)


def intersect(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    return np.array([(b1 * c2 - b2 * c1) / det,
                     (c1 * a2 - c2 * a1) / det], np.float64)


def human_corners(clicks_path):
    p = np.asarray(json.load(open(clicks_path))["points"], np.float64)
    lines = [line_through(p[0], p[1]), line_through(p[2], p[3]),
             line_through(p[4], p[5]), line_through(p[6], p[7])]
    return np.array([
        intersect(lines[0], lines[3]),
        intersect(lines[0], lines[1]),
        intersect(lines[2], lines[1]),
        intersect(lines[2], lines[3]),
    ], np.float64)


def load_bag(name):
    return json.load(open(os.path.join(BAGINFO, name + ".json")))


def pnp(corners, K):
    obj = np.array([[0, H_M, 0], [W_M, H_M, 0],
                    [W_M, 0, 0], [0, 0, 0]], np.float64)
    ret, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj.astype(np.float32), corners, K, np.zeros((5, 1)),
        flags=cv2.SOLVEPNP_IPPE)
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec).reshape(3)
        if tvec[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros((5, 1)))
        rms = float(np.sqrt(np.mean(np.sum(
            (proj.reshape(-1, 2) - corners) ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, rvec, tvec)
    return best


def step0():
    table = []
    for name in TASK_BAGS:
        d = load_bag(name)
        c = d["color"]
        table.append({
            "bag": name,
            "fx": c["K"][0], "fy": c["K"][4],
            "cx": c["K"][2], "cy": c["K"][5],
            "width": c["width"], "height": c["height"],
            "D": c["D"], "stamp": c["stamp"]["text"],
            "depth_fx": d["depth"]["K"][0] if d["depth"] else None,
            "depth_cx": d["depth"]["K"][2] if d["depth"] else None,
            "depth_cy": d["depth"]["K"][5] if d["depth"] else None,
        })
    A = next(t for t in table if t["bag"] == "Stream_20261204_234019_315")
    KA = np.array([A["fx"], 0, A["cx"], 0, A["fy"], A["cy"],
                   0, 0, 1], np.float64).reshape(3, 3)
    corners = human_corners(FRAMES["A"]["clicks"])
    rms, rvec, tvec = pnp(corners, KA)
    obj = np.array([[0, H_M, 0], [W_M, H_M, 0],
                    [W_M, 0, 0], [0, 0, 0]], np.float64)
    projA, _ = cv2.projectPoints(obj, rvec, tvec, KA, np.zeros((5, 1)))
    projA = projA.reshape(-1, 2)
    Z = float(tvec[2])
    errors = []
    for t in table:
        K = np.array([t["fx"], 0, t["cx"], 0, t["fy"], t["cy"],
                      0, 0, 1], np.float64).reshape(3, 3)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros((5, 1)))
        proj = proj.reshape(-1, 2)
        e = np.linalg.norm(proj - projA, axis=1)
        mm = e * Z / A["fx"] * 1000.0
        errors.append({
            "bag": t["bag"],
            "mean_px": float(np.mean(e)), "max_px": float(np.max(e)),
            "mean_mm": float(np.mean(mm)), "max_mm": float(np.max(mm)),
            "fx_rel_pct": (t["fx"] - A["fx"]) / A["fx"] * 100,
        })
    doc = {
        "A_bag": A["bag"], "A_pose_rvec": np.asarray(rvec).reshape(3).tolist(),
        "A_pose_tvec": np.asarray(tvec).reshape(3).tolist(),
        "A_pose_rms_px": rms, "Z_m": Z,
        "table": table, "A_K_error": errors,
        "task_bags": TASK_BAGS,
    }
    with open(OUT + "/intrinsics.json", "w") as f:
        json.dump(doc, f, indent=2)
    print("bag fx fy cx cy  mean_px max_px mean_mm max_mm")
    for t, e in zip(table, errors):
        print(f"{t['bag']} {t['fx']:.6f} {t['fy']:.6f} "
              f"{t['cx']:.6f} {t['cy']:.6f} "
              f"{e['mean_px']:.3f} {e['max_px']:.3f} "
              f"{e['mean_mm']:.2f} {e['max_mm']:.2f}")
    return doc


def step1():
    regions = {}
    imgs = []
    for tag, f in FRAMES.items():
        depth = np.load(f["depth"])
        meta = json.load(open(f["depth_meta"]))
        mask = ((depth > 0.8) & (depth < 2.5)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            regions[tag] = {"ok": False, "reason": "no component"}
            continue
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[idx]
        scale = 3.0
        x0 = int(x * scale) - 40
        x1 = int((x + w) * scale) + 40
        y0 = int(y * scale) - 40
        y1 = int((y + h) * scale) + 40
        img = cv2.imread(f["image"])
        H, W = img.shape[:2]
        x0, x1 = max(0, x0), min(W - 1, x1)
        y0, y1 = max(0, y0), min(H - 1, y1)
        corners = human_corners(f["clicks"])
        inside = bool(np.all((corners[:, 0] >= x0) & (corners[:, 0] <= x1)
                             & (corners[:, 1] >= y0) & (corners[:, 1] <= y1)))
        frac = ((x1 - x0 + 1) * (y1 - y0 + 1)) / float(W * H)
        regions[tag] = {
            "ok": True, "frame": f["name"], "depth_shape": list(depth.shape),
            "component_bbox_depth": [int(x), int(y), int(w), int(h)],
            "component_area_depth": int(area),
            "search_rect_color": [int(x0), int(y0), int(x1), int(y1)],
            "area_fraction": float(frac), "contains_human_corners": inside,
        }
        vis = img.copy()
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 3)
        cv2.putText(vis, f"{tag} {f['name']} area={frac*100:.1f}% "
                         f"contains={inside}", (x0 + 5, max(25, y0 + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, f"{tag} {f['name']} area={frac*100:.1f}% "
                         f"contains={inside}", (x0 + 5, max(25, y0 + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                    cv2.LINE_AA)
        for q in corners:
            cv2.circle(vis, (int(round(q[0])), int(round(q[1]))), 5,
                       (255, 255, 0), -1)
        imgs.append((tag, vis, frac, inside))
    with open(OUT + "/search_regions.json", "w") as f:
        json.dump(regions, f, indent=2)
    h = min(im.shape[0] for _, im, _, _ in imgs)
    canvas = []
    for tag, im, frac, inside in imgs:
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        canvas.append(im)
    out = np.hstack(canvas)
    cv2.imwrite(OUT + "/t9_searchmask.png", out)
    for tag, r in regions.items():
        if r.get("ok"):
            print(f"{tag}: rect={r['search_rect_color']} "
                  f"area={r['area_fraction']*100:.2f}% "
                  f"contains={r['contains_human_corners']}")
        else:
            print(tag, r)
    return regions


if __name__ == "__main__":
    step0()
    step1()
