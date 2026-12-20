#!/usr/bin/env python3
"""G1-depthcheck shadow depth radar (independent attempt + conservative guided fit).

No E1G rule is changed. Outputs are shadow diagnostics attached to HoopState:
visual_status, depth_status, depth_position, center_diff_mm, consistency.
The conservative `dep_depth_radar` uses a depth-rim circle fit seeded by the
visual board orientation/ROI; it is NOT used to modify tracking/publishing.
"""
import math
import cv2
import numpy as np

RIM_CENTER = np.array([0.525, 0.150, 0.3505], np.float64)
RIM_RADIUS = 0.225
CONSISTENCY_THRESHOLD_MM = 150.0
_TH = np.linspace(0, 2 * np.pi, 72, endpoint=False)
_RING2 = np.stack([RIM_RADIUS * np.cos(_TH), np.zeros_like(_TH),
                   RIM_RADIUS * np.sin(_TH)], axis=1)


def _visual_pose(row):
    pose = row.get("pose")
    if pose is None:
        return None, None
    rv = np.asarray(pose[0], np.float64).reshape(3)
    tv = np.asarray(pose[1], np.float64).reshape(3)
    R, _ = cv2.Rodrigues(rv.reshape(3, 1))
    return R, tv


def _points_from_depth_pixels(depth, Kc, xs, ys):
    z = np.asarray(depth, np.float64)[ys, xs]
    uc = (xs.astype(np.float64) + 0.5) * 3.0 - 0.5
    vc = (ys.astype(np.float64) + 0.5) * 3.0 - 0.5
    rays = np.stack([(uc - Kc[0, 2]) / Kc[0, 0],
                     (vc - Kc[1, 2]) / Kc[1, 1],
                     np.ones_like(uc)], axis=1)
    return rays * z[:, None], z


def _guided_depth_center(depth, Kc, R, tv, band=4):
    dep = np.asarray(depth)
    h, w = dep.shape
    pts3 = (RIM_CENTER[None, :] + _RING2) @ R.T + tv
    uv = pts3 @ Kc.T
    uv = uv[:, :2] / uv[:, 2:3]
    xd = (uv[:, 0] + 0.5) / 3.0 - 0.5
    yd = (uv[:, 1] + 0.5) / 3.0 - 0.5
    mask = np.zeros((h, w), np.uint8)
    poly = np.stack([xd, yd], 1).round().astype(np.int32)
    cv2.polylines(mask, [poly], True, 255, 1)
    if band > 0:
        mask = cv2.dilate(mask, np.ones((2 * band + 1, 2 * band + 1), np.uint8))
    ys, xs = np.where(mask > 0)
    if len(xs) < 15:
        return None
    valid = (dep[ys, xs] > 0.5) & (dep[ys, xs] < 3.0)
    xs = xs[valid]; ys = ys[valid]
    if len(xs) < 15:
        return None
    P, z = _points_from_depth_pixels(dep, Kc, xs, ys)
    Pb = (P - tv) @ R
    slab = Pb[(np.abs(Pb[:, 1] - RIM_CENTER[1]) < 0.08) &
              (Pb[:, 2] > 0.05) & (Pb[:, 2] < 0.62) &
              (np.abs(Pb[:, 0] - RIM_CENTER[0]) < 0.45)]
    if len(slab) < 15:
        return None
    pts = slab[:, [0, 2]]
    rng = np.random.default_rng(3)
    best = (0, None, None)
    for _ in range(250):
        idx = rng.choice(len(pts), 3, replace=False)
        a, b, c = pts[idx]
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-6:
            continue
        ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
        uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
        cen = np.array([ux, uy])
        rad = np.linalg.norm(a - cen)
        if not (0.185 <= rad <= 0.265):
            continue
        if abs(cen[0] - RIM_CENTER[0]) > 0.30 or abs(cen[1] - RIM_CENTER[2]) > 0.30:
            continue
        dist = np.abs(np.linalg.norm(pts - cen, axis=1) - rad)
        m = dist < 0.02
        cnt = int(m.sum())
        if cnt > best[0]:
            pi = pts[m]
            A = np.column_stack([2 * pi[:, 0], 2 * pi[:, 1], np.ones(len(pi))])
            bb = (pi ** 2).sum(1)
            sol = np.linalg.lstsq(A, bb, rcond=None)[0]
            cx, cz = float(sol[0]), float(sol[1])
            r2 = float(sol[2] + cx * cx + cz * cz)
            rad_ref = math.sqrt(max(0.0, r2))
            best = (cnt, np.array([cx, cz]), rad_ref)
    if best[1] is None:
        return None
    cx, cz = best[1]
    Ccam = R @ np.array([cx, RIM_CENTER[1], cz]) + tv
    return {"center_cam": Ccam, "inliers": int(best[0]), "n_slab": int(len(pts)),
            "radius_m": float(best[2]), "center_board_xz": [float(cx), float(cz)]}


def _feasibility(depth, Kc, R, tv):
    """Projected-rim depth-return feasibility using the row pose (diagnostic only)."""
    dep = np.asarray(depth)
    h, w = dep.shape
    pts3 = (RIM_CENTER[None, :] + _RING2) @ R.T + tv
    uv = pts3 @ Kc.T
    okz = pts3[:, 2] > 0.2
    uv = uv[:, :2] / np.maximum(1e-9, pts3[:, 2:3])
    xd = (uv[:, 0] + 0.5) / 3.0 - 0.5
    yd = (uv[:, 1] + 0.5) / 3.0 - 0.5
    inb = okz & (xd >= 1) & (xd < w - 2) & (yd >= 1) & (yd < h - 2)
    idx = np.where(inb)[0]
    out = {"rim_samples_visible": int(len(idx)), "rim_valid_ratio": 0.0,
           "rim_support_frac": 0.0, "rim_med_abs_dy_m": None,
           "rim_med_abs_rad_m": None, "rim_med_abs_dres_m": None}
    if len(idx) == 0:
        return out
    xi = np.round(xd[idx]).astype(int)
    yi = np.round(yd[idx]).astype(int)
    P, z = _points_from_depth_pixels(dep, Kc, xi, yi)
    valid = (z > 0.5) & (z < 3.0)
    xi = xi[valid]; yi = yi[valid]; z = z[valid]; idx = idx[valid]
    if len(idx) == 0:
        return out
    P = P[valid]
    Pb = (P - tv) @ R
    rad = np.hypot(Pb[:, 0] - RIM_CENTER[0], Pb[:, 2] - RIM_CENTER[2])
    dy = Pb[:, 1] - RIM_CENTER[1]
    dres = z - pts3[idx, 2]
    good = (np.abs(dy) < 0.08) & (np.abs(rad - RIM_RADIUS) < 0.08) & (np.abs(dres) < 0.15)
    out.update({
        "rim_valid_ratio": float(len(idx) / 72.0),
        "rim_support_frac": float(good.mean()),
        "rim_med_abs_dy_m": float(np.median(np.abs(dy))),
        "rim_med_abs_rad_m": float(np.median(np.abs(rad - RIM_RADIUS))),
        "rim_med_abs_dres_m": float(np.median(np.abs(dres))),
    })
    return out


def compute_depth_radar(depth, Kc, row, threshold_mm=CONSISTENCY_THRESHOLD_MM):
    """Return shadow dual-status + depth center fields for one frame."""
    visual_status = "MEASURED" if row.get("publish_decision") == "MEASURED" else "INVALID"
    out = {
        "visual_status": visual_status,
        "depth_status": "INVALID",
        "depth_center_cam": None,
        "center_diff_mm": None,
        "consistency": "UNKNOWN",
        "threshold_mm": float(threshold_mm),
        "guided_center_available": False,
        "guided_inliers": 0, "guided_radius_m": None,
        "depth_state": row.get("depth_state"),
        "depth_valid_ratio": float(row.get("depth_valid_ratio", 0.0) or 0.0),
        "depth_all_resid_med_m": row.get("depth_all_resid_med_m"),
        "feasibility": {},
    }
    R, tv = _visual_pose(row)
    if depth is None or R is None:
        return out
    try:
        feas = _feasibility(depth, Kc, R, tv)
    except Exception:
        feas = {}
    out["feasibility"] = feas
    fit = _guided_depth_center(depth, Kc, R, tv)
    if fit is not None:
        out["guided_center_available"] = True
        out["guided_inliers"] = fit["inliers"]
        out["guided_radius_m"] = fit["radius_m"]
        out["guided_n_slab"] = fit["n_slab"]
    dstate = str(row.get("depth_state", "") or "")
    vr = out["depth_valid_ratio"]
    if depth is None or fit is None or dstate in ("UNAVAILABLE", "GLOBAL_OCCLUSION") or vr < 0.10:
        out["depth_status"] = "INVALID"
        out["consistency"] = "UNKNOWN"
        return out
    out["depth_status"] = "MEASURED"
    Ccam = fit["center_cam"]
    Cvis = R @ RIM_CENTER + tv
    diff_mm = float(np.linalg.norm(Ccam - Cvis) * 1000.0)
    out["depth_center_cam"] = [float(x) for x in Ccam]
    out["center_diff_mm"] = diff_mm
    if visual_status == "MEASURED":
        out["consistency"] = "OK" if diff_mm <= threshold_mm else "FAIL"
    else:
        out["consistency"] = "UNKNOWN"
    return out


def independent_depth_center(depth, Kc):
    """Pose-free depth point-cloud attempt: board-plane RANSAC + rectangle -> rim center.
    Returns None or dict. Used only for feasibility reporting (not for HoopState)."""
    dep = np.asarray(depth)
    h, w = dep.shape
    stride = 3
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    z = dep[::stride, ::stride]
    valid = (z > 0.5) & (z < 3.0)
    ys = yy[valid]; xs = xx[valid]; zs = z[valid].astype(np.float64)
    if len(xs) < 100:
        return None
    P, _ = _points_from_depth_pixels(dep, Kc, xs, ys)
    rng = np.random.default_rng(7)
    rem = P
    cands = []
    for _ in range(5):
        if len(rem) < 50:
            break
        best = None; bc = 0
        for _ in range(180):
            idx = rng.choice(len(rem), 3, replace=False)
            p0, p1, p2 = rem[idx]
            n = np.cross(p1 - p0, p2 - p0)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            dist = np.abs((rem - p0) @ n)
            m = dist < 0.025
            cnt = int(m.sum())
            if cnt > bc:
                bc = cnt; best = (n, m)
        if best is None or bc < 80:
            break
        n, m = best
        inl = rem[m]
        cen = inl.mean(0)
        if float(np.dot(n, cen)) > 0:
            n = -n  # Z board axis points toward camera (n . centroid < 0)
        if abs(n[2]) < 0.35:
            rem = rem[~m]; continue
        tmp = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        ex = np.cross(tmp, n); ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        xy = np.stack([inl @ ex, inl @ ey], 1).astype(np.float32)
        rect = cv2.minAreaRect(xy)
        (cx, cy), (rw, rh), _ = rect
        dims = sorted([rw, rh], reverse=True)
        ok = (0.65 <= dims[0] <= 1.85 and 0.42 <= dims[1] <= 1.35 and
              1.05 <= dims[0] / max(dims[1], 1e-6) <= 2.1)
        box = cv2.boxPoints(rect)
        ed = [box[(i + 1) % 4] - box[i] for i in range(4)]
        e = ed[int(np.argmax([np.linalg.norm(x) for x in ed]))]
        u = e / max(1e-9, np.linalg.norm(e))
        u3 = u[0] * ex + u[1] * ey
        if np.dot(u3, np.array([1.0, 0, 0])) < 0:
            u3 = -u3
        Y = np.cross(n, u3); Y /= max(1e-9, np.linalg.norm(Y))
        cen2 = box.mean(0)
        center3 = cen2[0] * ex + cen2[1] * ey + np.dot(cen, n) * n
        C = center3 - 0.225 * Y + 0.3505 * n
        if ok:
            cands.append({"center_cam": C, "inliers": int(bc), "dims": [float(dims[0]), float(dims[1])]})
        rem = rem[~m]
        if len(rem) < 50:
            break
    if not cands:
        return None
    return max(cands, key=lambda c: c["inliers"])
