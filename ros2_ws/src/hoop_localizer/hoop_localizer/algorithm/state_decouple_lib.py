#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-state-decouple: visual state x depth state decoupling (offline only).

Does not modify tracker or visual tracking. Recomputes the original depth
evidence exactly and adds spatial depth evidence + decoupled publish decision.
"""
import math
import sys
import numpy as np
import cv2

import t9_tracker as et  # noqa: E402
import t16_run as t16  # noqa: E402

RIM_CENTER_3D = np.array([0.525, 0.150, 0.3505], np.float64)
RIM_RADIUS_M = 0.225
RIM_IMAGE_RADIUS_FACTOR = 1.20
BOARD_EDGE_PROTECT_M = 0.12
GRID_N = 4
LOCALIZED_PROTECTED_FRAC_MIN = 0.80
LOCALIZED_OCCUPIED_CELLS_MAX = 12
LOCALIZED_LCC_MASS_FRAC_MIN = 0.60


def _board_homography(corners):
    c = np.asarray(corners, np.float64)
    obj = np.array([[0.0, et.H], [et.W, et.H], [et.W, 0.0], [0.0, 0.0]],
                   np.float32)
    return cv2.getPerspectiveTransform(c.astype(np.float32), obj)


def _project_to_board(H, u, v):
    p = H @ np.array([u, v, 1.0], np.float64)
    if abs(p[2]) < 1e-12:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def _rim_projection(pose, K):
    th = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    pts = np.array([[RIM_CENTER_3D[0] + RIM_RADIUS_M * np.cos(t),
                     RIM_CENTER_3D[1],
                     RIM_CENTER_3D[2] + RIM_RADIUS_M * np.sin(t)] for t in th])
    pr = et.project(pose, K, pts)
    cen = et.project(pose, K, RIM_CENTER_3D.reshape(1, 3))[0]
    max_r = float(np.max(np.linalg.norm(pr - cen[None, :], axis=1)))
    return cen, max_r, pr


def _grid_components(grid):
    n = grid.shape[0]
    vis = np.zeros_like(grid, dtype=bool)
    comps = []
    for i in range(n):
        for j in range(n):
            if grid[i, j] > 0 and not vis[i, j]:
                stack = [(i, j)]
                vis[i, j] = True
                cells = []
                mass = 0
                while stack:
                    a, b = stack.pop()
                    cells.append((a, b)); mass += int(grid[a, b])
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            if da == 0 and db == 0:
                                continue
                            na, nb = a + da, b + db
                            if 0 <= na < n and 0 <= nb < n and not vis[na, nb] and grid[na, nb] > 0:
                                vis[na, nb] = True
                                stack.append((na, nb))
                comps.append({"cells": cells, "mass": int(mass), "n_cells": len(cells)})
    return comps


def depth_spatial_evidence(corners, pose, depth, K, close_override=None):
    """Reproduce t16 depth_evidence exactly, plus spatial decomposition.

    close_override: optional bool mask over valid samples for synthetic global
    occlusion tests (None = real depth).
    """
    corners = np.asarray(corners, np.float64)
    depth = np.asarray(depth)
    corners_d = corners / 3.0
    xmin = max(0, int(math.floor(corners_d[:, 0].min())))
    xmax = min(depth.shape[1] - 1, int(math.ceil(corners_d[:, 0].max())))
    ymin = max(0, int(math.floor(corners_d[:, 1].min())))
    ymax = min(depth.shape[0] - 1, int(math.ceil(corners_d[:, 1].max())))
    out = {
        "sample_count": 0, "depth_evidence": 0, "depth_dz": 0.0,
        "valid_ratio": 0.0, "nvalid": 0, "close_frac": 0.0, "nclose": 0,
        "all_resid_med_m": None, "close_resid_med_m": None,
        "grid4x4_close_counts": [[0] * GRID_N for _ in range(GRID_N)],
        "grid4x4_valid_counts": [[0] * GRID_N for _ in range(GRID_N)],
        "grid4x4_close_fraction": [[0.0] * GRID_N for _ in range(GRID_N)],
        "occupied_cells_close": 0, "occupied_cells_close_frac": 0.0,
        "occupied_cells_valid": 0,
        "largest_connected_close_mass": 0, "largest_connected_mass_frac": 0.0,
        "largest_connected_cells": 0, "largest_connected_cells_frac_of_occupied": 0.0,
        "largest_connected_cells_frac_of_grid": 0.0,
        "close_in_rim_frac": 0.0, "close_in_edge_frac": 0.0,
        "close_in_protected_frac": 0.0, "close_outside_protected_frac": 0.0,
        "rim_projected_center": None, "rim_projected_radius_px": None,
        "depth_state": "UNAVAILABLE", "depth_conflict_type": "NONE",
        "localized_rule": None,
    }
    if xmax <= xmin or ymax <= ymin:
        out["depth_state"] = "UNAVAILABLE"
        return out
    gx = np.linspace(xmin, xmax, 24)
    gy = np.linspace(ymin, ymax, 24)
    samples = []
    for y in gy:
        for x in gx:
            if t16.inside_polygon(x, y, corners_d):
                samples.append((x, y))
    if not samples:
        out["depth_state"] = "UNAVAILABLE"
        return out
    if len(samples) > 200:
        idx = np.linspace(0, len(samples) - 1, 200).astype(int)
        samples = [samples[i] for i in idx]
    out["sample_count"] = len(samples)
    rvec, tvec = pose
    R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))
    t = np.asarray(tvec, float).reshape(3)
    H = _board_homography(corners)
    rim_c, rim_r, _ = _rim_projection(pose, K)
    out["rim_projected_center"] = [float(rim_c[0]), float(rim_c[1])]
    out["rim_projected_radius_px"] = float(rim_r)
    rim_limit = RIM_IMAGE_RADIUS_FACTOR * rim_r

    valid_res = []
    valid_uv = []
    valid_bxy = []
    close_res = []
    close_uv = []
    close_bxy = []
    grid_close = np.zeros((GRID_N, GRID_N), dtype=int)
    grid_valid = np.zeros((GRID_N, GRID_N), dtype=int)
    n_valid = 0
    for xd, yd in samples:
        z = float(depth[int(round(yd)), int(round(xd))])
        if not (math.isfinite(z) and t16.DEPTH_MIN < z < t16.DEPTH_MAX):
            continue
        u = (xd + 0.5) * 3.0 - 0.5
        v = (yd + 0.5) * 3.0 - 0.5
        zexp = t16.expected_z(u, v, R, t, K)
        if zexp is None:
            continue
        n_valid += 1
        dz = z - zexp
        is_close = bool(z < zexp - t16.CLOSE_MARGIN)
        if close_override is not None and n_valid - 1 < len(close_override):
            is_close = bool(close_override[n_valid - 1])
        b = _project_to_board(H, u, v)
        valid_res.append(dz); valid_uv.append((u, v))
        if b is not None:
            valid_bxy.append(b)
            ix = min(GRID_N - 1, max(0, int(b[0] / et.W * GRID_N)))
            iy = min(GRID_N - 1, max(0, int(b[1] / et.H * GRID_N)))
            grid_valid[iy, ix] += 1
        else:
            ix = iy = 0
        if is_close:
            close_res.append(dz); close_uv.append((u, v))
            if b is not None:
                close_bxy.append(b)
            if b is not None:
                grid_close[iy, ix] += 1
    ratio = n_valid / 200.0
    close_frac = (len(close_res) / float(n_valid)) if n_valid else 0.0
    dz_close = float(np.median(close_res)) if close_res else 0.0
    ev = 0 if ratio < t16.DEPTH_MIN_VALID else (3 if close_frac > t16.CLOSE_FRAC else 2)
    out.update({
        "depth_evidence": int(ev), "depth_dz": float(dz_close),
        "valid_ratio": float(ratio), "nvalid": int(n_valid),
        "close_frac": float(close_frac), "nclose": int(len(close_res)),
        "all_resid_med_m": float(np.median(valid_res)) if valid_res else None,
        "close_resid_med_m": float(np.median(close_res)) if close_res else None,
        "grid4x4_close_counts": grid_close.tolist(),
        "grid4x4_valid_counts": grid_valid.tolist(),
    })
    if close_res:
        out["grid4x4_close_fraction"] = (grid_close / float(len(close_res))).tolist()
        out["occupied_cells_close"] = int((grid_close > 0).sum())
        out["occupied_cells_close_frac"] = float(out["occupied_cells_close"] / float(GRID_N * GRID_N))
    out["occupied_cells_valid"] = int((grid_valid > 0).sum())
    if close_res:
        comps = _grid_components(grid_close)
        if comps:
            best = max(comps, key=lambda c: (c["mass"], c["n_cells"]))
            occ = max(1, out["occupied_cells_close"])
            out["largest_connected_close_mass"] = int(best["mass"])
            out["largest_connected_mass_frac"] = float(best["mass"] / max(1, len(close_res)))
            out["largest_connected_cells"] = int(best["n_cells"])
            out["largest_connected_cells_frac_of_occupied"] = float(best["n_cells"] / occ)
            out["largest_connected_cells_frac_of_grid"] = float(best["n_cells"] / float(GRID_N * GRID_N))
    if close_res:
        rim_hits = 0; edge_hits = 0; prot_hits = 0
        for k, (u, v) in enumerate(close_uv):
            in_rim = float(np.linalg.norm(np.array([u, v]) - rim_c)) <= rim_limit
            if k < len(close_bxy):
                bx, by = close_bxy[k]
                d_edge = min(bx, et.W - bx, by, et.H - by)
                in_edge = bool(d_edge <= BOARD_EDGE_PROTECT_M)
            else:
                in_edge = False
            rim_hits += int(in_rim); edge_hits += int(in_edge)
            prot_hits += int(in_rim or in_edge)
        nc = float(len(close_res))
        out["close_in_rim_frac"] = float(rim_hits / nc)
        out["close_in_edge_frac"] = float(edge_hits / nc)
        out["close_in_protected_frac"] = float(prot_hits / nc)
        out["close_outside_protected_frac"] = float(1.0 - prot_hits / nc)
    # layered depth state
    if ev == 0:
        out["depth_state"] = "UNAVAILABLE"
        out["depth_conflict_type"] = "NONE"
    elif ev == 2:
        out["depth_state"] = "CLEAR"
        out["depth_conflict_type"] = "NONE"
    elif ev == 3:
        localized = bool(
            out["close_in_protected_frac"] >= LOCALIZED_PROTECTED_FRAC_MIN
            and out["occupied_cells_close"] <= LOCALIZED_OCCUPIED_CELLS_MAX
            and out["largest_connected_mass_frac"] >= LOCALIZED_LCC_MASS_FRAC_MIN
        )
        out["localized_rule"] = {
            "close_protected_frac": out["close_in_protected_frac"],
            "occupied_cells_close": out["occupied_cells_close"],
            "largest_connected_mass_frac": out["largest_connected_mass_frac"],
            "localized": localized,
        }
        if localized:
            out["depth_state"] = "LOCALIZED_FOREGROUND"
            out["depth_conflict_type"] = "LOCALIZED_FOREGROUND"
        else:
            out["depth_state"] = "GLOBAL_OCCLUSION"
            out["depth_conflict_type"] = "GLOBAL_OCCLUSION"
    return out


def visual_state(row):
    ok = bool(row.get("ok", False))
    support = float(row.get("support", 0.0))
    rms = float(row.get("rms", 0.0)) if ok else 0.0
    low_run = int(row.get("low_run", 0))
    x_out = bool(row.get("x_out", False))
    area_jump = bool(row.get("area_jump", False))
    old_box = bool(row.get("old_box", not ok))
    failure = None
    if not ok:
        failure = "VISUAL_SOLVE_FAIL"
    elif low_run >= 2:
        failure = "VISUAL_LOW_SUPPORT"
    elif x_out:
        failure = "VISUAL_OUT_OF_FRAME"
    elif area_jump:
        failure = "VISUAL_AREA_JUMP"
    reliable = failure is None
    if support >= 0.75 and rms <= 2.0:
        qclass = "HIGH"
    elif support >= t16.SUPPORT_THR and rms <= 5.0:
        qclass = "MEDIUM"
    else:
        qclass = "LOW"
    return {
        "visual_ok": ok,
        "visual_reliable": bool(reliable),
        "visual_failure_type": failure,
        "visual_quality": {
            "class": qclass, "support": support, "rms": rms,
            "low_run": low_run, "x_out": x_out, "area_jump": area_jump,
            "old_box": old_box,
        },
    }


def decouple_publish(row, depth_feat):
    vs = visual_state(row)
    ds = depth_feat["depth_state"]
    ctype = depth_feat["depth_conflict_type"]
    if not vs["visual_reliable"]:
        decision = "INVALID"
        label = "INVALID:" + vs["visual_failure_type"]
        reason = vs["visual_failure_type"]
        warning = None
    else:
        if ds == "CLEAR":
            decision = "MEASURED"; label = "MEASURED"; reason = "NONE"; warning = None
        elif ds == "LOCALIZED_FOREGROUND":
            decision = "MEASURED"; label = "MEASURED+DEPTH_CONFLICT_LOCALIZED"
            reason = "DEPTH_CONFLICT_LOCALIZED"; warning = "DEPTH_CONFLICT_LOCALIZED"
        elif ds == "GLOBAL_OCCLUSION":
            decision = "INVALID"; label = "INVALID:OCCLUDED_GLOBAL"
            reason = "OCCLUDED_GLOBAL"; warning = None
        else:  # UNAVAILABLE
            decision = "MEASURED"; label = "MEASURED+DEPTH_UNKNOWN"
            reason = "DEPTH_UNKNOWN"; warning = "DEPTH_UNKNOWN"
    out = dict(vs)
    out.update({
        "depth_state": ds,
        "depth_conflict_type": ctype,
        "publish_decision": decision,
        "publish_status": 1 if decision == "MEASURED" else 3,
        "publish_reason": reason,
        "publish_warning": warning,
        "publish_label": label,
        "orig_status": int(row.get("status", 0)),
        "orig_state_reason": int(row.get("state_reason", 0)),
        "orig_depth_evidence": int(row.get("depth_evidence", depth_feat["depth_evidence"])),
        "orig_depth_dz": float(row.get("depth_dz", depth_feat["depth_dz"])),
        "orig_depth_valid_ratio": float(row.get("depth_valid_ratio", depth_feat["valid_ratio"])),
        "orig_depth_nvalid": int(row.get("depth_nvalid", depth_feat["nvalid"])),
        "depth_evidence": int(depth_feat["depth_evidence"]),
        "depth_dz": float(depth_feat["depth_dz"]),
        "depth_valid_ratio": float(depth_feat["valid_ratio"]),
        "depth_nvalid": int(depth_feat["nvalid"]),
        "depth_all_resid_med_m": depth_feat["all_resid_med_m"],
        "depth_close_resid_med_m": depth_feat["close_resid_med_m"],
    })
    return out
