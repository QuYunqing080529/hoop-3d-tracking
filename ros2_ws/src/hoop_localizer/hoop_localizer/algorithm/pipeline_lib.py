#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-c287-pipeline: reconciled state decoupling, hoop x_out fix, tentative,
and relocalization candidate validation. Offline only; no tracker edits.
"""
import json
import math
import sys
import numpy as np
import cv2

import c44_common as C  # noqa: E402
from c44_common import et, t16  # noqa: E402
import state_decouple_lib as SD  # noqa: E402

D_RIM3 = np.array([[0.525, 0.150, 0.3505]], np.float64)
IMG_W = float(t16.W_IMG)
IMG_H = float(t16.H_IMG)

# Frozen relocalization / pipeline constants
TRIGGER_N = 3
RELOC_LOCAL_RADIUS_PX = 80.0
RELOC_MAX_TRY = 5
RELOC_WINDOW = 6.0
GATE_N_MIN = 20
GATE_ABS_M = 0.070
GATE_SIGNED_MIN_M = -0.025
GATE_RIM_EXCL_PX = 160.0

_GRID_X = np.linspace(0.10 * et.W, 0.90 * et.W, 20)
_GRID_Y = np.linspace(0.10 * et.H, 0.90 * et.H, 20)
_GRID_PTS = np.array([[x, y, 0.0] for y in _GRID_Y for x in _GRID_X], np.float64)


def _convex(corners):
    c = np.asarray(corners, float)
    s = []
    for i in range(4):
        a = c[i]; b = c[(i + 1) % 4]; d = c[(i + 2) % 4]
        s.append(float(np.cross(b - a, d - b)))
    s = np.asarray(s, float)
    return bool(np.all(s > 0) or np.all(s < 0))


def corners_inside_image(corners):
    c = np.asarray(corners, float)
    return bool(np.all(c[:, 0] >= 0.0) and np.all(c[:, 0] <= IMG_W - 1.0) and
                np.all(c[:, 1] >= 0.0) and np.all(c[:, 1] <= IMG_H - 1.0))


def hoop_px(pose, K):
    p = et.project(pose, K, D_RIM3)[0]
    return [float(p[0]), float(p[1])]


def hoop_in_image(pose, K):
    p = et.project(pose, K, D_RIM3)[0]
    return bool(0.0 <= p[0] <= IMG_W - 1.0 and 0.0 <= p[1] <= IMG_H - 1.0)


def visual_state_v2(row, pose, corners, K):
    """New x_out criterion: hoop center out of image (not any corner)."""
    ok = bool(row.get("ok", False))
    support = float(row.get("support", 0.0))
    rms = float(row.get("rms", 0.0)) if ok else 0.0
    low_run = int(row.get("low_run", 0))
    area_jump = bool(row.get("area_jump", False))
    old_box = bool(row.get("old_box", not ok))
    c = np.asarray(corners, float)
    corners_out = bool(np.any(c[:, 0] < 0.0) or np.any(c[:, 0] > IMG_W - 1.0) or
                       np.any(c[:, 1] < 0.0) or np.any(c[:, 1] > IMG_H - 1.0))
    hp = hoop_px(pose, K)
    hoop_out = not (0.0 <= hp[0] <= IMG_W - 1.0 and 0.0 <= hp[1] <= IMG_H - 1.0)
    partial_board = bool(corners_out and not hoop_out)
    failure = None
    if not ok:
        failure = "VISUAL_SOLVE_FAIL"
    elif low_run >= 2:
        failure = "VISUAL_LOW_SUPPORT"
    elif hoop_out:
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
        "visual_ok": ok, "visual_reliable": bool(reliable),
        "visual_failure_type": failure,
        "visual_quality": {
            "class": qclass, "support": support, "rms": rms,
            "low_run": low_run, "x_out_corners": corners_out,
            "hoop_out": bool(hoop_out), "hoop_px": hp,
            "partial_board": partial_board, "area_jump": area_jump,
            "old_box": old_box,
        },
        "visual_quality_class": qclass,
        "hoop_px": hp, "hoop_out": bool(hoop_out),
        "corners_out": bool(corners_out), "partial_board": partial_board,
    }


def prediction_quality_low(row):
    ms = row.get("motion_stats")
    if ms is None:
        return False
    if not ms.get("reliable", True):
        return True
    if float(ms.get("inlier_ratio", 1.0)) < 0.60:
        return True
    if int(ms.get("n_inliers", 9999)) < 150:
        return True
    return False


def publish_v2(row, pose, corners, depth_feat, K, prediction_reliable=None):
    vs = visual_state_v2(row, pose, corners, K)
    ds = depth_feat["depth_state"]
    ctype = depth_feat["depth_conflict_type"]
    if prediction_reliable is None:
        prediction_reliable = bool(row.get("prediction_reliable", True))
    pq_low = prediction_quality_low(row)
    tentative = bool((not vs["visual_reliable"]) or (vs["visual_quality_class"] == "LOW") or
                     (ds == "GLOBAL_OCCLUSION") or (not prediction_reliable) or pq_low)
    warnings = []
    if vs["partial_board"]:
        warnings.append("PARTIAL_BOARD")
    if not vs["visual_reliable"]:
        decision = "INVALID"
        core_label = "INVALID:" + vs["visual_failure_type"]
        reason = vs["visual_failure_type"]
        label = core_label
    else:
        if ds == "CLEAR":
            decision = "MEASURED"; core_label = "MEASURED"; reason = "NONE"
        elif ds == "LOCALIZED_FOREGROUND":
            decision = "MEASURED"; core_label = "MEASURED+DEPTH_CONFLICT_LOCALIZED"
            reason = "DEPTH_CONFLICT_LOCALIZED"; warnings.insert(0, "DEPTH_CONFLICT_LOCALIZED")
        elif ds == "GLOBAL_OCCLUSION":
            decision = "INVALID"; core_label = "INVALID:OCCLUDED_GLOBAL"
            reason = "OCCLUDED_GLOBAL"
        else:
            decision = "MEASURED"; core_label = "MEASURED+DEPTH_UNKNOWN"
            reason = "DEPTH_UNKNOWN"; warnings.insert(0, "DEPTH_UNKNOWN")
        extra_warn = [w for w in warnings if w not in core_label]
        label = core_label + (("+" + "+".join(extra_warn)) if (extra_warn and decision == "MEASURED") else "")
    out = dict(vs)
    out.update({
        "depth_state": ds, "depth_conflict_type": ctype,
        "publish_decision": decision,
        "publish_status": 1 if decision == "MEASURED" else 3,
        "publish_reason": reason,
        "publish_core_label": core_label,
        "publish_label": label,
        "publish_warnings": warnings,
        "publish_warning": warnings[0] if warnings else None,
        "publish_confidence": "TENTATIVE" if tentative else "TRUSTED",
        "tentative": tentative,
        "prediction_quality_low": bool(pq_low),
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
        "close_frac": float(depth_feat["close_frac"]),
        "nclose": int(depth_feat["nclose"]),
        "depth_all_resid_med_m": depth_feat["all_resid_med_m"],
        "depth_close_resid_med_m": depth_feat["close_resid_med_m"],
        "grid4x4_close_counts": depth_feat["grid4x4_close_counts"],
        "occupied_cells_close": int(depth_feat["occupied_cells_close"]),
        "occupied_cells_close_frac": float(depth_feat["occupied_cells_close_frac"]),
        "largest_connected_mass_frac": float(depth_feat["largest_connected_mass_frac"]),
        "largest_connected_cells": int(depth_feat["largest_connected_cells"]),
        "close_in_protected_frac": float(depth_feat["close_in_protected_frac"]),
        "close_in_rim_frac": float(depth_feat["close_in_rim_frac"]),
        "close_in_edge_frac": float(depth_feat["close_in_edge_frac"]),
        "depth_localized_rule": depth_feat.get("localized_rule"),
    })
    return out


def depth_plane_gate_candidate(pose, depth, K):
    """Frozen c44-verify structural depth-plane check for a candidate pose."""
    rv, tv = pose
    R, _ = cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))
    t = np.asarray(tv, float).reshape(3)
    pc = _GRID_PTS @ R.T + t
    z = pc[:, 2]
    if np.any(z <= 0.1):
        return None
    uv = (K @ pc.T).T
    u = uv[:, 0] / z; v = uv[:, 1] / z
    rim = et.project(pose, K, D_RIM3)[0]
    mask = np.hypot(u - rim[0], v - rim[1]) >= GATE_RIM_EXCL_PX
    xi = np.rint((u + 0.5) / 3.0 - 0.5).astype(int)
    yi = np.rint((v + 0.5) / 3.0 - 0.5).astype(int)
    depth = np.asarray(depth)
    mask &= (xi >= 0) & (xi < depth.shape[1]) & (yi >= 0) & (yi < depth.shape[0])
    if int(mask.sum()) < GATE_N_MIN:
        return None
    zm = depth[yi[mask], xi[mask]]
    ze = z[mask]
    valid = np.isfinite(zm) & (zm > t16.DEPTH_MIN) & (zm < t16.DEPTH_MAX)
    n = int(valid.sum())
    if n < GATE_N_MIN:
        return None
    res = zm[valid] - ze[valid]
    abs_med = float(np.median(np.abs(res)))
    signed_med = float(np.median(res))
    return {"n": n, "abs_med_m": abs_med, "signed_med_m": signed_med,
            "ok": bool(abs_med <= GATE_ABS_M and signed_med >= GATE_SIGNED_MIN_M)}


def relocalize_from_global(frame_idx, gray_img, depth_img, K, p_e,
                           current_corners, global_candidates):
    """Find local/global relocalization candidate passing frozen structural gate
    and frozen tracker refinement. Returns dict or None. Uses no gold."""
    if not global_candidates:
        return {"attempted": False, "success": False,
                "fail_reason": "global_pool_unavailable"}
    depth = np.asarray(depth_img)
    curr = np.asarray(current_corners, float)
    cand_list = []
    for cand in global_candidates:
        pp = cand.get("pose")
        if pp is None:
            continue
        pose = (np.asarray(pp[0], float).reshape(3), np.asarray(pp[1], float).reshape(3))
        c = C.pose_corners(pose, K)
        if not corners_inside_image(c):
            continue
        if not _convex(c):
            continue
        dm = float(np.mean(np.linalg.norm(c - curr, axis=1)))
        if dm > RELOC_LOCAL_RADIUS_PX:
            continue
        gt = depth_plane_gate_candidate(pose, depth, K)
        if not gt or not gt["ok"]:
            continue
        cand_list.append({"pose": pose, "corners": c, "dist_px": dm,
                          "gate": gt, "identity_key": cand.get("identity_key"),
                          "support_approx": cand.get("support_approx"),
                          "rms_approx": cand.get("rms_approx")})
    if not cand_list:
        return {"attempted": True, "success": False, "fail_reason": "no_candidate_passed_structural_gate",
                "n_passed_gate": 0, "n_raw": len(global_candidates)}
    cand_list.sort(key=lambda z: (z["gate"]["abs_med_m"], z["dist_px"]))
    tried = []
    for cand in cand_list[:RELOC_MAX_TRY]:
        r = et.track_once(np.asarray(gray_img), cand["pose"], K, p_e,
                          RELOC_WINDOW, c=C.C_SCALE)
        ok = bool(r.get("ok"))
        if not ok:
            tried.append({"identity": cand["identity_key"], "ok": False,
                          "reason": r.get("reason", "")})
            continue
        pose_new = (np.asarray(r["pose"][0], float).reshape(3),
                    np.asarray(r["pose"][1], float).reshape(3))
        corners_new = C.pose_corners(pose_new, K)
        if not _convex(corners_new):
            tried.append({"identity": cand["identity_key"], "ok": False,
                          "reason": "nonconvex_refined"})
            continue
        gt2 = depth_plane_gate_candidate(pose_new, depth, K)
        if not gt2 or not gt2["ok"]:
            tried.append({"identity": cand["identity_key"], "ok": False,
                          "reason": "refined_depth_gate_failed",
                          "gate": gt2})
            continue
        return {"attempted": True, "success": True, "pose": pose_new,
                "corners": corners_new, "track_result": r,
                "candidate_gate": cand["gate"], "refined_gate": gt2,
                "candidate_dist_px": cand["dist_px"],
                "identity_key": cand["identity_key"],
                "support_approx": cand["support_approx"],
                "rms_approx": cand["rms_approx"],
                "n_passed_gate": len(cand_list), "n_raw": len(global_candidates),
                "tried": tried}
    return {"attempted": True, "success": False, "fail_reason": "all_refine_failed",
            "n_passed_gate": len(cand_list), "n_raw": len(global_candidates),
            "tried": tried}
