#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-c44-motion: start-anchored LK+RANSAC motion prediction -> narrow window.

Offline diagnostic copy.  Does NOT modify tools/t9_tracker.py.  Uses frozen
et.track_once (G0 reference geometry) with the original polarity; only the
pre-update pose and search window are changed by this variant.
"""
import json
import math
import sys
import numpy as np
import cv2

import c44_common as C  # noqa: E402
from c44_common import et  # noqa: E402

# Frozen policy constants (do not tune after seeing evaluation results)
NARROW_WINDOW = 3.0
ORIGINAL_WINDOW = 6.0
WIDE_WINDOW = 12.0
POLY_EXPAND = 1.30
RING_INNER = 0.72
RING_OUTER = 1.08
LK_FB_MAX_PX = 0.75
RANSAC_REPROJ_PX = 2.5
MIN_INLIERS = 15
MIN_INLIER_RATIO = 0.35
MIN_HULL_RATIO = 0.12
MIN_SPAN_FRAC = 0.30
MIN_QUADRANTS = 3
PNP_MAX_RMS_PX = 8.0


def expand_poly(poly, factor=1.30):
    p = np.asarray(poly, np.float64)
    c = p.mean(axis=0)
    return c + (p - c) * factor


def warp_pts(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, np.asarray(H, np.float64))
    return out.reshape(-1, 2)


def polygon_mask(poly, shape, expand=RING_OUTER, inner=RING_INNER):
    """Board frame ring mask: excludes transparent interior/background and hoop."""
    h, w = shape[:2]
    c = np.asarray(poly, np.float64).mean(axis=0)
    p_out = c + (np.asarray(poly, np.float64) - c) * expand
    p_in = c + (np.asarray(poly, np.float64) - c) * inner
    m_out = np.zeros((h, w), np.uint8)
    m_in = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m_out, [np.round(p_out).astype(np.int32)], 255)
    cv2.fillPoly(m_in, [np.round(p_in).astype(np.int32)], 255)
    mask = cv2.bitwise_and(m_out, cv2.bitwise_not(m_in))
    return mask, p_out


def estimate_step_homography(prev_gray, cur_gray, poly_prev):
    """Board-region LK+RANSAC homography prev->cur with spatial reliability gate."""
    mask, exp_poly = polygon_mask(poly_prev, prev_gray.shape)
    mask_area = int(cv2.countNonZero(mask))
    poly_area = float(cv2.contourArea(np.asarray(poly_prev, np.float32)))
    stats = {
        "n_features": 0, "n_flow_good": 0, "n_inliers": 0,
        "inlier_ratio": None, "span_x_px": None, "span_y_px": None,
        "hull_ratio": None, "quadrants": None, "mask_area": mask_area,
        "poly_area": poly_area, "reliable": False, "reason": "",
    }
    if mask_area < 300 or poly_area < 200:
        stats["reason"] = "board_region_too_small"
        return None, stats
    p0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=500, qualityLevel=0.005, minDistance=7,
        blockSize=7, mask=mask)
    if p0 is None or len(p0) < 8:
        stats["reason"] = "too_few_features"
        return None, stats
    stats["n_features"] = int(len(p0))
    p1, st1, err1 = cv2.calcOpticalFlowPyrLK(
        prev_gray, cur_gray, p0, None, winSize=(21, 21), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p0b, st2, err2 = cv2.calcOpticalFlowPyrLK(
        cur_gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    q0 = p0.reshape(-1, 2)
    q1 = p1.reshape(-1, 2)
    qb = p0b.reshape(-1, 2)
    ok = ((st1.reshape(-1) == 1) & (st2.reshape(-1) == 1))
    fb = np.linalg.norm(q0 - qb, axis=1)
    ok &= (fb <= LK_FB_MAX_PX)
    h, w = prev_gray.shape[:2]
    ok &= ((q1[:, 0] >= 0) & (q1[:, 0] <= w - 1) &
           (q1[:, 1] >= 0) & (q1[:, 1] <= h - 1))
    stats["n_flow_good"] = int(ok.sum())
    if ok.sum() < 8:
        stats["reason"] = "too_few_flow_good"
        return None, stats
    a0 = q0[ok].astype(np.float64)
    a1 = q1[ok].astype(np.float64)
    H, inl = cv2.findHomography(a0, a1, cv2.RANSAC, RANSAC_REPROJ_PX,
                                maxIters=3000, confidence=0.995)
    if H is None or not np.all(np.isfinite(H)):
        stats["reason"] = "homography_failed"
        return None, stats
    inl = (inl.reshape(-1) == 1) if inl is not None else np.zeros(len(a0), bool)
    n_inl = int(inl.sum())
    stats["n_inliers"] = n_inl
    stats["inlier_ratio"] = float(n_inl / max(1, len(a0)))
    if n_inl < MIN_INLIERS or stats["inlier_ratio"] < MIN_INLIER_RATIO:
        stats["reason"] = "too_few_inliers_or_ratio"
        return None, stats
    pts = a0[inl]
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    stats["span_x_px"] = span_x
    stats["span_y_px"] = span_y
    hull = cv2.convexHull(pts.astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    stats["hull_ratio"] = float(hull_area / max(1e-9, poly_area))
    # quadrants relative to polygon bbox center
    p = np.asarray(poly_prev, float)
    cx, cy = 0.5 * (p[:, 0].min() + p[:, 0].max()), 0.5 * (p[:, 1].min() + p[:, 1].max())
    quad = np.zeros(4, int)
    qi = ((pts[:, 0] >= cx).astype(int) + 2 * (pts[:, 1] >= cy).astype(int))
    for q in range(4):
        quad[q] = int((qi == q).sum())
    stats["quadrants"] = [int(x) for x in quad]
    stats["n_quadrants_ge2"] = int(sum(1 for x in quad if x >= 2))
    # polygon dimensions
    pw = float(p[:, 0].max() - p[:, 0].min())
    ph = float(p[:, 1].max() - p[:, 1].min())
    if (span_x < max(15.0, MIN_SPAN_FRAC * pw) or
            span_y < max(15.0, MIN_SPAN_FRAC * ph) or
            stats["hull_ratio"] < MIN_HULL_RATIO or
            stats["n_quadrants_ge2"] < MIN_QUADRANTS):
        stats["reason"] = "spatial_distribution_insufficient"
        return None, stats
    # sanity of homography (area ratio and no singular/flip)
    area_prev = float(cv2.contourArea(np.asarray(poly_prev, np.float32)))
    warped_poly = warp_pts(H, poly_prev)
    area_cur = float(cv2.contourArea(warped_poly.astype(np.float32)))
    ratio = area_cur / max(1e-9, area_prev)
    if ratio < 0.25 or ratio > 4.0:
        stats["reason"] = "homography_area_ratio_invalid"
        return None, stats
    stats["area_ratio"] = float(ratio)
    stats["reliable"] = True
    stats["reason"] = "ok"
    return H, stats


def predicted_pose_from_homography(H_chain, start_corners, K):
    """Warp start reference corners via H_chain and solve reference PnP."""
    pc = warp_pts(H_chain, start_corners)
    rms, rv, tv = et.pnp(pc, K)
    return (np.asarray(rv, float).reshape(3), np.asarray(tv, float).reshape(3)), float(rms), pc


def check_corners_convex(corners):
    c = np.asarray(corners, float)
    # TL,TR,BR,BL clockwise-ish; convex if all cross products same sign
    s = []
    for i in range(4):
        a = c[i]; b = c[(i + 1) % 4]; d = c[(i + 2) % 4]
        s.append(np.cross(b - a, d - b))
    s = np.asarray(s)
    return bool(np.all(s > 0) or np.all(s < 0))


def track_once_motion(gray, pose_prev, K, p_e, window, max_iter=8, c=2.0):
    """Alias frozen tracker call; no geometry/polarity modifications."""
    return et.track_once(gray, pose_prev, K, p_e, window, max_iter=max_iter, c=c)


def load_fullimage_shadow():
    """Global full-image candidate pool from frozen G1-c-next (read-only)."""
    path = "/mnt/f/bigtask/work/G1_c_next/c287_decisions.json"
    d = json.load(open(path))
    by_f = {}
    for fr in d["frames"]:
        f = int(fr["frame"])
        g = fr["decisions"]["global"]
        by_f[f] = {
            "selected_corners": g.get("selected_corners"),
            "selected_exact": g.get("selected_exact"),
            "selected_identity": g.get("selected_identity"),
            "selected_corner_rms_px": g.get("selected_corner_rms_px"),
            "selected_gate": g.get("selected_gate"),
            "final_source": g.get("final_source"),
            "n_kept": len(fr.get("global_kept", [])),
        }
    return by_f, path
