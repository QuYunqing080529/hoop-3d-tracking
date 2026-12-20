#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""Shared helpers for G1-c44 multi-start tracking experiment."""
import glob
import hashlib
import json
import os
import sys

import cv2
import numpy as np

BASE = "/mnt/f/bigtask"
ML = "/mnt/f/bigtask_ml"
OUT = BASE + "/work/G1_c44"
CACHE = BASE + "/work/G1_wb/cache"
BAGINFO = BASE + "/data/baginfo/Stream_20261204_233804_453.json"
CLICKS_F = BASE + "/data/frames/233804_453/clicks_F.json"
FROZEN_C1 = BASE + "/work/G1_demo/c_C1.json"

import t9_tracker as et  # noqa: E402
import t16_run as t16  # noqa: E402
import build_human_gold as bhg  # noqa: E402

W, H = 960, 720
D_RIM = np.array([0.525, 0.150, 0.3505], np.float64)
C_SCALE = 2.0
WIN = 6.0
EDGES = ["top", "right", "bottom", "left"]
CORNER_NAMES = ["TL", "TR", "BR", "BL"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resolve_origin(origin):
    if origin is None:
        return None
    cand = [
        origin,
        os.path.join(ML, origin),
        os.path.join(BASE, origin),
    ]
    for c in cand:
        if os.path.isfile(c):
            return c
    return None


def load_c_gold():
    """Load C labels_human gold + exact source human corners (unrounded)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(ML, "data/labels_human/C_*.json"))):
        hid = os.path.basename(path)[:-5]
        doc = json.load(open(path))
        f = int(doc["frame"])
        gold_corners = np.asarray(doc["corners"], np.float64)
        origin = doc.get("origin")
        src = resolve_origin(origin)
        exact = None
        if src is not None:
            if src.endswith(".json") and "/labels/" in src:
                d = json.load(open(src))
                if isinstance(d.get("points"), list) and len(d["points"]) == 8:
                    exact = np.asarray(bhg.human_corners(d["points"]), np.float64)
            if exact is None:
                d = json.load(open(src))
                if isinstance(d.get("points"), list) and len(d["points"]) == 8:
                    # clicks*-style JSON: line intersections by t9_tracker.human_corners
                    exact = np.asarray(et.human_corners(src), np.float64)
        if exact is None:
            exact = gold_corners.copy()
        out[f] = {
            "id": hid,
            "frame": f,
            "corners": gold_corners,
            "exact_human_corners": exact,
            "origin": origin,
            "origin_resolved": src,
            "visibility": doc.get("visibility"),
            "category": None,
        }
    # categories from dataset_index
    di = json.load(open(os.path.join(ML, "data/dataset_index.json")))
    by_id = {x["id"]: x for x in di["frames"]}
    for f, rec in out.items():
        rec["category"] = by_id[rec["id"]]["category"]
    return out


def pnp_pose(corners, K):
    rms, rvec, tvec = et.pnp(np.asarray(corners, np.float64), K)
    return {
        "pnp_rms_px": float(rms),
        "rvec": np.asarray(rvec, np.float64).reshape(3),
        "tvec": np.asarray(tvec, np.float64).reshape(3),
    }


def hoop_center(pose):
    R, _ = cv2.Rodrigues(np.asarray(pose[0], np.float64).reshape(3, 1))
    return R @ D_RIM + np.asarray(pose[1], np.float64).reshape(3)


def pose_corners(pose, K):
    return np.asarray(et.pose_to_corners(pose, K), np.float64)


def edge_metrics(corners, gold):
    """Per-edge signed normal distance, endpoint deviation, coverage span."""
    c = np.asarray(corners, np.float64)
    g = np.asarray(gold, np.float64)
    out = {}
    for i, name in enumerate(EDGES):
        a, b = i, (i + 1) % 4
        g0, g1 = g[a], g[b]
        p0, p1 = c[a], c[b]
        vec = g1 - g0
        Lg = float(np.linalg.norm(vec))
        u = vec / max(Lg, 1e-9)
        n = np.array([-u[1], u[0]], np.float64)
        # sample predicted edge at 0.25/0.5/0.75, signed normal to gold line
        samples = p0[None, :] + np.array([0.25, 0.5, 0.75])[:, None] * (p1 - p0)[None, :]
        signed = (samples - g0[None, :]) @ n
        # endpoint distances to corresponding gold corners
        ep_dev = np.array([np.linalg.norm(p0 - g0), np.linalg.norm(p1 - g1)])
        # projected span along gold edge, fraction of gold edge covered
        s0 = float((p0 - g0) @ u)
        s1 = float((p1 - g0) @ u)
        lo, hi = min(s0, s1), max(s0, s1)
        overlap = max(0.0, min(hi, Lg) - max(lo, 0.0))
        span = overlap / max(Lg, 1e-9)
        out[name] = {
            "signed_normal_mean_px": float(np.mean(signed)),
            "signed_normal_abs_median_px": float(np.median(np.abs(signed))),
            "signed_normal_samples_px": [float(x) for x in signed],
            "endpoint_dev_px": [float(ep_dev[0]), float(ep_dev[1])],
            "endpoint_dev_mean_px": float(np.mean(ep_dev)),
            "endpoint_dev_max_px": float(np.max(ep_dev)),
            "coverage_span_ratio": float(span),
            "gold_length_px": Lg,
            "pred_length_px": float(np.linalg.norm(p1 - p0)),
            "length_ratio": float(np.linalg.norm(p1 - p0)) / max(Lg, 1e-9),
        }
    return out


def angle_to_vertical(deg, u_sign=None):
    return deg
