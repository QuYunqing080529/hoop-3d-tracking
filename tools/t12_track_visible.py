#!/usr/bin/env python3
"""T12 resume: T9b tracking from the saved frame-24 pose, with visibility stop."""
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et  # noqa: E402

BASE = "/mnt/f/bigtask"
BAG = ("/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
       "Stream_20261204_233735_531/recording.mcap")
BAGINFO = BASE + "/data/baginfo/Stream_20261204_233735_531.json"
OUT = BASE + "/work/T12"
TRACK = OUT + "/track.json"
W = 960
H = 720


def segment_visible(p0, p1, w=W, h=H):
    """Liang-Barsky: length of the segment inside [0,w-1] x [0,h-1]."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    full = math.hypot(dx, dy)
    if full < 1e-12:
        return 0.0
    xmin, ymin, xmax, ymax = 0.0, 0.0, w - 1.0, h - 1.0
    p = [-dx, dx, -dy, dy]
    q = [x0 - xmin, xmax - x0, y0 - ymin, ymax - y0]
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-15:
            if qi < 0.0:
                return 0.0
            continue
        r = qi / pi
        if pi < 0.0:
            u1 = max(u1, r)
        else:
            u2 = min(u2, r)
        if u1 > u2:
            return 0.0
    return max(0.0, u2 - u1) * full


def visibility(corners):
    c = np.asarray(corners, np.float64)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    vis = []
    lengths = []
    for a, b in edges:
        full = float(np.linalg.norm(c[b] - c[a]))
        lengths.append(full)
        vis.append(segment_visible(c[a], c[b]))
    total = sum(lengths)
    ratio = float(sum(vis) / total) if total > 1e-12 else 0.0
    return ratio, {name: float(v / L) if L > 1e-12 else 0.0
                   for name, v, L in zip(et.EDGE_NAMES, vis, lengths)}


def out40(corners):
    c = np.asarray(corners, np.float64)
    over = np.maximum.reduce([
        -c[:, 0], c[:, 0] - (W - 1), -c[:, 1], c[:, 1] - (H - 1)])
    return over > 40.0


def main():
    doc = json.load(open(TRACK))
    if not doc.get("rows"):
        raise SystemExit("no rows in track.json")
    shutil.copyfile(TRACK, OUT + "/track_until_frame24.json")
    rows = doc["rows"]
    # add visibility fields to existing 0..24 rows
    for r in rows:
        ratio, edge_ratio = visibility(r["corners"])
        r["visible_ratio"] = ratio
        r["visibility_limited"] = bool(0.60 <= ratio < 0.80)
        r["edge_visible_ratio"] = edge_ratio
        r["out40"] = out40(r["corners"]).tolist()
    print("resume_from", rows[-1]["frame_index"],
          "pose", rows[-1]["pose"], flush=True)

    bi = json.load(open(BAGINFO))
    K = et.K_from(bi)
    frames = et.read_frames(BAG)
    pe = doc["p_e"]
    tau = doc["tau"]
    pose = (np.asarray(rows[-1]["pose"][0], np.float64),
            np.asarray(rows[-1]["pose"][1], np.float64))
    low_run = 0
    high_run = 0
    out40_run = np.zeros(4, int)
    stop = None
    for idx in range(rows[-1]["frame_index"] + 1, len(frames)):
        fr = frames[idx]
        r = et.track_once(fr["gray"], pose, K, pe, 6.0)
        ok = bool(r.get("ok"))
        if ok:
            pose = r["pose"]
        corners = et.pose_to_corners(pose, K)
        support = float(r.get("support", 0.0))
        edges = {}
        for e, name in enumerate(et.EDGE_NAMES):
            s = r.get("edges", {}).get(e, {}) if r.get("edges") else {}
            edges[name] = {
                "delta": s.get("delta"), "sigma": s.get("sigma"),
                "support": s.get("support"),
                "valid_ratio": s.get("valid_ratio"),
                "n": s.get("n"), "downweighted": s.get("downweighted"),
            }
        ratio, edge_ratio = visibility(corners)
        o40 = out40(corners)
        row = {
            "frame_index": idx, "stamp": fr["stamp"], "ok": ok,
            "reason": r.get("reason", ""), "support": support,
            "iterations": int(r.get("iterations", 0)),
            "rms": r.get("rms"), "n_valid": r.get("n_valid", 0),
            "corners": np.asarray(corners, float).tolist(),
            "visible_ratio": ratio, "visibility_limited": bool(0.60 <= ratio < 0.80),
            "edge_visible_ratio": edge_ratio, "out40": o40.tolist(),
            "edges": edges,
            "pose": [np.asarray(pose[0]).reshape(3).tolist(),
                     np.asarray(pose[1]).reshape(3).tolist()],
        }
        rows.append(row)

        if support < 0.40:
            low_run += 1
        else:
            low_run = 0
        if low_run >= 3:
            stop = {"kind": "loss_support", "frame": idx,
                    "detail": f"{low_run} consecutive support < 0.40"}
            break

        any_big = any((s.get("delta") is not None and
                       abs(float(s["delta"])) > 2.0)
                      for s in edges.values())
        high_run = high_run + 1 if any_big else 0
        if high_run >= 10:
            stop = {"kind": "edge_delta", "frame": idx,
                    "detail": f"{high_run} consecutive frames with any |delta_e| > 2.0"}
            break

        # new visible-outline criterion
        if ratio < 0.60:
            stop = {"kind": "visible_ratio", "frame": idx,
                    "detail": f"visible_ratio={ratio:.4f} < 0.60"}
            break

        # divergence: any single corner out by >40 px for 5 consecutive frames
        out40_run = np.where(o40, out40_run + 1, 0)
        if out40_run.max() >= 5:
            stop = {"kind": "out40", "frame": idx,
                    "detail": f"out40_run={out40_run.tolist()}"}
            break

        c = np.asarray(corners, np.float64)
        cross = []
        for i in range(4):
            a, b, d = c[i], c[(i + 1) % 4], c[(i + 2) % 4]
            cross.append(float(np.cross(b - a, d - b)))
        cross = np.asarray(cross)
        if not (np.all(cross > 0) or np.all(cross < 0)):
            stop = {"kind": "nonconvex", "frame": idx,
                    "detail": f"cross={cross.tolist()}"}
            break

        if idx % 50 == 0:
            print(f"frame={idx} support={support:.3f} vis={ratio:.3f} "
                  f"ok={ok} rows={len(rows)}", flush=True)

    doc["rows"] = rows
    doc["stop"] = stop
    doc["criteria"] = {
        "visible_ratio": "edge-length weighted; <0.60 stop; 0.60-0.80 limited",
        "out40": "any corner outside by >40 px for 5 consecutive frames",
        "support_loss": "3 consecutive support < 0.40",
        "edge_delta": "any |delta_e| > 2.0 px for 10 consecutive frames",
        "nonconvex": "quadrilateral not convex",
    }
    doc["resumed_from_frame"] = 24
    with open(TRACK, "w") as f:
        json.dump(doc, f, indent=2)
    sup = np.array([r["support"] for r in rows])
    vr = np.array([r["visible_ratio"] for r in rows])
    print("STOP", json.dumps(stop), flush=True)
    print("rows", len(rows), "last", rows[-1]["frame_index"],
          "support min/median", float(sup.min()), float(np.median(sup)),
          "visible min/median", float(vr.min()), float(np.median(vr)),
          flush=True)


if __name__ == "__main__":
    main()
