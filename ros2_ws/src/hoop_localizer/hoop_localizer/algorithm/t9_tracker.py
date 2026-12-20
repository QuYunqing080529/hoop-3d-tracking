#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""T9b: edge pose tracker with per-edge offsets, polarity and robust weights."""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T9b"
W = 1.050
H = 0.750
IMG_TOPIC = "/camera/color/image/compressed"
EDGE_NAMES = ["top", "right", "bottom", "left"]


def load_baginfo(name):
    return json.load(open(BASE + "/data/baginfo/" + name + ".json"))


def K_from(info):
    return np.array(info["color"]["K"], np.float64).reshape(3, 3)


def bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = x - x0
    fy = y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy)
            + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy
            + img[y0 + 1, x0 + 1] * fx * fy)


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


def pnp(corners, K):
    obj = np.array([[0, H, 0], [W, H, 0], [W, 0, 0], [0, 0, 0]],
                   np.float32)
    ret, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj, corners, K, np.zeros((5, 1)), flags=cv2.SOLVEPNP_IPPE)
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec).reshape(3)
        if tvec[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros((5, 1)))
        rms = float(np.sqrt(np.mean(np.sum(
            (proj.reshape(-1, 2) - corners) ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, np.asarray(rvec).reshape(3), tvec)
    return best


def project(pose, K, pts3d):
    rvec, tvec = pose
    p, _ = cv2.projectPoints(pts3d.reshape(-1, 1, 3),
                             rvec.reshape(3, 1), tvec.reshape(3, 1),
                             K, np.zeros((5, 1)))
    return p.reshape(-1, 2)


def edge_geometry(pose, K):
    edges3d = [
        (np.array([0, H, 0.0]), np.array([W, H, 0.0])),
        (np.array([W, H, 0.0]), np.array([W, 0.0, 0.0])),
        (np.array([W, 0.0, 0.0]), np.array([0, 0.0, 0.0])),
        (np.array([0, 0.0, 0.0]), np.array([0, H, 0.0])),
    ]
    ts = (np.arange(40, dtype=np.float64) + 0.5) / 40.0
    pts3 = []
    ids = []
    for ei, (a, b) in enumerate(edges3d):
        for t in ts:
            pts3.append(a + t * (b - a))
            ids.append(ei)
    pts3 = np.asarray(pts3, np.float64)
    proj = project(pose, K, pts3)
    cen = project(pose, K, np.array([[W / 2, H / 2, 0.0]]))[0]
    normals = np.zeros_like(proj)
    ids = np.asarray(ids)
    for ei in range(4):
        idx = np.where(ids == ei)[0]
        for k, i in enumerate(idx):
            if k == 0:
                d = proj[idx[1]] - proj[idx[0]]
            elif k == len(idx) - 1:
                d = proj[idx[-1]] - proj[idx[-2]]
            else:
                d = proj[idx[k + 1]] - proj[idx[k - 1]]
            L = np.linalg.norm(d)
            if L < 1e-9:
                normals[i] = 0
                continue
            n = np.array([-d[1], d[0]]) / L
            if np.dot(n, proj[i] - cen) < 0:
                n = -n
            normals[i] = n
    return pts3, ids, proj, normals


def gradient_maps(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return blur, gx, gy, mag


def sample_signed(pose, K, gx, gy, mag, p_e, window):
    pts3, ids, proj, normals = edge_geometry(pose, K)
    h, w = mag.shape
    offs = np.arange(-window, window + 1e-9, 0.25)
    deltas = np.full(len(proj), np.nan)
    peaks = np.full(len(proj), np.nan)
    signs = np.full(len(proj), np.nan)
    valid = np.zeros(len(proj), bool)
    for i, (p, n) in enumerate(zip(proj, normals)):
        if p[0] < 0 or p[0] > w - 1 or p[1] < 0 or p[1] > h - 1:
            continue
        if np.linalg.norm(n) < 1e-9:
            continue
        pos = p[None, :] + offs[:, None] * n[None, :]
        gxs = bilinear(gx, pos[:, 0], pos[:, 1])
        gys = bilinear(gy, pos[:, 0], pos[:, 1])
        mm = bilinear(mag, pos[:, 0], pos[:, 1])
        signed = gxs * n[0] + gys * n[1]
        pe = p_e[int(ids[i])]
        score = pe * signed
        k = int(np.argmax(score))
        if k == 0 or k == len(offs) - 1:
            continue
        if signed[k] * pe <= 0:
            continue
        if mm[k] < 0.0:
            continue
        v0, v1, v2 = score[k - 1], score[k], score[k + 1]
        den = v0 - 2 * v1 + v2
        delta = offs[k]
        if abs(den) > 1e-12:
            delta += 0.5 * (v0 - v2) / den * 0.25
        if abs(delta) > window:
            continue
        deltas[i] = delta
        peaks[i] = mm[k]
        signs[i] = signed[k]
        valid[i] = True
    return {"pts3": pts3, "ids": ids, "proj": proj,
            "normals": normals, "deltas": deltas, "peaks": peaks,
            "signs": signs, "valid": valid}


def polarity_from_seed(gray, K, pose):
    blur, gx, gy, mag = gradient_maps(gray)
    tau = float(np.percentile(mag, 75))
    # initial pass: use |signed| maximum to get ridge signs
    pts3, ids, proj, normals = edge_geometry(pose, K)
    offs = np.arange(-6.0, 6.0 + 1e-9, 0.25)
    vals = {e: [] for e in range(4)}
    for i, (p, n) in enumerate(zip(proj, normals)):
        if p[0] < 0 or p[0] > mag.shape[1] - 1 or \
                p[1] < 0 or p[1] > mag.shape[0] - 1:
            continue
        pos = p[None, :] + offs[:, None] * n[None, :]
        gxs = bilinear(gx, pos[:, 0], pos[:, 1])
        gys = bilinear(gy, pos[:, 0], pos[:, 1])
        signed = gxs * n[0] + gys * n[1]
        k = int(np.argmax(np.abs(signed)))
        if 0 < k < len(offs) - 1:
            vals[int(ids[i])].append(float(signed[k]))
    p_e = []
    for e in range(4):
        a = np.asarray(vals[e])
        pos = int((a > 0).sum())
        neg = int((a < 0).sum())
        p_e.append(1 if pos >= neg else -1)
    return p_e, tau


def weighted_median(x, w):
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(x))
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def edge_stats(meas, tau):
    stats = {}
    for e in range(4):
        idx = np.where((meas["ids"] == e) & meas["valid"])[0]
        n = len(idx)
        if n == 0:
            stats[e] = {"n": 0, "delta": None, "sigma": None,
                        "valid_ratio": 0.0, "support": 0.0,
                        "downweighted": False}
            continue
        d = meas["deltas"][idx]
        med = float(np.median(d))
        mad = float(np.median(np.abs(d - med)))
        sig = 1.4826 * mad
        # Cauchy-weighted median for the edge offset
        if sig > 1e-6:
            w = 1.0 / (1.0 + ((d - med) / sig) ** 2)
            med = weighted_median(d, w)
            r = d - med
            mad = float(np.median(np.abs(r)))
            sig = 1.4826 * mad
        else:
            r = d - med
        support = float(np.mean((meas["peaks"][idx] > tau)
                                & (np.abs(r) <= 2.0)))
        stats[e] = {"n": int(n), "delta": float(med),
                    "sigma": float(sig), "valid_ratio": n / 40.0,
                    "support": support,
                    "downweighted": bool(sig > 1.5)}
    return stats


def numerical_jacobian(pose, K, pts3):
    rvec, tvec = pose
    eps = np.array([1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5])
    cols = []
    for k in range(6):
        pp = (rvec.copy(), tvec.copy())
        pm = (rvec.copy(), tvec.copy())
        if k < 3:
            pp[0][k] += eps[k]
            pm[0][k] -= eps[k]
        else:
            pp[1][k - 3] += eps[k]
            pm[1][k - 3] -= eps[k]
        cols.append((project(pp, K, pts3) - project(pm, K, pts3))
                    / (2 * eps[k]))
    return np.stack(cols, axis=2)


def edge_cost(stats):
    vals = [s["delta"] for s in stats.values() if s["delta"] is not None]
    if len(vals) != 4:
        return float("inf")
    return float(np.mean(np.asarray(vals) ** 2))


def cauchy_cost(residuals, ids, n_edges, c):
    """Per-edge-balanced Cauchy objective E = 1/4 sum_e mean_i rho(r_i)."""
    total = 0.0
    for e in range(4):
        ne = int(n_edges.get(e, 0))
        if ne <= 0:
            return float("inf")
        r = residuals[ids == e]
        if len(r) != ne:
            return float("inf")
        total += float(np.mean((c * c) * np.log1p((r / c) ** 2))) / 4.0
    return total


def cauchy_weights(residuals, ids, n_edges, c):
    ne = np.array([n_edges[int(e)] for e in ids], np.float64)
    return 1.0 / (ne * (1.0 + (residuals / c) ** 2))


def frozen_residuals(pose, K, pts3, p_obs, normals):
    """Re-project the frozen model points; residuals vs frozen observations."""
    proj = project(pose, K, pts3)
    return np.sum((p_obs - proj) * normals, axis=1), proj


def frozen_solve(pose, K, pts3, p_obs, normals, ids, n_edges, c, lam):
    r, proj = frozen_residuals(pose, K, pts3, p_obs, normals)
    w = cauchy_weights(r, ids, n_edges, c)
    dproj = numerical_jacobian(pose, K, pts3)
    J = normals[:, 0][:, None] * dproj[:, 0, :] + \
        normals[:, 1][:, None] * dproj[:, 1, :]
    Jw = J * np.sqrt(w)[:, None]
    bw = r * np.sqrt(w)
    H = Jw.T @ Jw
    g = Jw.T @ bw
    diag = np.diag(H).copy() + 1e-12
    A = H + lam * np.diag(diag)
    cond = float(np.linalg.cond(A))
    delta = np.linalg.solve(A, g)
    return delta, w, cond, r, proj


def weight_stats(w, ids):
    out = {}
    for e in range(4):
        we = w[ids == e]
        if len(we) == 0:
            out[e] = {"n": 0, "min": None, "median": None,
                      "mean": None, "max": None}
        else:
            out[e] = {"n": int(len(we)), "min": float(we.min()),
                      "median": float(np.median(we)),
                      "mean": float(we.mean()), "max": float(we.max())}
    return out


def track_once(gray, pose, K, p_e, window=6.0, max_iter=8,
               verbose=False, c=2.0):
    blur, gx, gy, mag = gradient_maps(gray)
    tau = float(np.percentile(mag, 75))
    lam = 1e-3
    accepted = 0
    it = 0
    last_stats = None
    cost_init = None
    cost_final = None
    exit_reason = "max_iter"
    last_N_e = None
    last_w = None
    last_ids = None
    last_cond = None
    for it in range(1, max_iter + 1):
        meas = sample_signed(pose, K, gx, gy, mag, p_e, window)
        stats = edge_stats(meas, tau)
        last_stats = stats
        if any(s["n"] < 5 for s in stats.values()):
            return {"ok": False, "reason": "edge has too few valid points",
                    "pose": pose, "support": 0.0, "iterations": it - 1,
                    "accepted": accepted, "cost_init": cost_init,
                    "cost_final": cost_final, "exit_reason": "few_valid",
                    "c": float(c), "cond": None, "edge_N_frozen": None,
                    "edge_N_rematch": None, "weights": None,
                    "cost_rematch": None, "rms_rematch": None,
                    "edges": stats, "tau": tau}
        idx = np.where(meas["valid"])[0]
        pts3 = meas["pts3"][idx]
        ids = meas["ids"][idx]
        normals = meas["normals"][idx]
        p_obs = meas["proj"][idx] + \
            meas["deltas"][idx][:, None] * normals
        N_e = {e: int(np.sum(ids == e)) for e in range(4)}
        r_old, _ = frozen_residuals(pose, K, pts3, p_obs, normals)
        old_cost = cauchy_cost(r_old, ids, N_e, c)
        if cost_init is None:
            cost_init = old_cost
        try:
            delta, w, cond, _, _ = frozen_solve(
                pose, K, pts3, p_obs, normals, ids, N_e, c, lam)
        except np.linalg.LinAlgError:
            exit_reason = "singular"
            cost_final = old_cost
            break
        last_N_e = N_e
        last_w = w
        last_ids = ids
        last_cond = cond
        new_pose = (pose[0] + delta[:3], pose[1] + delta[3:])
        r_new, proj_new = frozen_residuals(
            new_pose, K, pts3, p_obs, normals)
        R_new, _ = cv2.Rodrigues(np.asarray(new_pose[0]).reshape(3, 1))
        z_new = (pts3 @ R_new.T)[:, 2] + new_pose[1][2]
        oob = (np.any(proj_new[:, 0] < 0) or
               np.any(proj_new[:, 0] > mag.shape[1] - 1) or
               np.any(proj_new[:, 1] < 0) or
               np.any(proj_new[:, 1] > mag.shape[0] - 1) or
               np.any(z_new <= 0.1))
        if oob:
            lam *= 10.0
            exit_reason = "invalid_trial"
            cost_final = old_cost
            continue
        new_cost = cauchy_cost(r_new, ids, N_e, c)
        if new_cost < old_cost - 1e-7:
            pose = new_pose
            lam = max(1e-6, lam / 3.0)
            accepted += 1
            cost_final = new_cost
            if old_cost - new_cost < 1e-4:
                exit_reason = "converged"
                break
            exit_reason = "max_iter"
        else:
            lam *= 10.0
            exit_reason = "no_improvement"
            cost_final = old_cost
    # Re-sample at the accepted pose before exit (re-match after acceptance).
    meas = sample_signed(pose, K, gx, gy, mag, p_e, window)
    stats = edge_stats(meas, tau)
    valid = meas["valid"]
    nvalid = int(valid.sum())
    if nvalid > 0:
        ids_rem = meas["ids"][valid]
        N_rem = {e: int(np.sum(ids_rem == e)) for e in range(4)}
        cost_rematch = cauchy_cost(meas["deltas"][valid], ids_rem,
                                   N_rem, c) if all(
            N_rem[e] > 0 for e in range(4)) else None
    else:
        N_rem = {e: 0 for e in range(4)}
        cost_rematch = None
    wstats = weight_stats(last_w, last_ids) if last_w is not None else None
    diag = {"c": float(c), "cond": last_cond,
            "edge_N_frozen": last_N_e, "edge_N_rematch": N_rem,
            "weights": wstats, "cost_rematch": cost_rematch,
            "rms_rematch": None}
    if nvalid == 0:
        return {"ok": False, "reason": "no valid samples after tracking",
                "pose": pose, "support": 0.0, "iterations": it,
                "accepted": accepted, "cost_init": cost_init,
                "cost_final": cost_final, "exit_reason": exit_reason,
                **diag, "edges": stats, "tau": tau}
    ok = (meas["peaks"][valid] > tau) & \
         (np.abs(meas["deltas"][valid]) <= 2.0)
    support = float(ok.mean())
    rms = float(np.sqrt(np.mean(meas["deltas"][valid] ** 2)))
    diag["rms_rematch"] = rms
    good = all(s["delta"] is not None and abs(s["delta"]) <= 2.0
               for s in stats.values())
    if not good:
        return {"ok": False, "reason": "edge |delta_e| > 2 px",
                "pose": pose, "support": support, "rms": rms,
                "n_valid": nvalid, "iterations": it,
                "accepted": accepted, "cost_init": cost_init,
                "cost_final": cost_final, "exit_reason": exit_reason,
                **diag, "edges": stats, "tau": tau}
    return {"ok": True, "pose": pose, "support": support, "rms": rms,
            "n_valid": nvalid, "iterations": it, "accepted": accepted,
            "cost_init": cost_init, "cost_final": cost_final,
            "exit_reason": exit_reason, **diag, "edges": stats, "tau": tau}


def pose_to_corners(pose, K):
    obj = np.array([[0, H, 0], [W, H, 0], [W, 0, 0], [0, 0, 0]],
                   np.float64)
    return project(pose, K, obj)


def perturb(pose, dt=np.zeros(3), yaw_deg=0.0):
    rvec, tvec = pose
    if yaw_deg:
        R, _ = cv2.Rodrigues(rvec)
        Rp, _ = cv2.Rodrigues(
            np.array([0.0, math.radians(yaw_deg), 0.0]))
        rvec, _ = cv2.Rodrigues(R @ Rp)
        rvec = rvec.reshape(3)
    return (rvec.copy(), tvec + np.asarray(dt, np.float64))


def case_record(name, result, seed_pose, K):
    if not result.get("ok"):
        return {"case": name, "ok": False, "reason": result.get("reason"),
                "support": result.get("support", 0.0),
                "iterations": result.get("iterations", 0),
                "edges": result.get("edges")}
    c = pose_to_corners(result["pose"], K)
    cs = pose_to_corners(seed_pose, K)
    e = np.linalg.norm(c - cs, axis=1)
    return {
        "case": name, "ok": True, "errors_px": e.tolist(),
        "mean_px": float(np.mean(e)), "max_px": float(np.max(e)),
        "support": result["support"], "rms": result["rms"],
        "n_valid": result["n_valid"], "iterations": result["iterations"],
        "edges": {EDGE_NAMES[k]: {
            "delta": v["delta"], "sigma": v["sigma"],
            "valid_ratio": v["valid_ratio"], "support": v["support"],
            "n": v["n"], "downweighted": v["downweighted"]}
            for k, v in result["edges"].items()},
        "corners": c.tolist(),
    }


def read_frames(bag):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    frames = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic != IMG_TOPIC:
            continue
        msg = deserialize_message(data, CompressedImage)
        arr = np.frombuffer(bytes(msg.data), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        stamp = f"{int(msg.header.stamp.sec)}." \
                f"{int(msg.header.stamp.nanosec):09d}"
        frames.append({"index": len(frames), "stamp": stamp,
                       "gray": gray})
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="/mnt/c/Users/admin/Downloads/"
                    "Stream_20261204_234019_315/"
                    "Stream_20261204_234019_315/recording.mcap")
    ap.add_argument("--baginfo", default="/mnt/f/bigtask/data/baginfo/"
                    "Stream_20261204_234019_315.json")
    ap.add_argument("--clicks", default="/mnt/f/bigtask/data/frames/"
                    "234019_315/clicks_A.json")
    ap.add_argument("--seed-index", type=int, default=96)
    ap.add_argument("--mode", choices=["selftest", "track", "both"],
                    default="both")
    ap.add_argument("--outdir", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    bi = json.load(open(args.baginfo))
    K = K_from(bi)
    seed_img = cv2.imread(BASE + "/data/frames/234019_315/f0096.png",
                          cv2.IMREAD_GRAYSCALE)
    hc = human_corners(args.clicks)
    rms0, rvec0, tvec0 = pnp(hc, K)
    seed_pose = (rvec0, tvec0)
    p_e, tau = polarity_from_seed(seed_img, K, seed_pose)
    print(f"seed PnP rms={rms0:.4f}px p_e={p_e} tau={tau:.2f}")

    # seed edge table
    blur, gx, gy, mag = gradient_maps(seed_img)
    m0 = sample_signed(seed_pose, K, gx, gy, mag, p_e, 6.0)
    st0 = edge_stats(m0, tau)
    seed_edges = {}
    for e in range(4):
        idx = np.where((m0["ids"] == e) & m0["valid"])[0]
        d = m0["deltas"][idx]
        s = m0["signs"][idx]
        seed_edges[EDGE_NAMES[e]] = {
            "mean_px": float(np.mean(d)) if len(d) else None,
            "median_px": float(np.median(d)) if len(d) else None,
            "std_px": float(np.std(d)) if len(d) else None,
            "polarity_mean": float(np.mean(np.sign(s))) if len(s) else None,
            "peak_mean": float(np.mean(m0["peaks"][idx])) if len(idx) else None,
            "delta_e": st0[e]["delta"], "sigma_e": st0[e]["sigma"],
            "n": st0[e]["n"], "support": st0[e]["support"],
        }
        print(f"seed {EDGE_NAMES[e]} mean={seed_edges[EDGE_NAMES[e]]['mean_px']} "
              f"std={seed_edges[EDGE_NAMES[e]]['std_px']} "
              f"pol={seed_edges[EDGE_NAMES[e]]['polarity_mean']} "
              f"peak={seed_edges[EDGE_NAMES[e]]['peak_mean']} "
              f"delta={st0[e]['delta']} sigma={st0[e]['sigma']}")

    if args.mode in ("selftest", "both"):
        gate = [("tx+5", dict(dt=[0.005, 0, 0]), 6.0),
                ("tx-5", dict(dt=[-0.005, 0, 0]), 6.0),
                ("yaw+0.5", dict(yaw_deg=0.5), 6.0),
                ("yaw-0.5", dict(yaw_deg=-0.5), 6.0)]
        gate_rows = []
        gate_pass = True
        for name, kw, win in gate:
            p0 = perturb(seed_pose, **kw)
            r = track_once(seed_img, p0, K, p_e, win)
            row = case_record(name, r, seed_pose, K)
            row["window"] = win
            gate_rows.append(row)
            gate_pass = gate_pass and row.get("ok", False) and \
                row.get("max_px", 1e9) <= 1.0
            print("GATE", name, row.get("mean_px"), row.get("max_px"),
                  row.get("support"), row.get("iterations"), row.get("ok"))
        stress = [("tx+20", dict(dt=[0.020, 0, 0]), 10.0),
                  ("tx-20", dict(dt=[-0.020, 0, 0]), 10.0),
                  ("yaw+2", dict(yaw_deg=2.0), 10.0),
                  ("yaw-2", dict(yaw_deg=-2.0), 10.0)]
        stress_rows = []
        for name, kw, win in stress:
            p0 = perturb(seed_pose, **kw)
            r = track_once(seed_img, p0, K, p_e, win)
            row = case_record(name, r, seed_pose, K)
            row["window"] = win
            stress_rows.append(row)
            print("STRESS", name, row.get("mean_px"), row.get("max_px"),
                  row.get("support"), row.get("iterations"), row.get("ok"))
        # pairwise final corner differences among stress successes
        ok_rows = [r for r in stress_rows if r.get("ok") and
                   r.get("corners") is not None]
        pair = []
        for i in range(len(ok_rows)):
            for j in range(i + 1, len(ok_rows)):
                a = np.asarray(ok_rows[i]["corners"])
                b = np.asarray(ok_rows[j]["corners"])
                e = np.linalg.norm(a - b, axis=1)
                pair.append({"a": ok_rows[i]["case"],
                             "b": ok_rows[j]["case"],
                             "mean_px": float(np.mean(e)),
                             "max_px": float(np.max(e))})
        stress_same = bool(len(pair) == 6 and
                            all(p["max_px"] <= 0.5 for p in pair))
        doc = {
            "seed_rms": rms0, "p_e": p_e, "tau": tau,
            "seed_edges": seed_edges,
            "gate": {"passed": gate_pass, "cases": gate_rows},
            "stress": {"same_pose": stress_same, "cases": stress_rows,
                       "pairwise": pair},
            "search_windows": {"gate": 6.0, "stress": 10.0},
        }
        with open(args.outdir + "/selftest.json", "w") as f:
            json.dump(doc, f, indent=2)
        print("GATE_PASS", gate_pass, "STRESS_SAME", stress_same)
        if not gate_pass:
            print("STOP: gate failed; not tracking")
            return 1

    if args.mode in ("track", "both"):
        frames = read_frames(args.bag)
        print("frames", len(frames))

        def run_sequence(indices):
            rows = []
            pose = seed_pose
            low_run = 0
            for idx in indices:
                fr = frames[idx]
                r = track_once(fr["gray"], pose, K, p_e, 6.0)
                row = {"index": idx, "stamp": fr["stamp"],
                       "ok": bool(r.get("ok")),
                       "reason": r.get("reason", ""),
                       "support": r.get("support", 0.0),
                       "rms": r.get("rms"),
                       "n_valid": r.get("n_valid", 0),
                       "iterations": r.get("iterations", 0)}
                if r.get("ok"):
                    pose = r["pose"]
                    c = pose_to_corners(pose, K)
                    row["corners"] = c.tolist()
                    row["edges"] = {
                        EDGE_NAMES[k]: {
                            "delta": v["delta"], "sigma": v["sigma"],
                            "valid_ratio": v["valid_ratio"],
                            "support": v["support"],
                            "downweighted": v["downweighted"]}
                        for k, v in r["edges"].items()}
                    row["pose"] = [np.asarray(pose[0]).reshape(3).tolist(),
                                   np.asarray(pose[1]).reshape(3).tolist()]
                rows.append(row)
                if not r.get("ok") or r.get("support", 0.0) < 0.40:
                    low_run += 1
                else:
                    low_run = 0
                if low_run >= 3:
                    return rows, idx
            return rows, None

        fwd_rows, fwd_loss = run_sequence(range(args.seed_index + 1,
                                                 len(frames)))
        bwd_rows, bwd_loss = run_sequence(range(args.seed_index - 1, -1, -1))
        doc = {
            "seed_index": args.seed_index, "seed_rms": rms0,
            "p_e": p_e, "frames_total": len(frames),
            "forward": {"rows": fwd_rows, "loss_frame": fwd_loss,
                        "n_tracked": sum(1 for r in fwd_rows if r["ok"])},
            "backward": {"rows": bwd_rows, "loss_frame": bwd_loss,
                         "n_tracked": sum(1 for r in bwd_rows if r["ok"])},
        }
        with open(args.outdir + "/track.json", "w") as f:
            json.dump(doc, f, indent=2)
        print("forward", len(fwd_rows), "loss", fwd_loss,
              "tracked", doc["forward"]["n_tracked"])
        print("backward", len(bwd_rows), "loss", bwd_loss,
              "tracked", doc["backward"]["n_tracked"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
