#!/usr/bin/env python3
"""T11 absolute-scale square-difference check + LiDAR cross-check."""
import json
import math
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T11"
BAGINFO = BASE + "/data/baginfo/20261213_134311_073.json"
CLICKS = {"e1": BASE + "/data/frames/20261213_134311/clicks_e1.json",
          "e2": BASE + "/data/frames/20261213_134311/clicks_e2.json"}
DEPTH = {"e1": OUT + "/depth_e1.npy", "e2": OUT + "/depth_e2.npy"}
DEPTH_META = {"e1": OUT + "/depth_e1.json",
              "e2": OUT + "/depth_e2.json"}
W = 1.050
H = 0.750
D = np.array([0.525, 0.150, 0.3505])
PRED = 48070.0  # cm^2, given in the task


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


def corners_from_clicks(path):
    p = np.asarray(json.load(open(path))["points"], np.float64)
    lines = [line_through(p[0], p[1]), line_through(p[2], p[3]),
             line_through(p[4], p[5]), line_through(p[6], p[7])]
    return np.array([
        intersect(lines[0], lines[3]),
        intersect(lines[0], lines[1]),
        intersect(lines[2], lines[1]),
        intersect(lines[2], lines[3]),
    ], np.float64)


def pnp(corners, K, Wm=W, Hm=H):
    obj = np.array([[0, Hm, 0], [Wm, Hm, 0],
                    [Wm, 0, 0], [0, 0, 0]], np.float32)
    ret, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj, corners.astype(np.float64), K, np.zeros((5, 1)),
        flags=cv2.SOLVEPNP_IPPE)
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec).reshape(3)
        if tvec[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K,
                                    np.zeros((5, 1)))
        rms = float(np.sqrt(np.mean(np.sum(
            (proj.reshape(-1, 2) - corners) ** 2, axis=1))))
        R, _ = cv2.Rodrigues(rvec)
        n = R[:, 2]
        plane_dist = abs(float(np.dot(n, tvec)))
        if best is None or rms < best["rms"]:
            best = {"rms": rms, "rvec": np.asarray(rvec).reshape(3),
                    "tvec": tvec, "R": R, "normal": n,
                    "plane_distance": plane_dist}
    return best


def rim_distance(res):
    p = res["R"] @ D + res["tvec"]
    return float(np.linalg.norm(p)), p


def tls_plane(P):
    c = P.mean(axis=0)
    q = P - c
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    n = vt[-1]
    n = n / np.linalg.norm(n)
    d = -float(np.dot(n, c))
    return n, d


def lidar_plane(tag, corners, pnp_res):
    depth = np.load(DEPTH[tag])
    meta = json.load(open(DEPTH_META[tag]))
    Kd = np.array(meta["depth_K"], np.float64).reshape(3, 3)
    x0 = int(math.ceil(corners[:, 0].min() / 3.0)) + 24
    x1 = int(math.floor(corners[:, 0].max() / 3.0)) - 24
    y0 = int(math.ceil(corners[:, 1].min() / 3.0)) + 24
    y1 = int(math.floor(corners[:, 1].max() / 3.0)) - 24
    x0, x1 = max(0, x0), min(depth.shape[1] - 1, x1)
    y0, y1 = max(0, y0), min(depth.shape[0] - 1, y1)
    if x1 <= x0 or y1 <= y0:
        return {"ok": False, "reason": "empty ROI", "roi": [x0, y0, x1, y1]}
    roi = depth[y0:y1 + 1, x0:x1 + 1]
    vv, uu = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    Z = roi.reshape(-1)
    u = uu.reshape(-1).astype(np.float64)
    v = vv.reshape(-1).astype(np.float64)
    m = np.isfinite(Z) & (Z > 0.8) & (Z < 4.5)
    if m.sum() < 20:
        return {"ok": False, "reason": "too few depth points",
                "roi": [x0, y0, x1, y1], "n": int(m.sum())}
    Z = Z[m].astype(np.float64)
    u, v = u[m], v[m]
    P = np.column_stack([(u - Kd[0, 2]) / Kd[0, 0] * Z,
                         (v - Kd[1, 2]) / Kd[1, 1] * Z, Z])
    for _ in range(3):
        n, dd = tls_plane(P)
        r = P @ n + dd
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        keep = np.abs(r) <= max(0.02, 3.0 * sig)
        if keep.sum() < 20:
            break
        P = P[keep]
    n, dd = tls_plane(P)
    r = P @ n + dd
    dist = abs(float(dd))
    cosang = abs(float(np.clip(np.dot(n, pnp_res["normal"]), -1, 1)))
    ang = math.degrees(math.acos(cosang))
    return {"ok": True, "roi": [x0, y0, x1, y1],
            "n_points": int(len(P)), "distance_m": dist,
            "residual_cm": float(np.sqrt(np.mean(r * r)) * 100),
            "normal": n.tolist(), "normal_angle_deg": ang,
            "pnp_plane_distance": pnp_res["plane_distance"],
            "distance_ratio": dist / pnp_res["plane_distance"]}


def measure_square_diff(K, c1, c2, Wm=W, Hm=H, dz=D[2]):
    r1 = pnp(c1, K, Wm, Hm)
    r2 = pnp(c2, K, Wm, Hm)
    if r1 is None or r2 is None:
        return None
    dloc = D.copy()
    dloc[2] = dz
    p1 = r1["R"] @ dloc + r1["tvec"]
    p2 = r2["R"] @ dloc + r2["tvec"]
    d1 = float(np.linalg.norm(p1))
    d2 = float(np.linalg.norm(p2))
    return {"D_cm2": (d2 ** 2 - d1 ** 2) * 10000.0,
            "d1": d1, "d2": d2}


def main():
    bi = json.load(open(BAGINFO))
    K = np.array(bi["color"]["K"], np.float64).reshape(3, 3)
    print(f"K from {BAGINFO}: fx={K[0,0]:.6f} cx={K[0,2]:.6f} "
          f"cy={K[1,2]:.6f}")

    c1 = corners_from_clicks(CLICKS["e1"])
    c2 = corners_from_clicks(CLICKS["e2"])
    r1 = pnp(c1, K)
    r2 = pnp(c2, K)
    d1, p1 = rim_distance(r1)
    d2, p2 = rim_distance(r2)
    D_meas = (d2 ** 2 - d1 ** 2) * 10000.0
    dev = (D_meas - PRED) / PRED * 100.0
    k_linear = (math.sqrt(D_meas / PRED) - 1.0) * 100.0
    print(f"e1 corners={c1.tolist()} rms={r1['rms']:.4f} "
          f"t={r1['tvec'].tolist()} plane={r1['plane_distance']:.4f}")
    print(f"e2 corners={c2.tolist()} rms={r2['rms']:.4f} "
          f"t={r2['tvec'].tolist()} plane={r2['plane_distance']:.4f}")
    print(f"p_rim1={p1.tolist()} d1={d1:.6f}m ({d1*100:.3f}cm)")
    print(f"p_rim2={p2.tolist()} d2={d2:.6f}m ({d2*100:.3f}cm)")
    print(f"D_meas={D_meas:.3f}cm2 predicted={PRED:.3f} "
          f"dev={dev:.3f}% k_linear={k_linear:.3f}%")

    # error budget: one-at-a-time perturbations of the measured D
    base = measure_square_diff(K, c1, c2)
    baseD = base["D_cm2"]
    contrib = {}
    # tape +/-0.7 cm on W and H (same sign; worst)
    vals = []
    for sgn in (-1, 1):
        r = measure_square_diff(K, c1, c2,
                                W + sgn * 0.007, H + sgn * 0.007)
        vals.append(abs(r["D_cm2"] - baseD))
    contrib["tape_W_H_0.7cm"] = max(vals)
    # X (d_z 0.3505) +/-0.5%
    vals = []
    for sgn in (-1, 1):
        r = measure_square_diff(K, c1, c2,
                                dz=D[2] * (1 + sgn * 0.005))
        vals.append(abs(r["D_cm2"] - baseD))
    contrib["X_0.5pct"] = max(vals)
    # d_z +/-1 cm
    vals = []
    for sgn in (-1, 1):
        r = measure_square_diff(K, c1, c2, dz=D[2] + sgn * 0.01)
        vals.append(abs(r["D_cm2"] - baseD))
    contrib["d_z_1cm"] = max(vals)
    # PnP 0.42 px: approximate distance error d*0.42/fx
    pnp_terms = []
    for rr, dd in ((r1, d1), (r2, d2)):
        ddelta = dd * 0.42 / K[0, 0]
        pnp_terms.append(2 * dd * ddelta * 10000.0)
    contrib["PnP_0.42px"] = sum(pnp_terms)
    total = sum(contrib.values())
    total_pct = total / abs(baseD) * 100.0

    lidar = {"e1": lidar_plane("e1", c1, r1),
             "e2": lidar_plane("e2", c2, r2)}
    for tag, lp in lidar.items():
        print(tag, "lidar", lp)

    # figure
    fig, ax = plt.subplots(figsize=(9, 5))
    k = np.linspace(-0.08, 0.05, 400)
    pred = PRED * (1 + k) ** 2
    ax.plot(k * 100, pred, "-", lw=2, color="tab:blue",
            label="predicted D(k) = 48070*(1+k)^2")
    ax.axhline(D_meas, color="tab:red", lw=2,
               label=f"measured {D_meas:.0f} cm²")
    band = 0.015 * D_meas
    ax.axhspan(D_meas - band, D_meas + band, color="tab:red", alpha=0.15,
               label="measured ±1.5%")
    ax.axvline(0, color="0.4", ls="--", lw=1)
    ax.axvline(k_linear, color="tab:red", ls=":", lw=1,
               label=f"implied k={k_linear:.2f}%")
    ax.plot([0], [PRED], "o", color="tab:blue", ms=6)
    ax.plot([k_linear], [D_meas], "o", color="tab:red", ms=6)
    ax.annotate(f"k=0: {PRED:.0f}\nmeasured: {D_meas:.0f}\n"
                f"dev {dev:+.2f}%",
                xy=(0, PRED), xytext=(0.01, PRED - 2500),
                fontsize=8, color="0.2")
    ax.set_xlabel("assumed scale error k (%)")
    ax.set_ylabel("square difference d2² - d1² (cm²)")
    ax.set_xlim(-8, 5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + "/t11_scale.png", dpi=150)
    plt.close(fig)

    doc = {
        "baginfo": BAGINFO, "K": K.tolist(), "W_m": W, "H_m": H,
        "d_m": D.tolist(),
        "clicks_e1": json.load(open(CLICKS["e1"]))["points"],
        "clicks_e2": json.load(open(CLICKS["e2"]))["points"],
        "e1": {"corners": c1.tolist(), "rms": r1["rms"],
               "rvec": r1["rvec"].tolist(), "tvec": r1["tvec"].tolist(),
               "normal": r1["normal"].tolist(),
               "plane_distance": r1["plane_distance"]},
        "e2": {"corners": c2.tolist(), "rms": r2["rms"],
               "rvec": r2["rvec"].tolist(), "tvec": r2["tvec"].tolist(),
               "normal": r2["normal"].tolist(),
               "plane_distance": r2["plane_distance"]},
        "p_rim1": p1.tolist(), "p_rim2": p2.tolist(),
        "d1_m": d1, "d2_m": d2, "d1_cm": d1 * 100, "d2_cm": d2 * 100,
        "D_meas_cm2": D_meas, "D_pred_cm2": PRED,
        "deviation_pct": dev, "implied_linear_scale_pct": k_linear,
        "verdict": ("PASS" if abs(dev) <= 1.5 else
                    "EDGE" if abs(dev) <= 3.0 else "FAIL"),
        "error_budget": {"components_cm2": contrib,
                         "total_cm2": total, "total_pct": total_pct},
        "lidar": lidar,
    }
    with open(OUT + "/t11_metrics.json", "w") as f:
        json.dump(doc, f, indent=2)
    print(json.dumps({"deviation_pct": dev, "verdict": doc["verdict"],
                      "error_budget_pct": total_pct,
                      "lidar": lidar}, indent=2))


if __name__ == "__main__":
    main()
