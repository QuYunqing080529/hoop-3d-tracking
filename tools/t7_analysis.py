#!/usr/bin/env python3
"""T7: cross-frame shared-aspect PnP + per-frame depth-plane comparison."""
import json
import math
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T7"
os.makedirs(OUT, exist_ok=True)

FRAMES = {
    "A": {
        "name": "f0096",
        "image": BASE + "/data/frames/234019_315/f0096.png",
        "meta": BASE + "/data/frames/234019_315/f0096.json",
        "clicks": BASE + "/data/frames/234019_315/clicks_A.json",
        "depth": OUT + "/depth_A.npy",
        "depth_meta": OUT + "/depth_A.json",
    },
    "B": {
        "name": "f0294",
        "image": BASE + "/data/frames/233735_531/f0294.png",
        "meta": BASE + "/data/frames/233735_531/f0294.json",
        "clicks": BASE + "/data/frames/233735_531/clicks_B.json",
        "depth": OUT + "/depth_B.npy",
        "depth_meta": OUT + "/depth_B.json",
    },
    "C": {
        "name": "f0140",
        "image": BASE + "/data/frames/233804_453/f0140.png",
        "meta": BASE + "/data/frames/233804_453/f0140.json",
        "clicks": BASE + "/data/frames/233804_453/clicks_C.json",
        "depth": OUT + "/depth_C.npy",
        "depth_meta": OUT + "/depth_C.json",
    },
}
W = 1.100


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


def frame_corners(clicks):
    p = np.asarray(clicks["points"], np.float64)
    lines = {
        "top": line_through(p[0], p[1]),
        "right": line_through(p[2], p[3]),
        "bottom": line_through(p[4], p[5]),
        "left": line_through(p[6], p[7]),
    }
    return {
        "TL": intersect(lines["top"], lines["left"]),
        "TR": intersect(lines["top"], lines["right"]),
        "BR": intersect(lines["bottom"], lines["right"]),
        "BL": intersect(lines["bottom"], lines["left"]),
    }


def pnp_for_aspect(corners, K, aspect, dist=None):
    Wm = W
    Hm = W * aspect
    obj = np.array([
        [0.0, Hm, 0.0],   # TL
        [Wm, Hm, 0.0],    # TR
        [Wm, 0.0, 0.0],   # BR
        [0.0, 0.0, 0.0],  # BL
    ], np.float32)
    img = np.array([corners["TL"], corners["TR"],
                    corners["BR"], corners["BL"]], np.float64)
    if dist is None:
        dist = np.zeros((5, 1), np.float64)
    try:
        ret, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not ret:
        return None
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec).reshape(3)
        if tvec[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        proj = proj.reshape(-1, 2)
        err = proj - img
        rms = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
        if best is None or rms < best["rms"]:
            R, _ = cv2.Rodrigues(rvec)
            n = R[:, 2]
            d = math.copysign(1.0, float(np.dot(n, tvec))) if np.dot(n, tvec) != 0 else 1.0
            n = n * d
            plane_dist = abs(float(np.dot(n, tvec)))
            best = {
                "rvec": np.asarray(rvec).reshape(3),
                "tvec": tvec,
                "R": R,
                "rms": rms,
                "sumsq": rms * rms * 4.0,
                "proj": proj,
                "plane_normal": n,
                "plane_distance": plane_dist,
                "solutions": int(ret),
            }
    return best


def scan_frame(corners, K, lo=0.60, hi=0.95, step=0.005):
    vals = np.arange(lo, hi + 1e-9, step)
    res = []
    for a in vals:
        p = pnp_for_aspect(corners, K, float(a))
        res.append(np.nan if p is None else p["rms"])
    res = np.array(res, np.float64)
    if not np.isfinite(res).any():
        return None
    i = int(np.nanargmin(res))
    a0 = float(vals[i])
    fvals = np.arange(max(lo, a0 - step), min(hi, a0 + step) + 1e-9, 0.001)
    fres = []
    for a in fvals:
        p = pnp_for_aspect(corners, K, float(a))
        fres.append(np.nan if p is None else p["rms"])
    fres = np.array(fres, np.float64)
    j = int(np.nanargmin(fres))
    return {"a": float(fvals[j]), "rms": float(fres[j]),
            "scan_a": vals, "scan_rms": res}


def tls_plane(P):
    c = P.mean(axis=0)
    q = P - c
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    n = vt[-1]
    n = n / np.linalg.norm(n)
    d = -float(np.dot(n, c))
    return n, d


def lidar_plane(frame):
    depth = np.load(frame["depth"])
    dm = json.load(open(frame["depth_meta"]))
    Kd = np.array(dm["depth_K"], np.float64).reshape(3, 3)
    corners = frame["corners"]
    xs = np.array([corners[k][0] for k in ["TL", "TR", "BR", "BL"]])
    ys = np.array([corners[k][1] for k in ["TL", "TR", "BR", "BL"]])
    x0 = int(math.ceil(xs.min() / 3.0)) + 6
    x1 = int(math.floor(xs.max() / 3.0)) - 6
    y0 = int(math.ceil(ys.min() / 3.0)) + 6
    y1 = int(math.floor(ys.max() / 3.0)) - 6
    x0, x1 = max(0, x0), min(depth.shape[1] - 1, x1)
    y0, y1 = max(0, y0), min(depth.shape[0] - 1, y1)
    roi = depth[y0:y1 + 1, x0:x1 + 1]
    vv, uu = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    Z = roi.reshape(-1)
    u = uu.reshape(-1).astype(np.float64)
    v = vv.reshape(-1).astype(np.float64)
    m = np.isfinite(Z) & (Z > 1.0) & (Z < 2.5)
    if m.sum() < 100:
        return {"ok": False, "reason": "too few depth points",
                "roi": [x0, y0, x1, y1], "n_raw": int(m.sum())}
    Z = Z[m].astype(np.float64)
    u, v = u[m], v[m]
    P = np.column_stack([
        (u - Kd[0, 2]) / Kd[0, 0] * Z,
        (v - Kd[1, 2]) / Kd[1, 1] * Z,
        Z,
    ])
    for rnd in range(3):
        n, d = tls_plane(P)
        r = P @ n + d
        sigma = 1.4826 * np.median(np.abs(r - np.median(r)))
        thr = max(0.02, 3.0 * sigma)
        keep = np.abs(r) <= thr
        if keep.sum() < 100:
            break
        P = P[keep]
    n, d = tls_plane(P)
    r = P @ n + d
    dist = abs(float(d))
    return {
        "ok": True,
        "roi": [x0, y0, x1, y1],
        "n_points": int(len(P)),
        "normal": n.tolist(),
        "distance_m": dist,
        "residual_cm": float(np.sqrt(np.mean(r * r)) * 100.0),
        "rms_m": float(np.sqrt(np.mean(r * r))),
        "depth_shape": list(depth.shape),
    }


def main():
    Ks = {}
    data = {}
    for tag, f in FRAMES.items():
        meta = json.load(open(f["meta"]))
        clicks = json.load(open(f["clicks"]))
        K = np.array(meta["K"], np.float64).reshape(3, 3)
        Ks[tag] = K
        corners = frame_corners(clicks)
        data[tag] = {"meta": meta, "clicks": clicks, "K": K,
                     "corners": corners}

    # Per-frame aspect scans
    per = {}
    for tag in ["A", "B", "C"]:
        s = scan_frame(data[tag]["corners"], data[tag]["K"])
        per[tag] = s
        if s is not None:
            p = pnp_for_aspect(data[tag]["corners"], data[tag]["K"], s["a"])
            s["pnp"] = {k: v for k, v in p.items()
                        if k not in ("proj", "R", "rvec", "tvec",
                                     "plane_normal")}
            s["pnp"]["plane_distance"] = p["plane_distance"]
            s["pnp"]["plane_normal"] = p["plane_normal"].tolist()
            # store for later use
            s["_pnp_full"] = p

    # Joint total residual scan
    grid = np.arange(0.60, 0.9501, 0.005)
    total = []
    frame_curves = {t: [] for t in ["A", "B", "C"]}
    for a in grid:
        tot = 0.0
        ok = True
        for tag in ["A", "B", "C"]:
            p = pnp_for_aspect(data[tag]["corners"], data[tag]["K"],
                               float(a))
            if p is None:
                ok = False
                break
            frame_curves[tag].append(p["rms"])
            tot += p["sumsq"]
        total.append(tot if ok else np.nan)
    total = np.array(total, np.float64)
    i = int(np.nanargmin(total))
    a0 = float(grid[i])
    fgrid = np.arange(max(0.60, a0 - 0.005),
                      min(0.95, a0 + 0.005) + 1e-9, 0.001)
    ftot = []
    for a in fgrid:
        tot = 0.0
        ok = True
        for tag in ["A", "B", "C"]:
            p = pnp_for_aspect(data[tag]["corners"], data[tag]["K"],
                               float(a))
            if p is None:
                ok = False
                break
            tot += p["sumsq"]
        ftot.append(tot if ok else np.nan)
    ftot = np.array(ftot, np.float64)
    j = int(np.nanargmin(ftot))
    a_star = float(fgrid[j])

    # PnP at a*
    at_star = {}
    for tag in ["A", "B", "C"]:
        p = pnp_for_aspect(data[tag]["corners"], data[tag]["K"], a_star)
        at_star[tag] = p

    # LiDAR planes
    lidar = {}
    for tag in ["A", "B", "C"]:
        FRAMES[tag]["corners"] = data[tag]["corners"]
        lp = lidar_plane(FRAMES[tag])
        p = at_star[tag]
        if lp.get("ok") and p is not None:
            nl = np.array(lp["normal"])
            npn = p["plane_normal"]
            cosang = abs(float(np.clip(np.dot(nl, npn), -1.0, 1.0)))
            lp["normal_angle_deg"] = math.degrees(math.acos(cosang))
            lp["pnp_plane_distance"] = p["plane_distance"]
            lp["distance_ratio"] = lp["distance_m"] / p["plane_distance"]
        lidar[tag] = lp

    # Figures
    COL = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(grid, total, "-", lw=2, color="tab:blue",
                 label="joint sum of squared residuals")
    axes[0].axvline(a_star, color="tab:red", ls="--",
                    label=f"a*={a_star:.3f}")
    for tag, s in per.items():
        if s is not None:
            axes[0].axvline(s["a"], color=COL[tag], ls=":",
                            alpha=0.8, label=f"a_{tag}={s['a']:.3f}")
    axes[0].set_ylabel("sum squared residual (px²)")
    axes[0].set_title("Joint aspect scan")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    for tag in ["A", "B", "C"]:
        s = per[tag]
        if s is None:
            continue
        axes[1].plot(s["scan_a"], s["scan_rms"], "-", lw=1.5,
                     label=f"{tag} ({FRAMES[tag]['name']})")
        axes[1].plot(s["a"], s["rms"], "o", color=COL[tag], ms=6)
        axes[1].axvline(s["a"], color=COL[tag], ls=":", alpha=0.5)
    axes[1].axvline(a_star, color="tab:red", ls="--")
    axes[1].set_xlabel("shared aspect a = H/W")
    axes[1].set_ylabel("per-frame RMS (px)")
    axes[1].set_title("Each frame's own minimum")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + "/t7_aspect_scan.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, tag in zip(axes, ["A", "B", "C"]):
        img = cv2.imread(FRAMES[tag]["image"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        c = data[tag]["corners"]
        order = ["TL", "TR", "BR", "BL", "TL"]
        xs = [c[k][0] for k in order]
        ys = [c[k][1] for k in order]
        ax.plot(xs, ys, "-", color="orange", lw=1.5)
        for k in ["TL", "TR", "BR", "BL"]:
            ax.plot(c[k][0], c[k][1], "o", color="orange", ms=5)
        p = at_star[tag]
        if p is not None:
            q = p["proj"]
            q = np.vstack([q, q[0]])
            ax.plot(q[:, 0], q[:, 1], "-", color="cyan", lw=2)
            ax.plot(q[:-1, 0], q[:-1, 1], "o", mfc="none",
                    mec="white", ms=6)
            ax.set_title(f"{tag} {FRAMES[tag]['name']}  a*={a_star:.3f}  "
                         f"RMS={p['rms']:.2f}px")
        ax.set_xlim(0, img.shape[1])
        ax.set_ylim(img.shape[0], 0)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT + "/t7_frames.png", dpi=150)
    plt.close(fig)

    # Metrics JSON
    out = {
        "a_star": a_star,
        "a_star_total": float(np.nanmin(ftot)),
        "per_frame": {},
        "lidar": lidar,
        "frames": {},
        "grid": grid.tolist(),
        "total": total.tolist(),
        "scan_grid_fine": fgrid.tolist(),
        "scan_total_fine": ftot.tolist(),
    }
    for tag in ["A", "B", "C"]:
        s = per[tag]
        out["per_frame"][tag] = {
            "a": s["a"] if s else None,
            "rms": s["rms"] if s else None,
            "delta_to_star": abs(s["a"] - a_star) if s else None,
            "at_star_rms": at_star[tag]["rms"] if at_star[tag] else None,
            "at_star_plane_distance": (at_star[tag]["plane_distance"]
                                       if at_star[tag] else None),
            "corners": {k: [float(v[0]), float(v[1])]
                        for k, v in data[tag]["corners"].items()},
        }
        out["frames"][tag] = {
            "name": FRAMES[tag]["name"],
            "bag": data[tag]["meta"]["bag"],
            "index_0based": data[tag]["meta"]["index_0based"],
            "stamp": data[tag]["meta"]["header_stamp"]["text"],
            "K": data[tag]["meta"]["K"],
            "D": data[tag]["meta"]["D"],
            "clicks": data[tag]["clicks"]["points"],
            "order": data[tag]["clicks"]["order"],
        }
    with open(OUT + "/t7_metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    print("a_star", a_star, "total", out["a_star_total"])
    for tag in ["A", "B", "C"]:
        s = per[tag]
        print(tag, FRAMES[tag]["name"], "a_i", s["a"], "rms", s["rms"],
              "at_star_rms", at_star[tag]["rms"],
              "dt", abs(s["a"] - a_star),
              "plane", at_star[tag]["plane_distance"])
        lp = lidar[tag]
        print("  lidar", lp.get("ok"), lp.get("distance_m"),
              lp.get("residual_cm"), lp.get("normal_angle_deg"),
              lp.get("distance_ratio"), lp.get("n_points"),
              lp.get("roi"))


if __name__ == "__main__":
    main()
