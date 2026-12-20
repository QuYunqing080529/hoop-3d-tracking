#!/usr/bin/env python3
"""ref01: outer contour + sleeve bottom, outermost positive gradient peak.

No candidate selection by a human: the rule is explicitly "outermost peak".
No archive data is read.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

W_MM = 1100.0
H_MM = 850.0
NAMES = ["TL", "TR", "BR", "BL"]
EDGES = ["top", "right", "bottom", "left"]
COLORS = {
    "top": (0, 0, 255),
    "right": (0, 255, 0),
    "bottom": (255, 0, 0),
    "left": (255, 0, 255),
}
OBJ = {
    "TL": (0.0, H_MM, 0.0),
    "TR": (W_MM, H_MM, 0.0),
    "BR": (W_MM, 0.0, 0.0),
    "BL": (0.0, 0.0, 0.0),
}


def bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy)
            + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy
            + img[y1, x1] * fx * fy)


def canonical(a, b, c):
    if a < 0 or (abs(a) < 1e-12 and b < 0):
        return -a, -b, -c
    return a, b, c


def tls_line(pts):
    mean = pts.mean(axis=0)
    q = pts - mean
    cov = q.T @ q / len(pts)
    vals, vecs = np.linalg.eigh(cov)
    normal = vecs[:, 0]
    a, b = float(normal[0]), float(normal[1])
    norm = math.hypot(a, b)
    a, b = a / norm, b / norm
    c = -(a * mean[0] + b * mean[1])
    return canonical(a, b, c)


def ransac_line(pts, thr=0.7, iters=500, seed=0):
    pts = np.asarray(pts, np.float64)
    n = len(pts)
    if n < 2:
        raise ValueError("fewer than 2 points")
    rng = np.random.default_rng(seed)
    best_mask = None
    best_count = -1
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[i] - pts[j]
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        a, b = -d[1] / L, d[0] / L
        c = -(a * pts[i, 0] + b * pts[i, 1])
        r = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
        mask = r <= thr
        cnt = int(mask.sum())
        if cnt > best_count:
            best_count = cnt
            best_mask = mask
    if best_mask is None or best_count < 2:
        raise ValueError("RANSAC failed")
    a, b, c = tls_line(pts[best_mask])
    r = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
    inliers = r <= thr
    a, b, c = tls_line(pts[inliers])
    res = np.abs(a * pts[inliers, 0] + b * pts[inliers, 1] + c)
    rms = float(math.sqrt(float(np.mean(res ** 2))))
    return (a, b, c), inliers, rms


def sample_outer(gx, gy, p0, p1, centroid):
    p0 = np.asarray(p0, np.float64)
    p1 = np.asarray(p1, np.float64)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        raise ValueError("degenerate edge clicks")
    u = d / L
    n = np.array([-u[1], u[0]], np.float64)
    if np.dot(n, (p0 + p1) / 2.0 - centroid) < 0:
        n = -n

    ts = np.linspace(0.15, 0.85, 300)
    base = p0[None, :] + ts[:, None] * d[None, :]
    offs = np.arange(-25.0, 25.0 + 1e-9, 0.1)
    pos = base[:, None, :] + offs[None, :, None] * n[None, None, :]
    gxs = bilinear(gx, pos[..., 0], pos[..., 1])
    gys = bilinear(gy, pos[..., 0], pos[..., 1])
    prof = gxs * n[0] + gys * n[1]

    pts = []
    chosen_s = []
    chosen_strength = []
    second_s = []
    second_strength = []
    for i in range(len(ts)):
        v = prof[i]
        mx = float(v.max())
        if mx <= 0:
            continue
        thr = 0.5 * mx
        peaks = [k for k in range(1, len(offs) - 1)
                 if v[k] > v[k - 1] and v[k] >= v[k + 1] and v[k] >= thr]
        if not peaks:
            continue
        peaks.sort(key=lambda k: offs[k], reverse=True)
        k = peaks[0]
        s = float(offs[k])
        st = float(v[k])
        if 0 < k < len(offs) - 1:
            v0, v1, v2 = v[k - 1], v[k], v[k + 1]
            den = v0 - 2.0 * v1 + v2
            if abs(den) > 1e-9:
                delta = 0.5 * (v0 - v2) / den
                s = float(offs[k] + np.clip(delta, -1.0, 1.0) * 0.1)
        pts.append(base[i] + s * n)
        chosen_s.append(s)
        chosen_strength.append(st)
        if len(peaks) >= 2:
            k2 = peaks[1]
            second_s.append(float(offs[k2]))
            second_strength.append(float(v[k2]))
    return (np.asarray(pts, np.float64).reshape(-1, 2),
            np.asarray(chosen_s), np.asarray(chosen_strength),
            np.asarray(second_s), np.asarray(second_strength), n)


def draw_clipped_line(vis, line, color, thickness=1):
    a, b, c = line
    h, w = vis.shape[:2]
    pts = []
    if abs(b) > 1e-9:
        for x in (0.0, w - 1.0):
            y = -(a * x + c) / b
            if -1e6 < y < 1e6:
                pts.append((x, y))
    if abs(a) > 1e-9:
        for y in (0.0, h - 1.0):
            x = -(b * y + c) / a
            if -1e6 < x < 1e6:
                pts.append((x, y))
    best = None
    bd = -1
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dd = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
            if dd > bd:
                bd = dd
                best = (pts[i], pts[j])
    p, q = best
    cv2.line(vis, (int(round(p[0])), int(round(p[1]))),
             (int(round(q[0])), int(round(q[1]))), color, thickness, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/mnt/f/bigtask/data/frames/234019_315/f0096.png")
    ap.add_argument("--meta", default="/mnt/f/bigtask/data/frames/234019_315/f0096.json")
    ap.add_argument("--clicks", default="/mnt/f/bigtask/data/frames/234019_315/ref01_clicks.json")
    ap.add_argument("--outdir", default="/mnt/f/bigtask/work/ref01")
    args = ap.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    meta = json.load(open(args.meta))
    clicks = json.load(open(args.clicks))
    if clicks.get("order") != ["top", "top", "right", "right",
                               "bottom", "bottom", "left", "left"]:
        raise SystemExit(f"unexpected click order: {clicks.get('order')}")
    pts = clicks["points"]
    if len(pts) != 8:
        raise SystemExit("need 8 click points")
    centroid = np.mean(np.array(pts, np.float64), axis=0)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    lines = {}
    edge_info = {}
    for e in range(4):
        name = EDGES[e]
        p0, p1 = pts[2 * e], pts[2 * e + 1]
        samples, ss, sts, ss2, sts2, n = sample_outer(gx, gy, p0, p1, centroid)
        selected = int(len(samples))
        if selected < 80:
            raise SystemExit(f"edge {name}: selected points {selected}/300 < 80; "
                             f"no enough outermost peaks")
        line, inl, rms = ransac_line(samples, 0.7, 500, seed=0)
        lines[name] = line
        edge_info[name] = {
            "clicks": [p0, p1],
            "normal": [float(n[0]), float(n[1])],
            "line": [float(v) for v in line],
            "selected": selected,
            "samples_total": 300,
            "inliers": int(inl.sum()),
            "rms_px": float(rms),
            "mean_s_px": float(np.mean(ss)),
            "mean_strength": float(np.mean(sts)),
            "second_s_px": float(np.mean(ss2)) if len(ss2) else None,
            "second_strength": float(np.mean(sts2)) if len(sts2) else None,
            "second_count": int(len(ss2)),
            "second_is_outer": False,
        }
        print(f"{name}: selected={selected}/300 inliers={int(inl.sum())} "
              f"rms={rms:.3f} mean_s={np.mean(ss):+.2f} "
              f"second_s={np.mean(ss2):+.2f} (n={len(ss2)})" if len(ss2)
              else f"{name}: selected={selected}/300 inliers={int(inl.sum())} "
                   f"rms={rms:.3f} mean_s={np.mean(ss):+.2f} second=none")

    def intersect(l1, l2):
        a1, b1, c1 = l1
        a2, b2, c2 = l2
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-12:
            raise ValueError("parallel edges")
        return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)

    ip = {
        "TL": intersect(lines["top"], lines["left"]),
        "TR": intersect(lines["top"], lines["right"]),
        "BL": intersect(lines["bottom"], lines["left"]),
        "BR": intersect(lines["bottom"], lines["right"]),
    }
    quad = np.array([ip[n] for n in NAMES], np.float64)
    e1 = quad[1] - quad[0]
    e2 = quad[2] - quad[1]
    e3 = quad[3] - quad[2]
    e4 = quad[0] - quad[3]
    def cross_z(x, y):
        return x[0] * y[1] - x[1] * y[0]
    cs = [cross_z(e1, e2), cross_z(e2, e3), cross_z(e3, e4), cross_z(e4, e1)]
    convex = bool(all(v > 1e-9 for v in cs) or all(v < -1e-9 for v in cs))
    def seg_intersect(a, b, c, d):
        def ori(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (ori(a, b, c) * ori(a, b, d) < 0) and \
               (ori(c, d, a) * ori(c, d, b) < 0)
    self_int = bool(seg_intersect(quad[0], quad[1], quad[2], quad[3])
                    or seg_intersect(quad[1], quad[2], quad[3], quad[0]))
    dists = [float(np.linalg.norm(quad[i] - quad[j]))
             for i in range(4) for j in range(i + 1, 4)]
    min_pair = float(min(dists))
    bbox_w = float(quad[:, 0].max() - quad[:, 0].min())
    bbox_h = float(quad[:, 1].max() - quad[:, 1].min())

    K = np.array(meta["K"], np.float64).reshape(3, 3)
    D = np.array(meta["D"], np.float64).reshape(-1, 1)
    obj_pts = np.array([OBJ[n] for n in NAMES], np.float64).reshape(-1, 1, 3)
    img_pts = quad.reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise SystemExit("solvePnP IPPE failed")
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, rvec, tvec,
                                  useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise SystemExit("solvePnP ITERATIVE failed")
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - quad, axis=1)
    rms = float(math.sqrt(float(np.mean(err ** 2))))
    imax = int(np.argmax(err))

    os.makedirs(args.outdir, exist_ok=True)

    vis = img.copy()
    for name in EDGES:
        draw_clipped_line(vis, lines[name], COLORS[name], 1)
    for e, name in enumerate(EDGES):
        for p in pts[2 * e:2 * e + 2]:
            cv2.drawMarker(vis, tuple(p), COLORS[name], cv2.MARKER_CROSS, 9, 1,
                           cv2.LINE_AA)
    for n in NAMES:
        cv2.circle(vis, (int(round(ip[n][0])), int(round(ip[n][1]))), 6,
                   (0, 255, 255), -1, cv2.LINE_AA)
    poly = np.round(proj).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [poly], True, (255, 255, 255), 2, cv2.LINE_AA)
    for (x, y) in proj:
        cv2.circle(vis, (int(round(x)), int(round(y))), 9,
                   (255, 255, 255), 2, cv2.LINE_AA)
    L = 0.3 * W_MM
    axis_pts = np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]],
                        np.float64).reshape(-1, 1, 3)
    ap2, _ = cv2.projectPoints(axis_pts, rvec, tvec, K, D)
    ap2 = ap2.reshape(-1, 2)
    o = (int(round(ap2[0][0])), int(round(ap2[0][1])))
    for i, (color, name) in enumerate([((0, 0, 255), "X"),
                                       ((0, 255, 0), "Y"),
                                       ((255, 0, 0), "Z")], start=1):
        p = (int(round(ap2[i][0])), int(round(ap2[i][1])))
        cv2.arrowedLine(vis, o, p, color, 2, cv2.LINE_AA, tipLength=0.06)
        cv2.putText(vis, name, (p[0] + 6, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    texts = [f"frame {meta['frame']}", f"RMS = {rms:.3f} px",
             "outer+sleeve, outermost-peak"]
    for i, t in enumerate(texts):
        org = (16, 36 + i * 30)
        cv2.putText(vis, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(vis, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (255, 255, 255), 2, cv2.LINE_AA)
    overlay = os.path.join(args.outdir, "ref01_overlay.png")
    if not cv2.imwrite(overlay, vis):
        raise SystemExit(f"cv2.imwrite failed: {overlay}")

    pad = 110
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    cell = 660
    grid = np.zeros((2 * cell, 2 * cell, 3), np.uint8)
    layout = [("TL", 0, 0), ("TR", 0, 1), ("BL", 1, 0), ("BR", 1, 1)]
    adj = {"TL": ["top", "left"], "TR": ["top", "right"],
           "BL": ["bottom", "left"], "BR": ["bottom", "right"]}
    for n, r, cidx in layout:
        x, y = ip[n]
        cx, cy = int(round(x)), int(round(y))
        crop = padded[cy + pad - 55:cy + pad + 55,
                      cx + pad - 55:cx + pad + 55]
        big = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_NEAREST)
        px = (x - (cx - 55)) * 6.0
        py = (y - (cy - 55)) * 6.0
        for en in adj[n]:
            a, b, cc = lines[en]
            dx, dy = b, -a
            k = 2000.0 / max(abs(dx), abs(dy), 1e-9)
            p1 = (int(round(px - dx * k)), int(round(py - dy * k)))
            p2 = (int(round(px + dx * k)), int(round(py + dy * k)))
            cv2.line(big, p1, p2, COLORS[en], 1, cv2.LINE_AA)
        p = (int(round(px)), int(round(py)))
        cv2.circle(big, p, 16, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(big, p, 16, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(big, n, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(big, n, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255), 2, cv2.LINE_AA)
        grid[r * cell:(r + 1) * cell, cidx * cell:(cidx + 1) * cell] = big
    zoom = os.path.join(args.outdir, "ref01_zoom.png")
    if not cv2.imwrite(zoom, grid):
        raise SystemExit(f"cv2.imwrite failed: {zoom}")

    edges_out = {
        "frame": meta["frame"],
        "image": args.image,
        "board_W_mm": W_MM, "board_H_mm": H_MM,
        "board_size_note": ("placeholder, not measured; H/W chosen from the "
                            "observed projected aspect only to make residuals "
                            "reflect edge-fit quality; replace after measurement"),
        "sampling": {"samples_per_edge": 300, "t_range": [0.15, 0.85],
                     "window_px": [-25.0, 25.0], "step_px": 0.1,
                     "peak_rule": "largest s among positive local maxima >= "
                                  "0.5 * per-sample max positive",
                     "parabola": True},
        "clicks": {en: edge_info[en]["clicks"] for en in EDGES},
        "edges": edge_info,
        "intersections": {n: [ip[n][0], ip[n][1]] for n in NAMES},
        "checks": {"convex": convex, "self_intersects": self_int,
                   "min_pairwise_distance_px": min_pair,
                   "bbox_width_px": bbox_w, "bbox_height_px": bbox_h},
    }
    edges_json = os.path.join(args.outdir, "ref01_edges.json")
    with open(edges_json, "w") as f:
        json.dump(edges_out, f, indent=2)

    pnp = {
        "frame": meta["frame"],
        "rvec": [float(v) for v in rvec.reshape(-1)],
        "tvec": [float(v) for v in tvec.reshape(-1)],
        "rms_px": rms,
        "per_corner_error_px": {n: float(e) for n, e in zip(NAMES, err)},
        "max_error_px": float(err[imax]),
        "max_error_corner": NAMES[imax],
        "corners_px": {n: [float(quad[i, 0]), float(quad[i, 1])]
                       for i, n in enumerate(NAMES)},
        "reproj_px": {n: [float(proj[i, 0]), float(proj[i, 1])]
                      for i, n in enumerate(NAMES)},
        "corners_board_mm": {n: list(OBJ[n]) for n in NAMES},
        "board_W_mm": W_MM, "board_H_mm": H_MM,
        "board_size_note": "placeholder, not measured",
        "solvepnp": ["SOLVEPNP_IPPE", "SOLVEPNP_ITERATIVE"],
        "axis_length_mm": L,
        "K": K.tolist(), "D": D.reshape(-1).tolist(),
    }
    pnp_json = os.path.join(args.outdir, "ref01_pnp.json")
    with open(pnp_json, "w") as f:
        json.dump(pnp, f, indent=2)

    print(f"saved {overlay}")
    print(f"saved {zoom}")
    print(f"saved {edges_json}")
    print(f"saved {pnp_json}")
    print("intersections: " + ", ".join(
        f"{n}=({ip[n][0]:.3f},{ip[n][1]:.3f})" for n in NAMES))
    print(f"convex={convex} self_intersects={self_int} "
          f"min_pair={min_pair:.3f} bbox={bbox_w:.3f}x{bbox_h:.3f}")
    print(f"PnP RMS={rms:.4f}px max={err[imax]:.4f}px @ {NAMES[imax]}")
    print("per-corner: " + ", ".join(f"{n}={e:.3f}" for n, e in zip(NAMES, err)))


if __name__ == "__main__":
    main()
