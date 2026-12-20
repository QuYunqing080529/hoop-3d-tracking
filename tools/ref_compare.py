#!/usr/bin/env python3
"""Compare two independent manual passes: raw click lines, no fitting.

For each pass: intersect the four clicked lines, then scan H/W in
[0.60, 0.95] step 0.005 with solvePnPGeneric(IPPE), keep t_z>0,
choose the lower RMS solution per ratio, and the ratio with the lowest RMS.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

W_MM = 1100.0
NAMES = ["TL", "TR", "BR", "BL"]
EDGES = ["top", "right", "bottom", "left"]
OBJ_ID = {
    "TL": (0.0, 1.0, 0.0),
    "TR": (1.0, 1.0, 0.0),
    "BR": (1.0, 0.0, 0.0),
    "BL": (0.0, 0.0, 0.0),
}


def line_through(p0, p1):
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-9:
        raise ValueError("degenerate clicked edge")
    a, b = -dy / L, dx / L
    c = -(a * x0 + b * y0)
    return a, b, c


def intersect(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        raise ValueError("parallel clicked edges")
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def pass_geometry(pts):
    lines = {}
    for e, name in enumerate(EDGES):
        lines[name] = line_through(pts[2 * e], pts[2 * e + 1])
    ip = {
        "TL": intersect(lines["top"], lines["left"]),
        "TR": intersect(lines["top"], lines["right"]),
        "BL": intersect(lines["bottom"], lines["left"]),
        "BR": intersect(lines["bottom"], lines["right"]),
    }
    return lines, ip


def solve_pass(pts, K, D):
    lines, ip = pass_geometry(pts)
    corners = np.array([ip[n] for n in NAMES], np.float64)
    img_pts = corners.reshape(-1, 1, 2)
    Darg = None if len(D) == 0 else D

    best = None
    for ratio in np.arange(0.60, 0.9501, 0.005):
        H = W_MM * ratio
        obj = np.array([(OBJ_ID[n][0] * W_MM, OBJ_ID[n][1] * H, 0.0)
                        for n in NAMES], np.float64).reshape(-1, 1, 3)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj, img_pts, K, Darg, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        for rv, tv in zip(rvecs, tvecs):
            if float(np.ravel(tv)[2]) <= 0:
                continue
            proj, _ = cv2.projectPoints(obj, rv, tv, K, Darg)
            proj = proj.reshape(-1, 2)
            err = np.linalg.norm(proj - corners, axis=1)
            rms = float(math.sqrt(float(np.mean(err ** 2))))
            if best is None or rms < best["rms"]:
                best = {"ratio": float(ratio), "rms": rms,
                        "rvec": rv.reshape(-1).tolist(),
                        "tvec": tv.reshape(-1).tolist(),
                        "per_corner": {n: float(e)
                                       for n, e in zip(NAMES, err)},
                        "proj": proj}
    if best is None:
        raise SystemExit("no t_z>0 PnP solution in H/W scan")
    return lines, ip, corners, best


def draw_line(img, line, color, dashed=False, thickness=1):
    a, b, c = line
    h, w = img.shape[:2]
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
    best, bd = None, -1
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dd = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
            if dd > bd:
                bd, best = dd, (pts[i], pts[j])
    p, q = best
    if not dashed:
        cv2.line(img, (int(round(p[0])), int(round(p[1]))),
                 (int(round(q[0])), int(round(q[1]))), color, thickness,
                 cv2.LINE_AA)
        return
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    n = max(1, int(L / 14.0))
    for k in range(n + 1):
        t0 = k / (n + 1.0)
        t1 = min(1.0, t0 + 0.55 / (n + 1.0))
        x0 = p[0] + (q[0] - p[0]) * t0
        y0 = p[1] + (q[1] - p[1]) * t0
        x1 = p[0] + (q[0] - p[0]) * t1
        y1 = p[1] + (q[1] - p[1]) * t1
        cv2.line(img, (int(round(x0)), int(round(y0))),
                 (int(round(x1)), int(round(y1))), color, thickness,
                 cv2.LINE_AA)


def bbox(corners):
    return (float(corners[:, 0].max() - corners[:, 0].min()),
            float(corners[:, 1].max() - corners[:, 1].min()))


def text(img, s, org, color=(255, 255, 255), scale=0.62):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clicks-a", default="/mnt/f/bigtask/data/frames/234019_315/clicks_A.json")
    ap.add_argument("--clicks-b", default="/mnt/f/bigtask/data/frames/234019_315/clicks_B.json")
    ap.add_argument("--meta", default="/mnt/f/bigtask/data/frames/234019_315/f0096.json")
    ap.add_argument("--image", default="/mnt/f/bigtask/data/frames/234019_315/f0096.png")
    ap.add_argument("--outdir", default="/mnt/f/bigtask/work/repeat")
    args = ap.parse_args()

    for p in (args.clicks_a, args.clicks_b):
        if not os.path.exists(p):
            raise SystemExit(f"missing click file: {p} (need both A and B)")
    a = json.load(open(args.clicks_a))
    b = json.load(open(args.clicks_b))
    for name, c in (("A", a), ("B", b)):
        if len(c.get("points", [])) != 8:
            raise SystemExit(f"click file {name} does not contain 8 points")

    meta = json.load(open(args.meta))
    K = np.array(meta["K"], np.float64).reshape(3, 3)
    D = np.array(meta["D"], np.float64).reshape(-1, 1)

    la, ipa, ca, ba = solve_pass(a["points"], K, D)
    lb, ipb, cb, bb = solve_pass(b["points"], K, D)

    devs = np.linalg.norm(ca - cb, axis=1)
    max_dev = float(devs.max())
    mean_dev = float(devs.mean())
    d_hw = abs(ba["ratio"] - bb["ratio"])
    bba, bbb = bbox(ca), bbox(cb)
    dw = abs(bba[0] - bbb[0])
    dh = abs(bba[1] - bbb[1])

    if max_dev <= 2.0 + 1e-9 and d_hw <= 0.010 + 1e-9:
        judge = "good"
    elif max_dev <= 4.0 + 1e-9 and d_hw <= 0.020 + 1e-9:
        judge = "marginal"
    else:
        judge = "unstable"
    worst = NAMES[int(np.argmax(devs))]

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    vis = img.copy()
    edge_colors = {"top": (0, 0, 255), "right": (0, 255, 0),
                   "bottom": (255, 0, 0), "left": (255, 0, 255)}
    for name in EDGES:
        draw_line(vis, la[name], edge_colors[name], dashed=False)
    for name in EDGES:
        draw_line(vis, lb[name], edge_colors[name], dashed=True)
    for i, n in enumerate(NAMES):
        pa = (int(round(ca[i, 0])), int(round(ca[i, 1])))
        pb = (int(round(cb[i, 0])), int(round(cb[i, 1])))
        cv2.line(vis, pa, pb, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.circle(vis, pa, 6, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, pb, 9, (255, 255, 0), 2, cv2.LINE_AA)
        mx = (pa[0] + pb[0]) // 2
        my = (pa[1] + pb[1]) // 2
        text(vis, f"{n} {devs[i]:.2f}px", (mx + 5, my - 5),
             (255, 255, 255), 0.5)
    lines_txt = [
        f"A RMS={ba['rms']:.3f}px  H/W={ba['ratio']:.3f}",
        f"B RMS={bb['rms']:.3f}px  H/W={bb['ratio']:.3f}",
        f"max dev={max_dev:.3f}px  dHW={d_hw:.3f}",
        "solid=A  dashed=B  yellow=A  cyan=B",
    ]
    for i, s in enumerate(lines_txt):
        text(vis, s, (14, 28 + i * 26), (255, 255, 255), 0.58)
    os.makedirs(args.outdir, exist_ok=True)
    out_png = os.path.join(args.outdir, "compare.png")
    if not cv2.imwrite(out_png, vis):
        raise SystemExit(f"cv2.imwrite failed: {out_png}")

    metrics = {
        "A": {"tag": a.get("tag"), "clicks": a["points"],
              "corners": {n: [float(ca[i, 0]), float(ca[i, 1])]
                          for i, n in enumerate(NAMES)},
              "H_over_W": ba["ratio"], "rms_px": ba["rms"],
              "per_corner_error_px": ba["per_corner"],
              "tvec": ba["tvec"], "rvec": ba["rvec"],
              "bbox": list(bba)},
        "B": {"tag": b.get("tag"), "clicks": b["points"],
              "corners": {n: [float(cb[i, 0]), float(cb[i, 1])]
                          for i, n in enumerate(NAMES)},
              "H_over_W": bb["ratio"], "rms_px": bb["rms"],
              "per_corner_error_px": bb["per_corner"],
              "tvec": bb["tvec"], "rvec": bb["rvec"],
              "bbox": list(bbb)},
        "deviation_px": {n: float(devs[i]) for i, n in enumerate(NAMES)},
        "max_deviation_px": max_dev,
        "mean_deviation_px": mean_dev,
        "delta_H_over_W": d_hw,
        "bbox_delta_px": {"width": dw, "height": dh},
        "judgement": judge,
        "worst_corner": worst,
    }
    out_json = os.path.join(args.outdir, "repeat_metrics.json")
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"saved {out_png}")
    print(f"saved {out_json}")
    print(f"A: H/W={ba['ratio']:.3f} RMS={ba['rms']:.4f} "
          f"tvec={[round(v,3) for v in ba['tvec']]}")
    print(f"B: H/W={bb['ratio']:.3f} RMS={bb['rms']:.4f} "
          f"tvec={[round(v,3) for v in bb['tvec']]}")
    print("corner deviations: " + ", ".join(
        f"{n}={devs[i]:.3f}" for i, n in enumerate(NAMES)))
    print(f"max={max_dev:.3f} mean={mean_dev:.3f} dHW={d_hw:.3f} "
          f"bbox_delta={dw:.3f}x{dh:.3f} judge={judge} worst={worst}")


if __name__ == "__main__":
    main()
