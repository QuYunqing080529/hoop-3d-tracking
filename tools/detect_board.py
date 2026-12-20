#!/usr/bin/env python3
"""T8 v0 backboard detector: dark frame -> largest component -> quad -> edge fit -> PnP gate.

Pure Python + OpenCV.  No ROS.  No click files are read here.
"""
import argparse
import json
import math
import sys

import cv2
import numpy as np

W_M = 1.100
ASPECT = 0.713
IMG_AREA_FRAC = 0.03
MAX_COMPONENT_FRAC = 0.55
SHORT_LONG_MIN = 0.55
SHORT_LONG_MAX = 0.85
EDGE_RMS_MAX = 2.0
EDGE_MIN_POINTS = 30
PNP_RMS_MAX = 2.0


def fail(reason, **extra):
    out = {"ok": False, "corners": None, "rms": None,
           "edges": {k: {"n": 0, "rms": None}
                     for k in ("top", "right", "bottom", "left")},
           "reason": reason}
    out.update(extra)
    return out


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
    if abs(det) < 1e-9:
        return None
    return np.array([(b1 * c2 - b2 * c1) / det,
                     (c1 * a2 - c2 * a1) / det], np.float64)


def tls_line(pts):
    c = pts.mean(axis=0)
    q = pts - c
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    n = vt[-1]
    n = n / np.linalg.norm(n)
    return n[0], n[1], -float(np.dot(n, c))


def refine_side(gx, gy, p0, p1, n, n_samples=120):
    p0 = np.asarray(p0, np.float64)
    p1 = np.asarray(p1, np.float64)
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 20:
        return None
    u = d / L
    ts = np.linspace(0.15, 0.85, n_samples)
    base = p0[None, :] + ts[:, None] * d[None, :]
    offs = np.arange(-8.0, 8.0 + 1e-9, 0.25)
    pos = base[:, None, :] + offs[None, :, None] * n[None, None, :]
    gxs = bilinear(gx, pos[..., 0], pos[..., 1])
    gys = bilinear(gy, pos[..., 0], pos[..., 1])
    prof = gxs * n[0] + gys * n[1]
    ap = np.abs(prof)
    idx = np.argmax(ap, axis=1)
    rows = np.arange(len(ts))
    peak = ap[rows, idx]
    sub = offs[idx].copy()
    for i in range(len(ts)):
        k = idx[i]
        if 0 < k < len(offs) - 1:
            v0, v1, v2 = ap[i, k - 1], ap[i, k], ap[i, k + 1]
            den = v0 - 2 * v1 + v2
            if abs(den) > 1e-12:
                delta = 0.5 * (v0 - v2) / den
                sub[i] = offs[k] + np.clip(delta, -1.0, 1.0) * 0.25
    med = float(np.median(peak))
    keep = peak >= max(8.0, 0.35 * med)
    pts = base[keep] + sub[keep, None] * n[None, :]
    if keep.sum() < EDGE_MIN_POINTS:
        return None
    a, b, c = tls_line(pts)
    dvals = a * pts[:, 0] + b * pts[:, 1] + c
    rms = float(np.sqrt(np.mean(dvals ** 2)))
    return {"line": (a, b, c), "rms": rms, "n": int(keep.sum()),
            "pts": pts}


def pnp(corners, K):
    H = W_M * ASPECT
    obj = np.array([[0, H, 0], [W_M, H, 0], [W_M, 0, 0], [0, 0, 0]],
                   np.float32)
    img = np.asarray(corners, np.float64)
    try:
        ret, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj, img, K, np.zeros((5, 1)),
            flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not ret:
        return None
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec).reshape(3)
        if tvec[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K,
                                    np.zeros((5, 1)))
        proj = proj.reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
        if best is None or rms < best["rms"]:
            R, _ = cv2.Rodrigues(rvec)
            best = {"rms": rms, "proj": proj, "tvec": tvec,
                    "rvec": np.asarray(rvec).reshape(3),
                    "normal": R[:, 2]}
    return best


def detect(image_path, K=None):
    img = cv2.imread(image_path)
    if img is None:
        return fail(f"cannot read image: {image_path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold, _ = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = (blur < threshold).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k_close)
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(
        dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fail("no dark component", threshold=threshold)
    comps = []
    for c in contours:
        a = float(cv2.contourArea(c))
        x, y, cw, ch = cv2.boundingRect(c)
        touch = x <= 0 or y <= 0 or x + cw >= w or y + ch >= h
        comps.append((a, touch, c))
    comps.sort(key=lambda t: -t[0])
    if not comps:
        return fail("no dark component", threshold=threshold)
    best = None
    fail_reason = "no candidate"
    largest_background = comps[0][0] > MAX_COMPONENT_FRAC * w * h
    for area, touch, c in comps:
        if area < IMG_AREA_FRAC * w * h:
            break
        if touch:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if cw * ch > MAX_COMPONENT_FRAC * w * h:
            continue
        peri = cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(ap) != 4:
            rect = cv2.minAreaRect(c)
            quad = cv2.boxPoints(rect)
        else:
            quad = ap.reshape(-1, 2).astype(np.float64)
        quad = np.asarray(quad, np.float64)
        if not cv2.isContourConvex(quad.astype(np.float32)):
            fail_reason = "component quad not convex"
            continue
        cen = quad.mean(axis=0)
        sides = []
        ok = True
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        for e in range(4):
            p0 = quad[e]
            p1 = quad[(e + 1) % 4]
            d = p1 - p0
            L = np.linalg.norm(d)
            if L < 30:
                ok = False
                break
            u = d / L
            nn = np.array([-u[1], u[0]])
            if np.dot(nn, cen - (p0 + p1) / 2) < 0:
                nn = -nn
            rs = refine_side(gx, gy, p0, p1, nn)
            if rs is None or rs["rms"] > EDGE_RMS_MAX:
                ok = False
                fail_reason = ("edge fit failed" if rs is None
                               else f"edge rms {rs['rms']:.2f}px > 2px")
                break
            sides.append(rs)
        if not ok:
            continue
        lines = [s["line"] for s in sides]
        TL = intersect(lines[0], lines[3])   # top, left
        TR = intersect(lines[0], lines[1])   # top, right
        BR = intersect(lines[2], lines[1])   # bottom, right
        BL = intersect(lines[2], lines[3])   # bottom, left
        if any(q is None for q in [TL, TR, BR, BL]):
            fail_reason = "refined lines do not intersect"
            continue
        corners = [TL, TR, BR, BL]
        c = np.array(corners, np.float64)
        if not cv2.isContourConvex(c.astype(np.float32)):
            fail_reason = "final quad not convex"
            continue
        # self-intersection: proper segment crossings
        # (convex check above already excludes bow-ties)
        area = abs(cv2.contourArea(c.astype(np.float32)))
        if area < IMG_AREA_FRAC * w * h:
            fail_reason = "final area <3%"
            continue
        rect = cv2.minAreaRect(c.astype(np.float32))
        rw, rh = rect[1]
        short_long = min(rw, rh) / max(rw, rh) if max(rw, rh) > 0 else 0
        if not (SHORT_LONG_MIN <= short_long <= SHORT_LONG_MAX):
            fail_reason = f"short/long {short_long:.3f} outside [0.55,0.85]"
            continue
        if K is None:
            K = np.array([[667.5779418945312, 0.0, 480.8759460449219],
                          [0.0, 667.5779418945312, 363.9715576171875],
                          [0.0, 0.0, 1.0]], np.float64)
        pn = pnp(c, K)
        if pn is None:
            fail_reason = "PnP failed"
            continue
        if pn["rms"] > PNP_RMS_MAX:
            fail_reason = f"PnP RMS {pn['rms']:.3f}px > 2px"
            continue
        best = {
            "ok": True,
            "corners": {"TL": c[0].tolist(), "TR": c[1].tolist(),
                        "BR": c[2].tolist(), "BL": c[3].tolist()},
            "rms": pn["rms"],
            "edges": {
                "top": {"n": sides[0]["n"], "rms": sides[0]["rms"]},
                "right": {"n": sides[1]["n"], "rms": sides[1]["rms"]},
                "bottom": {"n": sides[2]["n"], "rms": sides[2]["rms"]},
                "left": {"n": sides[3]["n"], "rms": sides[3]["rms"]},
            },
            "reason": "",
            "threshold": threshold,
            "short_long": short_long,
            "area": area,
            "proj": pn["proj"].tolist(),
        }
        break
    if best is None:
        if largest_background:
            fail_reason = (f"largest dark component is background/full-frame "
                           f"({comps[0][0]:.0f}px2); board merged with "
                           f"background; {fail_reason}")
        return fail(fail_reason or "no candidate passed",
                    threshold=threshold, largest_area=comps[0][0])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--K", default=None,
                    help="optional 9 comma-separated numbers; default A K")
    args = ap.parse_args()
    K = None
    if args.K:
        K = np.array([float(x) for x in args.K.split(",")],
                     np.float64).reshape(3, 3)
    out = detect(args.image, K)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
