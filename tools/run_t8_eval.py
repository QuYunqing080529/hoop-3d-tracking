#!/usr/bin/env python3
"""T8 evaluation on 3 positives + 3 empty-scene negatives."""
import json
import math
import os
import sys

import cv2
import numpy as np

BASE = "/mnt/f/bigtask"
sys.path.insert(0, BASE + "/tools")
from detect_board import detect, line_through, intersect  # noqa: E402

OUT = BASE + "/work/T8"
os.makedirs(OUT, exist_ok=True)

SAMPLES = [
    ("A_f0096", BASE + "/data/frames/234019_315/f0096.png",
     BASE + "/data/frames/234019_315/f0096.json",
     BASE + "/data/frames/234019_315/clicks_A.json"),
    ("B_f0294", BASE + "/data/frames/233735_531/f0294.png",
     BASE + "/data/frames/233735_531/f0294.json",
     BASE + "/data/frames/233735_531/clicks_B.json"),
    ("C_f0140", BASE + "/data/frames/233804_453/f0140.png",
     BASE + "/data/frames/233804_453/f0140.json",
     BASE + "/data/frames/233804_453/clicks_C.json"),
    ("N_f0020", BASE + "/data/frames/234216_895/f0020.png",
     BASE + "/data/frames/234216_895/f0020.json", None),
    ("N_f0080", BASE + "/data/frames/234216_895/f0080.png",
     BASE + "/data/frames/234216_895/f0080.json", None),
    ("N_f0150", BASE + "/data/frames/234216_895/f0150.png",
     BASE + "/data/frames/234216_895/f0150.json", None),
]


def human_corners(clicks_path):
    pts = np.asarray(json.load(open(clicks_path))["points"], np.float64)
    lines = {
        "top": line_through(pts[0], pts[1]),
        "right": line_through(pts[2], pts[3]),
        "bottom": line_through(pts[4], pts[5]),
        "left": line_through(pts[6], pts[7]),
    }
    return np.array([
        intersect(lines["top"], lines["left"]),
        intersect(lines["top"], lines["right"]),
        intersect(lines["bottom"], lines["right"]),
        intersect(lines["bottom"], lines["left"]),
    ], np.float64)


def draw_overlay(image_path, name, result, human):
    img = cv2.imread(image_path)
    if img is None:
        return None
    if human is not None:
        h = np.vstack([human, human[0]]).astype(np.int32)
        cv2.polylines(img, [h], True, (255, 255, 0), 2, cv2.LINE_AA)
        for q in human:
            cv2.circle(img, (int(round(q[0])), int(round(q[1]))), 4,
                       (255, 255, 0), -1, cv2.LINE_AA)
    if result.get("ok"):
        c = result["corners"]
        order = ["TL", "TR", "BR", "BL"]
        pts = np.array([c[k] for k in order], np.float64)
        for e in range(4):
            p0 = pts[e]
            p1 = pts[(e + 1) % 4]
            cv2.line(img, tuple(np.round(p0).astype(int)),
                     tuple(np.round(p1).astype(int)), (0, 0, 255), 2,
                     cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(p0).astype(int)), 5,
                       (0, 255, 255), -1, cv2.LINE_AA)
        proj = np.array(result["proj"], np.float64)
        q = np.vstack([proj, proj[0]])
        cv2.polylines(img, [q.astype(np.int32)], True, (255, 255, 255),
                      2, cv2.LINE_AA)
        txt = f"{name} ok RMS={result['rms']:.2f}px"
        color = (0, 255, 0)
    else:
        txt = f"{name} FAIL: {result.get('reason', '')}"
        color = (0, 0, 255)
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 2, cv2.LINE_AA)
    path = OUT + f"/overlay_{name}.png"
    cv2.imwrite(path, img)
    return path


def main():
    rows = []
    for name, image, meta_path, clicks in SAMPLES:
        meta = json.load(open(meta_path))
        K = np.array(meta["K"], np.float64).reshape(3, 3)
        human = human_corners(clicks) if clicks else None
        result = detect(image, K)
        errs = None
        mean_err = None
        max_err = None
        if result.get("ok") and human is not None:
            c = result["corners"]
            auto = np.array([c["TL"], c["TR"], c["BR"], c["BL"]],
                            np.float64)
            errs = np.linalg.norm(auto - human, axis=1).tolist()
            mean_err = float(np.mean(errs))
            max_err = float(np.max(errs))
        overlay = draw_overlay(image, name, result, human)
        row = {
            "name": name,
            "image": image,
            "ok": bool(result.get("ok")),
            "corners": result.get("corners"),
            "human": human.tolist() if human is not None else None,
            "errors": errs,
            "mean_err": mean_err,
            "max_err": max_err,
            "rms": result.get("rms"),
            "edges": result.get("edges"),
            "reason": result.get("reason"),
            "threshold": result.get("threshold"),
            "overlay": overlay,
        }
        rows.append(row)
        print(f"{name}: ok={row['ok']} rms={row['rms']} "
              f"mean={mean_err} max={max_err} reason={row['reason']}")
    with open(OUT + "/eval.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\n| frame | ok | mean err | max err | RMS | reason |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['ok']} | {r['mean_err']} | "
              f"{r['max_err']} | {r['rms']} | {r['reason']} |")


if __name__ == "__main__":
    main()
