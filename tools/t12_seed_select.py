#!/usr/bin/env python3
"""T12: choose formal seed frame for A-D using the selected tracker mode."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et  # noqa: E402

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T12"
SPECS = {
    "A": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/"
                 "Stream_20261204_234019_315/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_234019_315.json",
          "clicks": BASE + "/data/frames/234019_315/clicks_D.json",
          "image": BASE + "/data/frames/234019_315/f0000.png",
          "seed_frame": 0},
    "B": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
                 "Stream_20261204_233735_531/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_233735_531.json",
          "clicks": BASE + "/data/frames/233735_531/clicks_E.json",
          "image": BASE + "/data/frames/233735_531/f0000.png",
          "seed_frame": 0},
    "C": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233804_453/"
                 "Stream_20261204_233804_453/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_233804_453.json",
          "clicks": BASE + "/data/frames/233804_453/clicks_F.json",
          "image": BASE + "/data/frames/233804_453/f0000.png",
          "seed_frame": 0},
    "D": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233830_707/"
                 "Stream_20261204_233830_707/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_233830_707.json",
          "clicks": BASE + "/data/frames/233830_707/clicks_G.json",
          "image": BASE + "/data/frames/233830_707/f0000.png",
          "seed_frame": 0},
}


def margin(c):
    c = np.asarray(c, np.float64)
    return float(min(c[:, 0].min(), (959 - c[:, 0]).min(),
                     c[:, 1].min(), (719 - c[:, 1]).min()))


def support_at(gray, pose, K, p_e, mode):
    blur, gx, gy, mag = et.gradient_maps(gray)
    tau = float(np.percentile(mag, 75))
    m = et.sample_signed(pose, K, gx, gy, mag, p_e, 6.0, tau=tau,
                         ridge_mode=mode)
    st = et.edge_stats(m, tau)
    v = m["valid"]
    if not np.any(v):
        sup = 0.0
    else:
        sup = float(np.mean((m["peaks"][v] > tau) &
                            (np.abs(m["deltas"][v]) <= 2.0)))
    edges = {name: {"delta": st[e]["delta"], "sigma": st[e]["sigma"],
                    "support": st[e]["support"],
                    "valid_ratio": st[e]["valid_ratio"], "n": st[e]["n"]}
             for e, name in enumerate(et.EDGE_NAMES)}
    return sup, edges, tau


def choose_one(seg, mode):
    sp = SPECS[seg]
    K = et.K_from(json.load(open(sp["baginfo"])))
    img = cv2.imread(sp["image"], cv2.IMREAD_GRAYSCALE)
    hc = et.human_corners(sp["clicks"])
    rms, rv, tv = et.pnp(hc, K)
    seed_pose = (rv, tv)
    p_e, tau0 = et.polarity_from_seed(img, K, seed_pose)
    seed_corners = et.pose_to_corners(seed_pose, K)
    seed_margin = margin(seed_corners)
    sup, edges, tau = support_at(img, seed_pose, K, p_e, mode)
    base = {
        "segment": seg, "source_seed_frame": 0, "mode": mode,
        "seed_pnp_rms": rms, "p_e": p_e, "tau": tau,
        "source_seed_corners": seed_corners.tolist(),
        "source_seed_margin": seed_margin,
    }
    if seed_margin >= 30.0:
        base.update({"formal_seed_frame": 0, "no_seed_frames": 0,
                     "threshold_used": 30.0,
                     "selection": "existing seed already >=30 px",
                     "pose": [rv.tolist(), tv.tolist()],
                     "support": sup, "edges": edges,
                     "corners": seed_corners.tolist(),
                     "margin": seed_margin})
        json.dump(base, open(f"{OUT}/seed_{seg}.json", "w"), indent=2)
        print(seg, "k=0 existing seed, margin", seed_margin, flush=True)
        return base

    frames = et.read_frames(sp["bag"])
    print(f"{seg}: probe {len(frames)} frames from seed", flush=True)
    pose = seed_pose
    prev = None
    prev2 = None
    rows = []
    for idx in range(len(frames)):
        fr = frames[idx]
        if idx == 0:
            r = et.track_once_t12(fr["gray"], seed_pose, K, p_e,
                                  ridge_mode=mode)
            if r.get("ok"):
                pose = r["pose"]
            prev = pose
            prev2 = seed_pose
        else:
            r = et.track_once_t12(fr["gray"], pose, K, p_e,
                                  prev_pose=prev, prev2_pose=prev2,
                                  ridge_mode=mode)
            if r.get("ok"):
                pose = r["pose"]
            prev2, prev = prev, pose
        c = et.pose_to_corners(pose, K)
        m = margin(c)
        row = {"frame": idx, "pose": [np.asarray(pose[0]).tolist(),
                                      np.asarray(pose[1]).tolist()],
               "corners": c.tolist(), "margin": m,
               "support": float(r.get("support", 0.0)),
               "ok": bool(r.get("ok")),
               "edges": {k: {"delta": v.get("delta"),
                              "sigma": v.get("sigma"),
                              "support": v.get("support")}
                          for k, v in (r.get("edges") or {}).items()}}
        rows.append(row)
        if m >= 30.0:
            base.update({"formal_seed_frame": idx,
                         "no_seed_frames": idx,
                         "threshold_used": 30.0,
                         "selection": f"first frame with four corners >=30 px",
                         "pose": row["pose"], "support": row["support"],
                         "edges": row["edges"], "corners": row["corners"],
                         "margin": m})
            json.dump(base, open(f"{OUT}/seed_{seg}.json", "w"), indent=2)
            print(seg, "k=", idx, "margin", m, "support", row["support"],
                  flush=True)
            return base
    # fallback 20 px
    for row in rows:
        if row["margin"] >= 20.0:
            base.update({"formal_seed_frame": row["frame"],
                         "no_seed_frames": row["frame"],
                         "threshold_used": 20.0,
                         "selection": "first frame with four corners >=20 px (fallback)",
                         "pose": row["pose"], "support": row["support"],
                         "edges": row["edges"], "corners": row["corners"],
                         "margin": row["margin"]})
            json.dump(base, open(f"{OUT}/seed_{seg}.json", "w"), indent=2)
            print(seg, "k=", row["frame"], "margin", row["margin"],
                  "fallback20", flush=True)
            return base
    # most lenient tracked frame
    row = max(rows, key=lambda z: z["margin"])
    base.update({"formal_seed_frame": row["frame"],
                 "no_seed_frames": row["frame"],
                 "threshold_used": 0.0,
                 "selection": "no frame >=20 px; most lenient tracked frame",
                 "pose": row["pose"], "support": row["support"],
                 "edges": row["edges"], "corners": row["corners"],
                 "margin": row["margin"]})
    json.dump(base, open(f"{OUT}/seed_{seg}.json", "w"), indent=2)
    print(seg, "most lenient", row["frame"], "margin", row["margin"],
          flush=True)
    return base


def main():
    reg = json.load(open(OUT + "/regression.json"))
    mode = reg.get("chosen")
    if mode not in ("nearest", "strongest"):
        raise SystemExit("regression has no chosen mode")
    print("MODE", mode, flush=True)
    for seg in "ABCD":
        choose_one(seg, mode)
    # E is no-seed by construction
    json.dump({"segment": "E", "mode": mode, "no_seed": True,
               "formal_seed_frame": None,
               "selection": "no seed by design; all frames INVALID(NO_TARGET)"},
              open(OUT + "/seed_E.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
