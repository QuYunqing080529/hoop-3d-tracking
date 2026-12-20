#!/usr/bin/env python3
"""T12 regression on 234019 f0096: nearest vs strongest ridge."""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et  # noqa: E402

BASE = "/mnt/f/bigtask"
BAGINFO = BASE + "/data/baginfo/Stream_20261204_234019_315.json"
IMG = BASE + "/data/frames/234019_315/f0096.png"
CLICKS = BASE + "/data/frames/234019_315/clicks_A.json"
OUT = BASE + "/work/T12"


def errors(a, b):
    e = np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)
    return e, float(e.mean()), float(e.max())


def run_mode(mode, seed_img, seed_pose, seed_corners, K, p_e):
    cases = [
        ("tx+5", et.perturb(seed_pose, dt=[0.005, 0, 0])),
        ("tx-5", et.perturb(seed_pose, dt=[-0.005, 0, 0])),
        ("yaw+0.5", et.perturb(seed_pose, yaw_deg=0.5)),
        ("yaw-0.5", et.perturb(seed_pose, yaw_deg=-0.5)),
    ]
    rows = []
    ok = True
    for name, p0 in cases:
        r = et.track_once_t12(seed_img, p0, K, p_e, ridge_mode=mode)
        c = et.pose_to_corners(r.get("pose", p0), K)
        e, mean, mx = errors(c, seed_corners)
        passed = bool(r.get("ok")) and mx <= 1.0
        ok = ok and passed
        rows.append({"case": name, "ok": bool(r.get("ok")),
                     "gate_pass": passed, "errors_px": e.tolist(),
                     "mean_px": mean, "max_px": mx,
                     "support": r.get("support"),
                     "coarse_ok": r.get("coarse_ok"),
                     "iterations_total": r.get("iterations_total"),
                     "corners": c.tolist()})
        print(mode, name, "ok", rows[-1]["ok"], "support",
              rows[-1]["support"], "mean", round(mean, 3),
              "max", round(mx, 3), "pass", passed, flush=True)
    return {"mode": mode, "passed": bool(ok), "cases": rows}


def main():
    os.makedirs(OUT, exist_ok=True)
    bi = json.load(open(BAGINFO))
    K = et.K_from(bi)
    seed_img = cv2.imread(IMG, cv2.IMREAD_GRAYSCALE)
    hc = et.human_corners(CLICKS)
    rms0, rv0, tv0 = et.pnp(hc, K)
    seed_pose = (rv0, tv0)
    p_e, tau = et.polarity_from_seed(seed_img, K, seed_pose)
    seed_corners = et.pose_to_corners(seed_pose, K)
    print(f"regression seed f0096 rms={rms0:.4f} p_e={p_e} tau={tau:.3f}",
          flush=True)

    nearest = run_mode("nearest", seed_img, seed_pose, seed_corners, K, p_e)
    chosen = None
    strongest = None
    if nearest["passed"]:
        chosen = "nearest"
    else:
        strongest = run_mode("strongest", seed_img, seed_pose,
                             seed_corners, K, p_e)
        if strongest["passed"]:
            chosen = "strongest"

    result = {
        "seed": {"frame": "f0096", "image": IMG, "clicks": CLICKS,
                 "rms": rms0, "p_e": p_e, "tau": tau},
        "nearest": nearest,
        "strongest": strongest,
        "chosen": chosen,
        "gate_threshold_px": 1.0,
    }
    json.dump(result, open(OUT + "/regression.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5),
                             sharey=True)
    modes = [nearest]
    if strongest is not None:
        modes.append(strongest)
    names = ["TL", "TR", "BR", "BL"]
    for ax, m in zip(axes, modes):
        arr = np.array([c["errors_px"] for c in m["cases"]])
        x = np.arange(len(m["cases"]))
        w = 0.2
        for i in range(4):
            ax.bar(x + (i - 1.5) * w, arr[:, i], w, label=names[i])
        ax.axhline(1.0, color="k", ls="--", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([c["case"] for c in m["cases"]])
        ax.set_title(f"{m['mode']}  {'PASS' if m['passed'] else 'FAIL'}")
        ax.set_ylabel("per-corner px")
        ax.grid(axis="y", alpha=.25)
        ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT + "/regression_gate.png", dpi=150)
    plt.close(fig)
    print("CHOSEN", chosen, flush=True)
    if chosen is None:
        print("STOP both ridge strategies failed regression", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
