#!/usr/bin/env python3
"""T12 self-test: gate, edge-slope, and 294-frame drift on 233735."""
import json
import math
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
BAG = ("/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
       "Stream_20261204_233735_531/recording.mcap")
BAGINFO = BASE + "/data/baginfo/Stream_20261204_233735_531.json"
FRAME0 = BASE + "/data/frames/233735_531/f0000.png"
CLICKS_E = BASE + "/data/frames/233735_531/clicks_E.json"
CLICKS_B = BASE + "/data/frames/233735_531/clicks_B.json"
OUT = BASE + "/work/T12"


def corner_errors(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    e = np.linalg.norm(a - b, axis=1)
    return e, float(np.mean(e)), float(np.max(e))


def main():
    os.makedirs(OUT, exist_ok=True)
    K = et.K_from(json.load(open(BAGINFO)))
    seed_img = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
    hc = et.human_corners(CLICKS_E)
    rms0, rv0, tv0 = et.pnp(hc, K)
    seed_pose = (rv0, tv0)
    p_e, tau = et.polarity_from_seed(seed_img, K, seed_pose)
    seed_corners = et.pose_to_corners(seed_pose, K)
    print(f"seed rms={rms0:.4f} p_e={p_e} tau={tau:.3f}", flush=True)

    # a. perturbation gate
    gate_cases = [
        ("tx+5", et.perturb(seed_pose, dt=[0.005, 0, 0])),
        ("tx-5", et.perturb(seed_pose, dt=[-0.005, 0, 0])),
        ("yaw+0.5", et.perturb(seed_pose, yaw_deg=0.5)),
        ("yaw-0.5", et.perturb(seed_pose, yaw_deg=-0.5)),
    ]
    gate = []
    gate_ok = True
    for name, p0 in gate_cases:
        r = et.track_once_t12(seed_img, p0, K, p_e)
        if r.get("ok"):
            c = et.pose_to_corners(r["pose"], K)
            e, mean, mx = corner_errors(c, seed_corners)
        else:
            c = et.pose_to_corners(r.get("pose", p0), K)
            e, mean, mx = corner_errors(c, seed_corners)
        ok = bool(r.get("ok")) and mx <= 1.0
        gate_ok = gate_ok and ok
        gate.append({
            "case": name, "ok": bool(r.get("ok")), "gate_pass": ok,
            "errors_px": np.asarray(e).tolist(), "mean_px": mean,
            "max_px": mx, "support": r.get("support"),
            "coarse_ok": r.get("coarse_ok"),
            "coarse_iterations": r.get("coarse_iterations"),
            "fine_iterations": r.get("iterations"),
            "iterations_total": r.get("iterations_total"),
            "edges": {k: {"delta": v["delta"], "sigma": v["sigma"]}
                      for k, v in (r.get("edges") or {}).items()},
        })
        print("GATE", gate[-1], flush=True)
    if not gate_ok:
        doc = {"seed_rms": rms0, "p_e": p_e, "tau": tau,
               "gate_pass": False, "gate": gate,
               "stop": "gate a failed"}
        json.dump(doc, open(OUT + "/selftest_t12.json", "w"), indent=2)
        print("STOP gate failed", flush=True)
        return 1

    # b/c. 233735 0..294 with velocity prediction
    frames = et.read_frames(BAG)
    rows = []
    pose = None
    prev_pose = None
    prev2_pose = None
    for idx in range(295):
        fr = frames[idx]
        if idx == 0:
            r = et.track_once_t12(fr["gray"], seed_pose, K, p_e)
            pose = r.get("pose", seed_pose) if r.get("ok") else seed_pose
            # after the seed frame, the next frame can use seed -> frame0
            prev2_pose = seed_pose
            prev_pose = pose
        else:
            r = et.track_once_t12(fr["gray"], pose, K, p_e,
                                  prev_pose=prev_pose,
                                  prev2_pose=prev2_pose)
            if r.get("ok"):
                new_pose = r["pose"]
            else:
                new_pose = pose
            prev2_pose = prev_pose
            prev_pose = pose
            pose = new_pose
        c = et.pose_to_corners(pose, K)
        row = {
            "frame_index": idx, "stamp": fr["stamp"],
            "ok": bool(r.get("ok")), "reason": r.get("reason", ""),
            "support": float(r.get("support", 0.0)),
            "iterations": int(r.get("iterations", 0)),
            "coarse_ok": r.get("coarse_ok"),
            "coarse_iterations": r.get("coarse_iterations"),
            "coarse_support": r.get("coarse_support"),
            "corners": c.tolist(),
            "edges": {k: {"delta": v.get("delta"),
                          "sigma": v.get("sigma"),
                          "support": v.get("support"),
                          "valid_ratio": v.get("valid_ratio"),
                          "downweighted": v.get("downweighted")}
                      for k, v in (r.get("edges") or {}).items()},
        }
        rows.append(row)
        if idx % 50 == 0:
            print(f"frame={idx} ok={row['ok']} sup={row['support']:.3f} "
                  f"coarse={row['coarse_ok']} it={row['iterations']}", flush=True)

    # b. edge slope
    edge_slopes = {}
    edge_curves = {}
    for name in et.EDGE_NAMES:
        xs, ys = [], []
        for r in rows:
            e = (r.get("edges") or {}).get(name)
            if e is None or e.get("delta") is None:
                continue
            xs.append(r["frame_index"])
            ys.append(float(e["delta"]))
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        if len(xs) < 10:
            edge_slopes[name] = None
            edge_curves[name] = {"x": xs.tolist(), "y": ys.tolist()}
            continue
        slope, intercept = np.polyfit(xs, ys, 1)
        edge_slopes[name] = {"slope_px_per_frame": float(slope),
                             "abs_slope": float(abs(slope)),
                             "n": int(len(xs)),
                             "cumulative_drift_px": float(slope * (xs.max() - xs.min()))}
        edge_curves[name] = {"x": xs.tolist(), "y": ys.tolist(),
                             "fit": (slope * xs + intercept).tolist()}
    edge_ok = all(v is not None and v["abs_slope"] < 0.02
                  for v in edge_slopes.values())

    # c. drift at 294 against clicks_B; clicks_B loaded only here
    hc_b = et.human_corners(CLICKS_B)
    if not np.allclose(hc_b[0], hc_b[0]):
        raise SystemExit("bad clicks_B")
    drift_e, drift_mean, drift_max = corner_errors(rows[294]["corners"], hc_b)
    drift_ok = drift_mean <= 2.0
    print(f"slope_ok={edge_ok} drift_mean={drift_mean:.4f} "
          f"drift_max={drift_max:.4f} drift_ok={drift_ok}", flush=True)

    # evidence plots
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    idxs = [r["frame_index"] for r in rows]
    axs[0].plot(idxs, [r["support"] for r in rows], lw=1.2, color="tab:blue")
    axs[0].axhline(0.40, color="tab:red", ls="--", label="loss 0.40")
    axs[0].set_ylabel("support")
    axs[0].grid(alpha=.25)
    axs[0].legend(fontsize=8)
    axs[0].set_title("T12 233735 0..294 support")
    colors = {"top": "tab:red", "right": "tab:green",
              "bottom": "tab:blue", "left": "tab:purple"}
    for name in et.EDGE_NAMES:
        c = edge_curves[name]
        axs[1].plot(c["x"], c["y"], ".", ms=2, color=colors[name],
                    label=f"{name} slope={edge_slopes[name]['slope_px_per_frame'] if edge_slopes[name] else None:.4f}")
    axs[1].set_xlabel("0-based frame")
    axs[1].set_ylabel("delta_e (px)")
    axs[1].grid(alpha=.25)
    axs[1].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT + "/selftest_edges.png", dpi=150)
    plt.close(fig)

    img = cv2.cvtColor(frames[294]["gray"], cv2.COLOR_GRAY2BGR)
    c = np.asarray(rows[294]["corners"], np.float64)
    q = np.vstack([c, c[0]]).astype(np.int32)
    cv2.polylines(img, [q], True, (0, 255, 255), 2, cv2.LINE_AA)
    for i, p in enumerate(c):
        x, y = int(round(p[0])), int(round(p[1]))
        cv2.circle(img, (x, y), 4, (0, 255, 255), -1)
        cv2.putText(img, f"{i}:{drift_e[i]:.2f}", (x + 6, max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
    cv2.putText(img, f"mean={drift_mean:.3f}px max={drift_max:.3f}px",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
                cv2.LINE_AA)
    cv2.putText(img, f"mean={drift_mean:.3f}px max={drift_max:.3f}px",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                cv2.LINE_AA)
    cv2.imwrite(OUT + "/selftest_drift_294.png", img)

    doc = {
        "seed_rms": rms0, "p_e": p_e, "tau": tau,
        "gate_pass": gate_ok, "gate": gate,
        "edge_slopes": edge_slopes, "edge_ok": edge_ok,
        "drift": {"errors_px": drift_e.tolist(),
                  "mean_px": drift_mean, "max_px": drift_max,
                  "frame": 294, "clicks": CLICKS_B},
        "drift_ok": drift_ok,
        "support": {
            "min": float(min(r["support"] for r in rows)),
            "median": float(np.median([r["support"] for r in rows])),
            "n_below_0.40": int(sum(r["support"] < 0.40 for r in rows)),
        },
        "rows_294": [{"frame_index": r["frame_index"], "ok": r["ok"],
                       "support": r["support"], "iterations": r["iterations"],
                       "coarse_ok": r["coarse_ok"],
                       "corners": r["corners"],
                       "edges": r["edges"]} for r in rows],
    }
    doc["all_pass"] = bool(gate_ok and edge_ok and drift_ok)
    json.dump(doc, open(OUT + "/selftest_t12.json", "w"), indent=2)
    print(json.dumps({"gate_pass": gate_ok, "edge_ok": edge_ok,
                      "drift_ok": drift_ok, "all_pass": doc["all_pass"],
                      "edge_slopes": edge_slopes,
                      "drift_mean": drift_mean, "drift_max": drift_max},
                     indent=2), flush=True)
    if not (edge_ok and drift_ok):
        print("STOP self-test b/c failed", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
