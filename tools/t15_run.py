#!/usr/bin/env python3
"""T15 E1: A regression vs T10, B target vs T13b, then report/figures."""
import argparse
import difflib
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et  # noqa: E402
import t12_segment as t12  # noqa: E402

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T15"
REASON_NONE = 0
REASON_NO_BOARD = 4
REASON_OCCLUDED = 6
REASON_DEGENERATE = 9
STATUS_MEASURED = 1
STATUS_INVALID = 3
W_IMG, H_IMG = 960, 720
W, H = 1.050, 0.750
SUPPORT_THR = 0.45
DEPTH_MIN, DEPTH_MAX = 0.8, 2.5
CLOSE_MARGIN = 0.30
CLOSE_FRAC = 0.15
DEPTH_MIN_VALID = 0.10

A = {
    "bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/"
           "Stream_20261204_234019_315/recording.mcap",
    "baginfo": BASE + "/data/baginfo/Stream_20261204_234019_315.json",
    "seed_clicks": BASE + "/data/frames/234019_315/clicks_D.json",
    "val_frame": 96,
    "val_clicks": BASE + "/data/frames/234019_315/clicks_A.json",
    "t10_bag": BASE + "/work/T10/out_bag",
}
B = {
    "bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
           "Stream_20261204_233735_531/recording.mcap",
    "baginfo": BASE + "/data/baginfo/Stream_20261204_233735_531.json",
    "seed_clicks": BASE + "/data/frames/233735_531/clicks_E.json",
    "val_frame": 294,
    "val_clicks": BASE + "/data/frames/233735_531/clicks_B.json",
    "t13b_rows": BASE + "/work/T13b/judge_B.json",
}


def inside_polygon(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and \
                (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def expected_z(u, v, R, t, K):
    n = R[:, 2]
    d = np.array([(u - K[0, 2]) / K[0, 0],
                  (v - K[1, 2]) / K[1, 1], 1.0])
    denom = float(np.dot(n, d))
    if abs(denom) < 1e-9:
        return None
    return float(np.dot(n, t)) / denom


def depth_evidence(corners, pose, depth, K):
    """Exact copy of T10 localizer.depth_evidence (thresholds fixed)."""
    corners_d = np.asarray(corners, np.float64) / 3.0
    xmin = max(0, int(math.floor(corners_d[:, 0].min())))
    xmax = min(depth.shape[1] - 1,
               int(math.ceil(corners_d[:, 0].max())))
    ymin = max(0, int(math.floor(corners_d[:, 1].min())))
    ymax = min(depth.shape[0] - 1,
               int(math.ceil(corners_d[:, 1].max())))
    if xmax <= xmin or ymax <= ymin:
        return 0, 0.0, 0.0, 0
    gx = np.linspace(xmin, xmax, 24)
    gy = np.linspace(ymin, ymax, 24)
    samples = []
    for y in gy:
        for x in gx:
            if inside_polygon(x, y, corners_d):
                samples.append((x, y))
    if not samples:
        return 0, 0.0, 0.0, 0
    if len(samples) > 200:
        idx = np.linspace(0, len(samples) - 1, 200).astype(int)
        samples = [samples[i] for i in idx]
    valid = 0
    close = []
    rvec, tvec = pose
    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))
    t = np.asarray(tvec).reshape(3)
    for xd, yd in samples:
        zi = int(round(yd))
        xi = int(round(xd))
        z = float(depth[zi, xi])
        if not (math.isfinite(z) and DEPTH_MIN < z < DEPTH_MAX):
            continue
        u = (xd + 0.5) * 3.0 - 0.5
        v = (yd + 0.5) * 3.0 - 0.5
        zexp = expected_z(u, v, R, t, K)
        if zexp is None:
            continue
        valid += 1
        if z < zexp - CLOSE_MARGIN:
            close.append(z - zexp)
    ratio = valid / 200.0
    f_close = len(close) / float(valid) if valid else 0.0
    dz = float(np.median(close)) if close else 0.0
    if ratio < DEPTH_MIN_VALID:
        ev = 0
    elif f_close > CLOSE_FRAC:
        ev = 3
    else:
        ev = 2
    return ev, dz, ratio, valid


def out40(corners):
    c = np.asarray(corners, np.float64)
    over = np.maximum.reduce([
        -c[:, 0], c[:, 0] - (W_IMG - 1), -c[:, 1], c[:, 1] - (H_IMG - 1)])
    return over > 40.0


def edges_of(r):
    return {et.EDGE_NAMES[int(name)]: {
        "delta": v.get("delta"), "sigma": v.get("sigma"),
        "support": v.get("support"), "valid_ratio": v.get("valid_ratio"),
        "n": v.get("n")} for name, v in (r.get("edges") or {}).items()}


def meta_of(r):
    ci = r.get("cost_init")
    cf = r.get("cost_final")
    drop = None
    if ci is not None and cf is not None and np.isfinite(ci) and np.isfinite(cf):
        drop = float(ci - cf)
    return {"iterations": int(r.get("iterations", 0)),
            "accepted": int(r.get("accepted", 0)),
            "cost_init": None if ci is None or not np.isfinite(ci) else float(ci),
            "cost_final": None if cf is None or not np.isfinite(cf) else float(cf),
            "cost_drop": drop,
            "exit_reason": r.get("exit_reason")}


def read_t10_bag(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from hoop_interfaces.msg import HoopObservation, HoopState
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
            rosbag2_py.ConverterOptions("cdr", "cdr"))
    obs, st = {}, {}
    while rd.has_next():
        t, d, _ = rd.read_next()
        if t == "/hoop/observation":
            m = deserialize_message(d, HoopObservation)
            obs[m.frame_index] = m
        elif t == "/hoop/estimate":
            m = deserialize_message(d, HoopState)
            st[m.frame_index] = m
    return obs, st


def compare_t10(rows):
    obs, st = read_t10_bag(A["t10_bag"])
    status_mis, reason_mis, ev_mis = [], [], []
    sup_diff, corners = [], []
    for r in rows:
        f = r["frame_index"]
        if f not in obs or f not in st:
            status_mis.append({"frame": f, "issue": "missing in T10 bag"})
            continue
        o, s = obs[f], st[f]
        if int(s.status) != r["status"]:
            status_mis.append({"frame": f,
                               "t10": int(s.status), "e1": r["status"]})
        if int(s.reason) != r["state_reason"]:
            reason_mis.append({"frame": f,
                               "t10": int(s.reason),
                               "e1": r["state_reason"]})
        if int(o.depth_evidence) != r["depth_evidence"]:
            ev_mis.append({"frame": f,
                           "t10": int(o.depth_evidence),
                           "e1": r["depth_evidence"]})
        sup_diff.append(abs(float(o.support) - r["support"]))
        c_t10 = np.asarray(o.board_corners, float).reshape(4, 2)
        cd = np.abs(np.asarray(r["corners"]) - c_t10)
        corners.append({"frame": f, "mean_max_abs_px": float(cd.mean()),
                        "max_abs_px": float(cd.max())})
    worst = max(corners, key=lambda x: x["max_abs_px"]) if corners else None
    t10_val = None
    if A["val_frame"] in obs:
        o = obs[A["val_frame"]]
        c_t10 = np.asarray(o.board_corners, float).reshape(4, 2)
        vh = et.human_corners(A["val_clicks"])
        e = np.linalg.norm(c_t10 - vh, axis=1)
        t10_val = {"frame": A["val_frame"], "mean_px": float(e.mean()),
                   "max_px": float(e.max()), "errors_px": e.tolist()}
    t10_counts = {"MEASURED": sum(
        1 for s in st.values() if int(s.status) == 1),
        "INVALID": sum(1 for s in st.values() if int(s.status) != 1)}
    return {"frames_t10": len(obs),
            "status_counts_t10": t10_counts,
            "status_mismatch": status_mis,
            "reason_mismatch": reason_mis,
            "depth_evidence_mismatch": ev_mis,
            "support_diff_mean": float(np.mean(sup_diff)) if sup_diff else None,
            "support_diff_max": float(np.max(sup_diff)) if sup_diff else None,
            "corner_diff_mean_of_max_px": float(np.mean(
                [c["max_abs_px"] for c in corners])) if corners else None,
            "corner_diff_worst": worst,
            "t10_val_f96": t10_val}


def run_A():
    frames, depth, _ = t12.read_bag(A["bag"], need_depth=True)
    K = et.K_from(json.load(open(A["baginfo"])))
    hc = et.human_corners(A["seed_clicks"])
    rms0, rvec0, tvec0 = et.pnp(hc, K)
    pose = (rvec0, tvec0)
    p_e, tau = et.polarity_from_seed(frames[0]["gray"], K, pose)
    print(f"A seed pnp={rms0:.4f} p_e={p_e} tau={tau:.2f} frames={len(frames)}")
    rows = []
    low = 0
    last_area = None
    last_corners = None
    for fr in frames:
        idx = fr["index"]
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0)
        track_ok = bool(r.get("ok"))
        support = float(r.get("support", 0.0))
        rms = float(r.get("rms", 0.0)) if track_ok else 0.0
        if track_ok:
            pose = r["pose"]
            corners = et.pose_to_corners(pose, K)
        else:
            corners = last_corners if last_corners is not None \
                else et.pose_to_corners(pose, K)
        corners = np.asarray(corners, np.float64)
        last_corners = corners
        low = low + 1 if support < SUPPORT_THR else 0
        x_out = bool(np.any(corners[:, 0] < 0) or
                     np.any(corners[:, 0] > W_IMG - 1) or
                     np.any(corners[:, 1] < 0) or
                     np.any(corners[:, 1] > H_IMG - 1))
        area = abs(float(cv2.contourArea(corners.astype(np.float32))))
        area_jump = (last_area is not None and last_area > 1.0 and
                     abs(area - last_area) / last_area > 0.50)
        last_area = area
        dep = depth.get(fr["stamp"])
        ev, dz, ratio, nvalid = depth_evidence(corners, pose, dep, K) \
            if dep is not None else (0, 0.0, 0.0, 0)
        status, reason = STATUS_MEASURED, REASON_NONE
        if not track_ok:
            status, reason = STATUS_INVALID, REASON_NO_BOARD
        elif low >= 2:
            status, reason = STATUS_INVALID, REASON_NO_BOARD
        elif x_out or area_jump:
            status, reason = STATUS_INVALID, REASON_DEGENERATE
        if ev == 3:
            status, reason = STATUS_INVALID, REASON_OCCLUDED
        row = {"frame_index": idx, "stamp": fr["stamp_text"],
               "ok": track_ok, "reason": r.get("reason", ""),
               "support": support, "rms": rms,
               "corners": corners.tolist(),
               "pose": [np.asarray(pose[0]).tolist(),
                        np.asarray(pose[1]).tolist()],
               "edges": edges_of(r),
               "visible_ratio": float(t12.visible_ratio(corners)),
               "depth_evidence": ev, "depth_dz": float(dz),
               "depth_valid_ratio": float(ratio), "depth_nvalid": nvalid,
               "status": status, "state_reason": reason,
               "low_run": low, "x_out": x_out, "area_jump": area_jump,
               "area": area}
        row.update(meta_of(r))
        rows.append(row)
    # validation
    val = None
    if A["val_frame"] in [r["frame_index"] for r in rows]:
        row = rows[A["val_frame"]]
        vh = et.human_corners(A["val_clicks"])
        e = np.linalg.norm(np.asarray(row["corners"]) - vh, axis=1)
        val = {"frame": A["val_frame"], "mean_px": float(e.mean()),
               "max_px": float(e.max()), "errors_px": e.tolist(),
               "pass": bool(float(e.mean()) <= 2.0)}
    counts = {"MEASURED": 0, "INVALID": 0,
              "reason": {str(REASON_NONE): 0, str(REASON_NO_BOARD): 0,
                         str(REASON_OCCLUDED): 0, str(REASON_DEGENERATE): 0}}
    for r in rows:
        counts["MEASURED" if r["status"] == 1 else "INVALID"] += 1
        counts["reason"][str(r["state_reason"])] += 1
    invalid_frames = [(r["frame_index"], r["state_reason"]) for r in rows
                      if r["status"] != 1]
    # T10 comparison
    comp = compare_t10(rows)
    mism = comp["status_mismatch"] + comp["reason_mismatch"] + \
        comp["depth_evidence_mismatch"]
    pass_a = (len(rows) == 194 and counts["MEASURED"] == 190 and
              counts["INVALID"] == 4 and
              invalid_frames == [(108, 6), (109, 6), (110, 6), (111, 6)] and
              val is not None and val["pass"] and
              all(r["ok"] for r in rows))
    doc = {"segment": "A", "seed": {"frame": 0, "clicks": A["seed_clicks"],
                                   "pnp_rms": rms0, "p_e": p_e, "tau": tau},
           "rows": rows, "validation": val, "counts": counts,
           "invalid_frames": invalid_frames, "t10_comparison": comp,
           "pass": bool(pass_a)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(doc, open(f"{OUT}/seg_A.json", "w"), indent=1)
    print("A pass:", pass_a, "counts:", counts, "invalid:",
          invalid_frames, "val:", val and round(val["mean_px"], 4))
    print("A vs T10 status/reason/ev mismatches:", len(mism),
          "support diff mean/max:", comp["support_diff_mean"],
          comp["support_diff_max"],
          "corner mean(max):", comp["corner_diff_mean_of_max_px"],
          "worst:", comp["corner_diff_worst"])
    return pass_a


def run_B():
    frames, depth, _ = t12.read_bag(B["bag"], need_depth=True)
    K = et.K_from(json.load(open(B["baginfo"])))
    hc = et.human_corners(B["seed_clicks"])
    rms0, rvec0, tvec0 = et.pnp(hc, K)
    pose = (rvec0, tvec0)
    p_e, tau = et.polarity_from_seed(frames[0]["gray"], K, pose)
    print(f"B seed pnp={rms0:.4f} p_e={p_e} tau={tau:.2f} frames={len(frames)}")
    rows = []
    out_run = np.zeros(4, int)
    stop = None
    last_corners = None
    for idx in range(min(300, len(frames))):
        fr = frames[idx]
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0)
        ok = bool(r.get("ok"))
        support = float(r.get("support", 0.0))
        rms = float(r.get("rms", 0.0)) if ok else 0.0
        if ok:
            pose = r["pose"]
            corners = et.pose_to_corners(pose, K)
        else:
            corners = last_corners if last_corners is not None \
                else et.pose_to_corners(pose, K)
        corners = np.asarray(corners, np.float64)
        last_corners = corners
        o40 = out40(corners)
        out_run = np.where(o40, out_run + 1, 0)
        row = {"frame_index": idx, "stamp": fr["stamp_text"],
               "ok": ok, "reason": r.get("reason", ""),
               "support": support, "rms": rms, "n_valid": r.get("n_valid"),
               "corners": corners.tolist(),
               "pose": [np.asarray(pose[0]).tolist(),
                        np.asarray(pose[1]).tolist()],
               "edges": edges_of(r), "out40": o40.tolist()}
        row.update(meta_of(r))
        rows.append(row)
        if idx % 50 == 0:
            print(f"B f{idx} ok={ok} sup={support:.3f} it={row['iterations']} "
                  f"acc={row['accepted']} drop={row['cost_drop']} "
                  f"exit={row['exit_reason']}", flush=True)
        if out_run.max() >= 5:
            stop = {"kind": "out40", "frame": idx,
                    "run": out_run.tolist()}
            break
    val = None
    if B["val_frame"] in [r["frame_index"] for r in rows]:
        row = rows[B["val_frame"]]
        vh = et.human_corners(B["val_clicks"])
        e = np.linalg.norm(np.asarray(row["corners"]) - vh, axis=1)
        val = {"frame": B["val_frame"], "mean_px": float(e.mean()),
               "max_px": float(e.max()), "errors_px": e.tolist(),
               "pass": bool(float(e.mean()) <= 2.0)}
    else:
        val = {"frame": B["val_frame"], "pass": False,
               "reason": "frame not reached"}
    doc = {"segment": "B", "seed": {"frame": 0, "clicks": B["seed_clicks"],
                                   "pnp_rms": rms0, "p_e": p_e, "tau": tau},
           "rows": rows, "stop": stop, "validation": val}
    os.makedirs(OUT, exist_ok=True)
    json.dump(doc, open(f"{OUT}/seg_B.json", "w"), indent=1)
    print("B frames:", len(rows), "stop:", stop, "val:",
          val and (round(val["mean_px"], 4), round(val["max_px"], 4)))
    return doc


def plot_B(doc_b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e0 = json.load(open(B["t13b_rows"]))
    e0rows = {r["frame_index"]: r for r in e0["rows"]}
    e1rows = {r["frame_index"]: r for r in doc_b["rows"]}
    # support
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    xs0 = [r["frame_index"] for r in e0["rows"]]
    ys0 = [r["support"] for r in e0["rows"]]
    xs1 = [r["frame_index"] for r in doc_b["rows"]]
    ys1 = [r["support"] for r in doc_b["rows"]]
    ax.plot(xs0, ys0, color="#1f77b4", lw=1.1, alpha=0.8, label="E0 (T13b)")
    ax.plot(xs1, ys1, color="#d62728", lw=1.1, alpha=0.9, label="E1")
    ax.axhline(0.40, color="#555555", ls="--", lw=0.8, label="0.40")
    ax.axhline(0.45, color="#999999", ls=":", lw=0.8, label="0.45")
    for f in (79, 150, 225, 294):
        ax.axvline(f, color="#bbbbbb", lw=0.7, ls="-.")
    ax.set_xlabel("frame_index")
    ax.set_ylabel("support")
    ax.set_title("B 233735_531: support E0 vs E1")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/support_B_E0_E1.png")
    plt.close(fig)
    # corners u/v
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), dpi=120, sharex=True)
    names = ["TL", "TR", "BR", "BL"]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    c0 = {f: np.asarray(e0rows[f]["corners"], float)
          for f in e0rows}
    c1 = {f: np.asarray(e1rows[f]["corners"], float)
          for f in e1rows}
    for k in range(4):
        xs = sorted(c0)
        axes[0].plot(xs, [c0[f][k, 0] for f in xs], ls="--", color=cols[k],
                     lw=0.9, alpha=0.75)
        axes[1].plot(xs, [c0[f][k, 1] for f in xs], ls="--", color=cols[k],
                     lw=0.9, alpha=0.75)
        xs = sorted(c1)
        axes[0].plot(xs, [c1[f][k, 0] for f in xs], ls="-", color=cols[k],
                     lw=1.0, label=f"{names[k]} E1")
        axes[1].plot(xs, [c1[f][k, 1] for f in xs], ls="-", color=cols[k],
                     lw=1.0)
    for ax in axes:
        for f in (79, 150, 225, 294):
            ax.axvline(f, color="#bbbbbb", lw=0.6, ls="-.")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="best", ncol=4, fontsize=7)
    axes[0].set_ylabel("corner u (px)")
    axes[1].set_ylabel("corner v (px)")
    axes[1].set_xlabel("frame_index")
    axes[0].set_title("B corners time series: E0 dashed (T13b) vs E1 solid")
    fig.tight_layout()
    fig.savefig(f"{OUT}/corners_B_E0_E1.png")
    plt.close(fig)


def dist(values):
    vals, cnts = np.unique(np.asarray(values, int), return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def write_report():
    os.makedirs(OUT, exist_ok=True)
    diff = "".join(difflib.unified_diff(
        open(BASE + "/tools/t9_tracker_E0_baseline.py").readlines(),
        open(BASE + "/tools/t9_tracker.py").readlines(),
        fromfile="tools/t9_tracker_E0_baseline.py",
        tofile="tools/t9_tracker.py", n=3))
    a = json.load(open(f"{OUT}/seg_A.json"))
    L = ["# T15 E1：修正高斯牛顿迭代退出 + A 回归 + B 目标", ""]
    L += ["## 1. 改动 diff（仅迭代退出与逐帧元数据字段）", "", "```diff",
          diff.rstrip(), "```", ""]
    L += ["## 2. A 段回归（对照 work/T10/out_bag）", ""]
    L += [f"- 种子：`{A['seed_clicks']}` @ f0000；PnP RMS "
          f"{a['seed']['pnp_rms']:.4f} px；p_e={a['seed']['p_e']}；"
          f"tau={a['seed']['tau']:.2f}。"]
    L += [f"- 帧数 0–193（194 帧）；track_ok 全真："
          f"{all(r['ok'] for r in a['rows'])}。"]
    c = a["counts"]
    L += [f"- 状态统计：MEASURED {c['MEASURED']}、INVALID {c['INVALID']}；"
          f"INVALID 帧：{a['invalid_frames']}（全部为 108–111 OCCLUDED）。"
          if all(r == (108 + i, 6) for i, r in enumerate(a["invalid_frames"]))
          else f"- 状态统计：MEASURED {c['MEASURED']}、INVALID {c['INVALID']}；"
          f"INVALID 帧：{a['invalid_frames']}。"]
    v = a["validation"]
    L += [f"- f0096 对 clicks_A：mean {v['mean_px']:.3f} px、"
          f"max {v['max_px']:.3f} px（逐角 "
          + "/".join(f"{x:.2f}" for x in v["errors_px"]) + "）；"
          f"判定 {'PASS' if v['pass'] else 'FAIL'}（阈值 2.0）。"]
    t10 = a["t10_comparison"] if "status_mismatch" in a["t10_comparison"] \
        else compare_t10(a["rows"])
    L += [f"- 与 T10 out_bag 对照：T10 帧数 {t10['frames_t10']}；"
          f"status 不一致 {len(t10['status_mismatch'])} 帧、"
          f"reason 不一致 {len(t10['reason_mismatch'])} 帧、"
          f"depth_evidence 不一致 {len(t10['depth_evidence_mismatch'])} 帧；"
          f"support 数值差 mean {t10['support_diff_mean']:.4f} / "
          f"max {t10['support_diff_max']:.4f}；"
          f"四角与 T10 的平均(逐帧最大绝对差) "
          f"{t10['corner_diff_mean_of_max_px']:.3f} px，最大 "
          f"{t10['corner_diff_worst']['max_abs_px']:.3f} px @ f"
          f"{t10['corner_diff_worst']['frame']}。"]
    if t10.get("t10_val_f96"):
        tv = t10["t10_val_f96"]
        L += [f"- 对照：T10 原版 f0096 mean {tv['mean_px']:.3f} px、"
              f"max {tv['max_px']:.3f} px。"]
    if t10["status_mismatch"] or t10["reason_mismatch"] or \
            t10["depth_evidence_mismatch"]:
        L += ["", "| 对照不一致帧 |", "|---|",
              "| " + json.dumps(
                  t10["status_mismatch"] + t10["reason_mismatch"] +
                  t10["depth_evidence_mismatch"],
                  ensure_ascii=False) + " |"]
    it_a = dist([r["iterations"] for r in a["rows"]])
    ac_a = dist([r["accepted"] for r in a["rows"]])
    L += [f"- E1 迭代分布：{it_a}；accepted 分布：{ac_a}。"]
    L += [f"- **A 段判定：{'通过，继续 B' if a['pass'] else '退化/未通过，按约定停止，不跑 B'}。**", ""]
    if not a["pass"]:
        L += ["## 3. 结论", "",
              "**A 段回归未通过，按硬性约束立即停止，未运行 B、未调参。**", ""]
        open(f"{OUT}/E1_report.md", "w").write("\n".join(L) + "\n")
        println("A failed; B skipped")
        return
    b = json.load(open(f"{OUT}/seg_B.json"))
    e0 = json.load(open(B["t13b_rows"]))
    e0rows = {r["frame_index"]: r for r in e0["rows"]}
    b1rows = {r["frame_index"]: r for r in b["rows"]}
    L += ["## 3. B 段（与 T13b 同条件：停用 support 停机，仅 out40 保护）", ""]
    L += [f"- 种子：`{B['seed_clicks']}` @ f0000；PnP RMS "
          f"{b['seed']['pnp_rms']:.4f} px；p_e={b['seed']['p_e']}；"
          f"tau={b['seed']['tau']:.2f}。"]
    L += [f"- 跑到第 **{b['rows'][-1]['frame_index']} 帧**"
          f"（共 {len(b['rows'])} 行）；out40 停机："
          f"{b['stop'] if b['stop'] else '未触发'}。"]
    it_b = dist([r["iterations"] for r in b["rows"]])
    ac_b = dist([r["accepted"] for r in b["rows"]])
    ex_b = dist_exit(b["rows"])
    L += [f"- iterations 分布：{it_b}；accepted 分布：{ac_b}；"
          f"exit_reason 分布：{ex_b}。"]
    L += [f"- iterations 均值 {np.mean([r['iterations'] for r in b['rows']]):.2f}、"
          f"中位 {np.median([r['iterations'] for r in b['rows']]):.2f}；"
          f"accepted 均值 {np.mean([r['accepted'] for r in b['rows']]):.2f}。"]
    drops = [r["cost_drop"] for r in b["rows"] if r["cost_drop"] is not None]
    L += [f"- 每帧代价下降（cost_init−cost_final）：{len(drops)} 帧有效；"
          f"均值 {np.mean(drops):.4f}、中位 {np.median(drops):.4f}、"
          f"最大 {np.max(drops):.4f}；>1e-4 的帧 "
          f"{sum(1 for x in drops if x > 1e-4)}/{len(drops)}；"
          f"逐帧值见 seg_B.json 的 cost_init/cost_final/cost_drop。"]
    # E0 iterations dist
    it_e0 = dist([int(r["iterations"]) for r in e0["rows"]])
    L += [f"- E0（T13b）iterations 分布：{it_e0}（几乎全为 2）。"]
    L += ["", "### 3.1 f294 校验", ""]
    v2 = b["validation"]
    if v2.get("mean_px") is not None:
        L += [f"- f294 对 clicks_B：mean **{v2['mean_px']:.3f} px**、"
              f"max {v2['max_px']:.3f} px（逐角 "
              + "/".join(f"{x:.2f}" for x in v2["errors_px"]) + "）；"
              f"判定 {'PASS' if v2['pass'] else 'FAIL'}（阈值 2.0）。"]
    else:
        L += [f"- f294 未到达：{v2.get('reason')}。"]
    row294 = b1rows.get(294)
    if row294:
        L += ["", "| 角 | 跟踪 u,v | 人工 u,v | 误差 px |", "|---|---|---|---:|"]
        vh = et.human_corners(B["val_clicks"])
        for k, nm in enumerate(["TL", "TR", "BR", "BL"]):
            c = row294["corners"][k]
            L.append(f"| {nm} | ({c[0]:.1f}, {c[1]:.1f}) | "
                     f"({vh[k][0]:.1f}, {vh[k][1]:.1f}) | "
                     f"{v2['errors_px'][k]:.2f} |")
        L.append(f"\n- f294 位姿：rvec={np.round(row294['pose'][0], 4).tolist()}，"
                 f"tvec={np.round(row294['pose'][1], 4).tolist()}。")
    e0c = np.asarray(e0rows[294]["corners"], float)
    if v2.get("mean_px") is not None:
        e0val = np.linalg.norm(
            e0c - et.human_corners(B["val_clicks"]), axis=1)
        e0_mean, e0_max = float(e0val.mean()), float(e0val.max())
    else:
        e0_mean, e0_max = 147.22, 201.01
    L += ["", "### 3.2 E0（T13b）vs E1 对照", "", 
          "| 指标 | E0（T13b，原版） | E1 |", "|---|---:|---:|"]
    L.append(f"| 跟踪行数 | {len(e0['rows'])} | {len(b['rows'])} |")
    L.append(f"| f294 mean px | {e0_mean:.2f} | "
             f"{v2.get('mean_px', float('nan')):.2f} |")
    L.append(f"| f294 max px | {e0_max:.2f} | "
             f"{v2.get('max_px', float('nan')):.2f} |")
    e0_its = [int(r["iterations"]) for r in e0["rows"]]
    L.append(f"| iterations 均值/中位 | "
             f"{np.mean(e0_its):.2f}/{np.median(e0_its):.2f} | "
             f"{np.mean([r['iterations'] for r in b['rows']]):.2f}/"
             f"{np.median([r['iterations'] for r in b['rows']]):.2f} |")
    for f in (79, 150, 225, 294):
        s0 = e0rows[f]["support"] if f in e0rows else float("nan")
        s1 = b1rows[f]["support"] if f in b1rows else float("nan")
        L.append(f"| support @f{f} | {s0:.3f} | {s1:.3f} |")
    L.append(f"| support<0.40 帧数 | "
             f"{sum(1 for r in e0['rows'] if r['support'] < 0.40)} | "
             f"{sum(1 for r in b['rows'] if r['support'] < 0.40)} |")
    L += ["", "| 帧 | iterations | accepted | cost_init | cost_final | "
          "cost_drop | exit_reason | support |", 
          "|---:|---:|---:|---:|---:|---:|---|---:|"]
    for f in (0, 79, 150, 225, 294):
        r = b1rows.get(f)
        if not r:
            continue
        L.append(f"| {f} | {r['iterations']} | {r['accepted']} | "
                 f"{r['cost_init'] if r['cost_init'] is None else round(r['cost_init'], 4)} | "
                 f"{r['cost_final'] if r['cost_final'] is None else round(r['cost_final'], 4)} | "
                 f"{r['cost_drop'] if r['cost_drop'] is None else round(r['cost_drop'], 4)} | "
                 f"{r['exit_reason']} | {r['support']:.3f} |")
    L += ["（每帧完整值见 seg_B.json 的 iterations/accepted/cost_init/"
          "cost_final/cost_drop/exit_reason。）", ""]
    L += ["### 3.3 图", "",
          f"- support 曲线（E0 vs E1）：`{OUT}/support_B_E0_E1.png`",
          f"- 四角时序（E0 虚线 vs E1 实线）：`{OUT}/corners_B_E0_E1.png`", ""]
    # conclusion
    it_real = np.mean([r["iterations"] for r in b["rows"]]) > 2.05 and \
        any(r["iterations"] > 2 for r in b["rows"])
    a_ok = a["pass"]
    b_ok = v2.get("pass", False)
    L += ["## 4. 结论", "",
          f"**E1 {'让跟踪器真正迭代了' if it_real else '没有显示真正迭代'}；"
          f"B 段 f294 {'改善到 ≤2 px' if b_ok else '未达标'}"
          f"（{e0_mean:.2f}→{v2.get('mean_px', float('nan')):.2f} px）；"
          f"A 段{'按判据无退化' if a_ok else '退化'}。**", ""]
    open(f"{OUT}/E1_report.md", "w").write("\n".join(L) + "\n")
    print("wrote report")


def dist_exit(rows):
    vals, cnts = np.unique([str(r["exit_reason"]) for r in rows],
                           return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, cnts)}


def println(msg):
    print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--do", choices=["A", "B", "report"], required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.do == "A":
        ok = run_A()
        if not ok:
            write_report()
        return 0
    if args.do == "B":
        a = json.load(open(f"{OUT}/seg_A.json"))
        if not a["pass"]:
            print("A did not pass; refusing to run B")
            return 2
        run_B()
        return 0
    if args.do == "report":
        a = json.load(open(f"{OUT}/seg_A.json"))
        write_report()
        if a["pass"] and os.path.exists(f"{OUT}/seg_B.json"):
            plot_B(json.load(open(f"{OUT}/seg_B.json")))
        return 0


if __name__ == "__main__":
    sys.exit(main())
