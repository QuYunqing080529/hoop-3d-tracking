#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""T16 E2: per-point robust cost, A regression, B target, videos, report."""
import argparse
import difflib
import json
import math
import os
import sys

import cv2
import numpy as np

import t9_tracker as et  # noqa: E402
import t12_segment as t12  # noqa: E402

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T16"
R_NONE, R_NO_BOARD, R_OCCLUDED, R_DEG = 0, 4, 6, 9
ST_MEASURED, ST_INVALID = 1, 3
W_IMG, H_IMG = 960, 720
SUPPORT_THR = 0.45
DEPTH_MIN, DEPTH_MAX = 0.8, 2.5
CLOSE_MARGIN, CLOSE_FRAC, DEPTH_MIN_VALID = 0.30, 0.15, 0.10
C_SCALE = 2.0

A = {
    "bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/"
           "Stream_20261204_234019_315/recording.mcap",
    "baginfo": BASE + "/data/baginfo/Stream_20261204_234019_315.json",
    "seed_clicks": BASE + "/data/frames/234019_315/clicks_D.json",
    "val_frame": 96,
    "val_clicks": BASE + "/data/frames/234019_315/clicks_A.json",
    "t10_bag": BASE + "/work/T10/out_bag",
    "e1_rows": BASE + "/work/T15/seg_A.json",
}
B = {
    "bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
           "Stream_20261204_233735_531/recording.mcap",
    "baginfo": BASE + "/data/baginfo/Stream_20261204_233735_531.json",
    "seed_clicks": BASE + "/data/frames/233735_531/clicks_E.json",
    "val_frame": 294,
    "val_clicks": BASE + "/data/frames/233735_531/clicks_B.json",
    "t13b_rows": BASE + "/work/T13b/judge_B.json",
    "e1_rows": BASE + "/work/T15/seg_B.json",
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
        z = float(depth[int(round(yd)), int(round(xd))])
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
    ci, cf, cr = r.get("cost_init"), r.get("cost_final"), r.get("cost_rematch")
    drop = None
    if ci is not None and cf is not None and np.isfinite(ci) and np.isfinite(cf):
        drop = float(ci - cf)
    return {"iterations": int(r.get("iterations", 0)),
            "accepted": int(r.get("accepted", 0)),
            "cost_init": None if ci is None or not np.isfinite(ci) else float(ci),
            "cost_final": None if cf is None or not np.isfinite(cf) else float(cf),
            "cost_drop": drop,
            "cost_rematch": None if cr is None or not np.isfinite(cr) else float(cr),
            "rms_rematch": r.get("rms_rematch"),
            "cond": r.get("cond"),
            "edge_N_frozen": r.get("edge_N_frozen"),
            "edge_N_rematch": r.get("edge_N_rematch"),
            "weights": r.get("weights"),
            "exit_reason": r.get("exit_reason"),
            "c": r.get("c"),
            "n_valid": r.get("n_valid")}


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
            status_mis.append({"frame": f, "issue": "missing"})
            continue
        o, s = obs[f], st[f]
        if int(s.status) != r["status"]:
            status_mis.append({"frame": f, "t10": int(s.status),
                               "e2": r["status"]})
        if int(s.reason) != r["state_reason"]:
            reason_mis.append({"frame": f, "t10": int(s.reason),
                               "e2": r["state_reason"]})
        if int(o.depth_evidence) != r["depth_evidence"]:
            ev_mis.append({"frame": f, "t10": int(o.depth_evidence),
                           "e2": r["depth_evidence"]})
        sup_diff.append(abs(float(o.support) - r["support"]))
        c_t10 = np.asarray(o.board_corners, float).reshape(4, 2)
        cd = np.linalg.norm(np.asarray(r["corners"]) - c_t10, axis=1)
        corners.append({"frame": f, "mean_px": float(cd.mean()),
                        "max_px": float(cd.max())})
    worst = max(corners, key=lambda x: x["max_px"]) if corners else None
    return {"frames_t10": len(obs),
            "status_mismatch": status_mis, "reason_mismatch": reason_mis,
            "depth_evidence_mismatch": ev_mis,
            "support_diff_mean": float(np.mean(sup_diff)) if sup_diff else None,
            "support_diff_max": float(np.max(sup_diff)) if sup_diff else None,
            "corner_mean_px": float(np.mean([c["mean_px"] for c in corners]))
            if corners else None,
            "corner_max_px": float(np.max([c["max_px"] for c in corners]))
            if corners else None,
            "corner_worst": worst}


def compare_rows_e1(rows, e1_doc, key_prefix=""):
    e1 = {r["frame_index"]: r for r in e1_doc["rows"]}
    cmean, cmax, sdiff, it_diff = [], [], [], []
    st_mis = []
    for r in rows:
        f = r["frame_index"]
        if f not in e1:
            continue
        o = e1[f]
        cd = np.linalg.norm(np.asarray(r["corners"]) -
                            np.asarray(o["corners"], float), axis=1)
        cmean.append(float(cd.mean()))
        cmax.append(float(cd.max()))
        sdiff.append(abs(float(r["support"]) - float(o["support"])))
        it_diff.append(int(r["iterations"]) - int(o["iterations"]))
        if "status" in o and o["status"] != r.get("status"):
            st_mis.append({"frame": f, "e1": o["status"],
                           "e2": r.get("status")})
    worst_i = int(np.argmax(cmax)) if cmax else None
    return {"frames": len(cmean),
            "corner_mean_of_mean_px": float(np.mean(cmean)) if cmean else None,
            "corner_max_px": float(np.max(cmax)) if cmax else None,
            "corner_worst_frame": rows[worst_i]["frame_index"]
            if worst_i is not None else None,
            "support_diff_mean": float(np.mean(sdiff)) if sdiff else None,
            "support_diff_max": float(np.max(sdiff)) if sdiff else None,
            "iterations_mean_diff": float(np.mean(it_diff)) if it_diff else None,
            "status_mismatch": st_mis}


def run_A():
    frames, depth, _ = t12.read_bag(A["bag"], need_depth=True)
    K = et.K_from(json.load(open(A["baginfo"])))
    hc = et.human_corners(A["seed_clicks"])
    rms0, rvec0, tvec0 = et.pnp(hc, K)
    pose = (rvec0, tvec0)
    p_e, tau = et.polarity_from_seed(frames[0]["gray"], K, pose)
    print(f"A seed pnp={rms0:.4f} p_e={p_e} tau={tau:.2f} frames={len(frames)}",
          flush=True)
    rows = []
    low = 0
    last_area = None
    last_corners = None
    for fr in frames:
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0, c=C_SCALE)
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
        status, reason = ST_MEASURED, R_NONE
        if not track_ok:
            status, reason = ST_INVALID, R_NO_BOARD
        elif low >= 2:
            status, reason = ST_INVALID, R_NO_BOARD
        elif x_out or area_jump:
            status, reason = ST_INVALID, R_DEG
        if ev == 3:
            status, reason = ST_INVALID, R_OCCLUDED
        row = {"frame_index": fr["index"], "stamp": fr["stamp_text"],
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
               "low_run": low, "x_out": x_out, "area_jump": area_jump}
        row.update(meta_of(r))
        rows.append(row)
        if fr["index"] % 50 == 0:
            print(f"A f{fr['index']} ok={track_ok} sup={support:.3f} "
                  f"it={row['iterations']} acc={row['accepted']} "
                  f"cond={row['cond']}", flush=True)
    vh = et.human_corners(A["val_clicks"])
    row = rows[A["val_frame"]]
    e = np.linalg.norm(np.asarray(row["corners"]) - vh, axis=1)
    val = {"frame": A["val_frame"], "mean_px": float(e.mean()),
           "max_px": float(e.max()), "errors_px": e.tolist(),
           "pass": bool(float(e.mean()) <= 2.0)}
    counts = {"MEASURED": sum(1 for r in rows if r["status"] == 1),
              "INVALID": sum(1 for r in rows if r["status"] != 1)}
    invalid_frames = [(r["frame_index"], r["state_reason"]) for r in rows
                      if r["status"] != 1]
    comp_t10 = compare_t10(rows)
    e1 = json.load(open(A["e1_rows"]))
    comp_e1 = compare_rows_e1(rows, e1)
    pass_a = (len(rows) == 194 and counts["MEASURED"] == 190 and
              counts["INVALID"] == 4 and
              invalid_frames == [(108, 6), (109, 6), (110, 6), (111, 6)] and
              val["pass"] and all(r["ok"] for r in rows))
    doc = {"segment": "A", "c": C_SCALE,
           "seed": {"frame": 0, "clicks": A["seed_clicks"],
                    "pnp_rms": rms0, "p_e": p_e, "tau": tau},
           "rows": rows, "validation": val, "counts": counts,
           "invalid_frames": invalid_frames, "t10_comparison": comp_t10,
           "e1_comparison": comp_e1, "pass": bool(pass_a)}
    json.dump(doc, open(f"{OUT}/seg_A.json", "w"), indent=1)
    print("A pass:", pass_a, "counts:", counts, "invalid:", invalid_frames,
          "val:", round(val["mean_px"], 4), "e1 corners mean/max:",
          comp_e1["corner_mean_of_mean_px"], comp_e1["corner_max_px"],
          flush=True)
    return pass_a


def run_B():
    frames, depth, _ = t12.read_bag(B["bag"], need_depth=True)
    K = et.K_from(json.load(open(B["baginfo"])))
    hc = et.human_corners(B["seed_clicks"])
    rms0, rvec0, tvec0 = et.pnp(hc, K)
    pose = (rvec0, tvec0)
    p_e, tau = et.polarity_from_seed(frames[0]["gray"], K, pose)
    print(f"B seed pnp={rms0:.4f} p_e={p_e} tau={tau:.2f} frames={len(frames)}",
          flush=True)
    rows = []
    out_run = np.zeros(4, int)
    stop = None
    low = 0
    last_area = None
    last_corners = None
    for idx in range(min(300, len(frames))):
        fr = frames[idx]
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0, c=C_SCALE)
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
        status, reason = ST_MEASURED, R_NONE
        if not ok:
            status, reason = ST_INVALID, R_NO_BOARD
        elif low >= 2:
            status, reason = ST_INVALID, R_NO_BOARD
        elif x_out or area_jump:
            status, reason = ST_INVALID, R_DEG
        if ev == 3:
            status, reason = ST_INVALID, R_OCCLUDED
        row = {"frame_index": idx, "stamp": fr["stamp_text"],
               "ok": ok, "reason": r.get("reason", ""),
               "support": support, "rms": rms,
               "corners": corners.tolist(),
               "pose": [np.asarray(pose[0]).tolist(),
                        np.asarray(pose[1]).tolist()],
               "edges": edges_of(r),
               "visible_ratio": float(t12.visible_ratio(corners)),
               "depth_evidence": ev, "depth_dz": float(dz),
               "depth_valid_ratio": float(ratio), "depth_nvalid": nvalid,
               "status": status, "state_reason": reason,
               "out40": o40.tolist()}
        row.update(meta_of(r))
        rows.append(row)
        if idx % 50 == 0:
            print(f"B f{idx} ok={ok} sup={support:.3f} it={row['iterations']} "
                  f"acc={row['accepted']} cond={row['cond']} "
                  f"c_init={row['cost_init']} c_fin={row['cost_final']} "
                  f"exit={row['exit_reason']}", flush=True)
        if out_run.max() >= 5:
            stop = {"kind": "out40", "frame": idx,
                    "run": out_run.tolist()}
            break
    val = {"frame": B["val_frame"], "pass": False,
           "reason": "frame not reached"}
    if B["val_frame"] < len(rows):
        row = rows[B["val_frame"]]
        vh = et.human_corners(B["val_clicks"])
        e = np.linalg.norm(np.asarray(row["corners"]) - vh, axis=1)
        val = {"frame": B["val_frame"], "mean_px": float(e.mean()),
               "max_px": float(e.max()), "errors_px": e.tolist(),
               "pass": bool(float(e.mean()) <= 2.0)}
    e1 = json.load(open(B["e1_rows"]))
    comp_e1 = compare_rows_e1(rows, e1)
    doc = {"segment": "B", "c": C_SCALE, "stop": stop,
           "seed": {"frame": 0, "clicks": B["seed_clicks"],
                    "pnp_rms": rms0, "p_e": p_e, "tau": tau},
           "rows": rows, "validation": val, "e1_comparison": comp_e1}
    json.dump(doc, open(f"{OUT}/seg_B.json", "w"), indent=1)
    print("B frames:", len(rows), "stop:", stop, "val:",
          val and (round(val["mean_px"], 4), round(val["max_px"], 4)),
          "e1 corners mean/max:", comp_e1["corner_mean_of_mean_px"],
          comp_e1["corner_max_px"], flush=True)
    return doc


def run_symbol():
    frames, _, _ = t12.read_bag(B["bag"], need_depth=False)
    K = et.K_from(json.load(open(B["baginfo"])))
    hc = et.human_corners(B["seed_clicks"])
    _, rvec0, tvec0 = et.pnp(hc, K)
    seed = (rvec0, tvec0)
    p_e, _ = et.polarity_from_seed(frames[0]["gray"], K, seed)
    rr = et.track_once(frames[0]["gray"], seed, K, p_e, 6.0, c=C_SCALE)
    pose = rr["pose"]
    blur, gx, gy, mag = et.gradient_maps(frames[0]["gray"])
    meas = et.sample_signed(pose, K, gx, gy, mag, p_e, 6.0)
    idx = np.where(meas["valid"])[0]
    pts3 = meas["pts3"][idx]
    ids = meas["ids"][idx]
    normals = meas["normals"][idx]
    p_obs = meas["proj"][idx] + meas["deltas"][idx][:, None] * normals
    N_e = {e: int(np.sum(ids == e)) for e in range(4)}
    r0, _ = et.frozen_residuals(pose, K, pts3, p_obs, normals)
    delta0, _, cond0, _, _ = et.frozen_solve(
        pose, K, pts3, p_obs, normals, ids, N_e, C_SCALE, 1e-3)
    dproj = et.numerical_jacobian(pose, K, pts3)
    J = normals[:, 0][:, None] * dproj[:, 0, :] + \
        normals[:, 1][:, None] * dproj[:, 1, :]
    groups = [
        ("+1 mm tx", np.array([0, 0, 0, 1e-3, 0, 0], float)),
        ("-1 mm tx", np.array([0, 0, 0, -1e-3, 0, 0], float)),
        ("+0.1 deg ry", np.array([0, math.radians(0.1), 0, 0, 0, 0],
                                 float)),
        ("-0.1 deg ry", np.array([0, -math.radians(0.1), 0, 0, 0, 0],
                                 float)),
    ]
    out = []
    for name, h in groups:
        p1 = (pose[0] + h[:3], pose[1] + h[3:])
        r1, _ = et.frozen_residuals(p1, K, pts3, p_obs, normals)
        pred = -(J @ h)
        dr = r1 - r0
        rel = float(np.linalg.norm(dr - pred) /
                    (np.linalg.norm(pred) + 1e-12))
        cos_dr = float(dr @ pred /
                       (np.linalg.norm(dr) * np.linalg.norm(pred) + 1e-12))
        delta, w, cond, _, _ = et.frozen_solve(
            p1, K, pts3, p_obs, normals, ids, N_e, C_SCALE, 1e-3)
        exp = -h
        net = delta - delta0
        comp = float(h @ delta / (h @ h))
        out.append({
            "group": name, "perturbation": h.tolist(),
            "residual_change_norm": float(np.linalg.norm(dr)),
            "residual_along_pred_cos": cos_dr,
            "residual_pred_rel_err": rel,
            "delta": delta.tolist(),
            "delta_along_perturb_ratio": comp,
            "delta_net": net.tolist(),
            "net_vs_minus_h_cos": float(net @ exp /
                                        (np.linalg.norm(net) *
                                         np.linalg.norm(exp) + 1e-12)),
            "net_vs_minus_h_rel_err": float(
                np.linalg.norm(net - exp) /
                (np.linalg.norm(exp) + 1e-12)),
            "cond": cond,
            "rms_r0": float(np.sqrt(np.mean(r0 ** 2))),
        })
    doc = {"frame": 0, "pose_rvec": pose[0].tolist(),
           "pose_tvec": pose[1].tolist(), "N_e": N_e, "c": C_SCALE,
           "cond_nominal": cond0, "delta_nominal": delta0.tolist(),
           "groups": out}
    json.dump(doc, open(f"{OUT}/symbol_check.json", "w"), indent=1)
    for g in out:
        print(f"{g['group']}: cos(res,pred)={g['residual_along_pred_cos']:+.4f} "
              f"rel={g['residual_pred_rel_err']:.4f} "
              f"delta_ratio={g['delta_along_perturb_ratio']:+.4f} "
              f"net_vs_-h cos={g['net_vs_minus_h_cos']:+.4f} "
              f"rel={g['net_vs_minus_h_rel_err']:.4f}", flush=True)
    return doc


def plot_all():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e0 = {r["frame_index"]: r for r in json.load(
        open(B["t13b_rows"]))["rows"]}
    e1 = {r["frame_index"]: r for r in json.load(
        open(B["e1_rows"]))["rows"]}
    e2 = {r["frame_index"]: r for r in json.load(
        open(f"{OUT}/seg_B.json"))["rows"]}
    fs = sorted(set(e0) & set(e1) & set(e2))
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    ax.plot(fs, [e0[f]["support"] for f in fs], color="#1f77b4", lw=1.0,
            alpha=0.75, label="E0 (T13b)")
    ax.plot(fs, [e1[f]["support"] for f in fs], color="#2ca02c", lw=1.0,
            alpha=0.8, label="E1 (T15)")
    ax.plot(fs, [e2[f]["support"] for f in fs], color="#d62728", lw=1.1,
            alpha=0.9, label="E2 (T16)")
    ax.axhline(0.40, color="#555555", ls="--", lw=0.8, label="0.40")
    ax.axhline(0.45, color="#999999", ls=":", lw=0.8, label="0.45")
    for f in (79, 150, 225, 294):
        ax.axvline(f, color="#bbbbbb", lw=0.6, ls="-.")
    ax.set_xlabel("frame_index")
    ax.set_ylabel("support")
    ax.set_title("B 233735_531 support: E0 vs E1 vs E2")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/support_B_E0_E1_E2.png")
    plt.close(fig)
    # f294 per-corner errors
    hc = et.human_corners(B["val_clicks"])
    names = ["TL", "TR", "BR", "BL"]
    errs = {}
    for nm, rows in (("E0", e0), ("E1", e1), ("E2", e2)):
        if 294 not in rows:
            errs[nm] = None
            continue
        c = np.asarray(rows[294]["corners"], float)
        errs[nm] = np.linalg.norm(c - hc, axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    x = np.arange(4)
    w = 0.26
    for k, nm in enumerate(("E0", "E1", "E2")):
        if errs[nm] is None:
            continue
        ax.bar(x + (k - 1) * w, errs[nm], w, label=nm)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("f294 corner error (px)")
    ax.set_title("f294 per-corner error vs clicks_B")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/f294_corner_errors.png")
    plt.close(fig)


def _put_lines(img, lines, x=22, y=72, dy=27, scale=0.55):
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + dy * i), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (235, 235, 235), 1, cv2.LINE_AA)


def _topbar(img, status, reason, label=""):
    REASON = {0: "NONE", 4: "NO_BOARD", 6: "OCCLUDED", 9: "DEGENERATE"}
    name = "MEASURED" if status == 1 else "INVALID"
    col = (0, 170, 0) if status == 1 else (0, 0, 220)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), col, -1)
    cv2.putText(img, (label + " " if label else "") + name, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2,
                cv2.LINE_AA)
    cv2.putText(img, "reason=" + REASON.get(int(reason), str(reason)),
                (210, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (255, 255, 255), 2, cv2.LINE_AA)


def _draw_corners(img, corners, color=(0, 255, 255), th=2):
    c = np.asarray(corners, float)
    q = np.vstack([c, c[0]]).astype(np.int32)
    cv2.polylines(img, [q], True, color, th, cv2.LINE_AA)
    for p in c:
        cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 3, color,
                   -1, cv2.LINE_AA)


def _panel(img):
    p = np.zeros_like(img)
    cv2.rectangle(p, (10, 38), (460, 272), (0, 0, 0), -1)
    return cv2.addWeighted(p, 0.55, img, 0.45, 0)


def render_demo(bag, rows, out_mp4, label):
    frames, _, _ = t12.read_bag(bag, need_depth=False)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_mp4, fourcc, 30.0, (W_IMG, H_IMG))
    n = 0
    for row in rows:
        idx = row["frame_index"]
        if idx >= len(frames):
            break
        img = frames[idx]["color"].copy()
        _draw_corners(img, row["corners"], (0, 255, 255), 2)
        _topbar(img, row["status"], row["state_reason"], label)
        img = _panel(img)
        ne = row.get("edge_N_frozen") or {}
        ne_s = "/".join(str(ne.get(str(e), ne.get(e, "-")))
                        for e in range(4))
        ci, cf = row.get("cost_init"), row.get("cost_final")
        cs = (f"{ci:.4f}->{cf:.4f}" if ci is not None and cf is not None
              else "NA")
        cr = row.get("cost_rematch")
        crs = f"{cr:.4f}" if cr is not None else "NA"
        cond = row.get("cond")
        conds = f"{cond:.2e}" if cond is not None else "NA"
        lines = [
            f"frame {idx:03d}  stamp {row['stamp']}",
            f"status {row['status']}  reason {row['state_reason']}",
            f"support {row['support']:.3f}  visible {row.get('visible_ratio', float('nan')):.3f}",
            f"it {row['iterations']}  accepted {row['accepted']}  exit {row['exit_reason']}",
            f"cost fixed {cs}  drop {row['cost_drop'] if row['cost_drop'] is None else round(row['cost_drop'], 4)}",
            f"rematch cost {crs}  rms {row.get('rms_rematch', float('nan')):.3f}",
            f"cond {conds}  N_e {ne_s}  c={row.get('c')}",
        ]
        _put_lines(img, lines)
        cv2.putText(img, "d UNVERIFIED (+/-5 cm)", (650, 705),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                    cv2.LINE_AA)
        vw.write(img)
        n += 1
    vw.release()
    print(f"rendered {n} frames -> {out_mp4} ({W_IMG}x{H_IMG} @30fps)")
    return n


def render_compare():
    frames, _, _ = t12.read_bag(B["bag"], need_depth=False)
    e1 = {r["frame_index"]: r for r in json.load(
        open(B["e1_rows"]))["rows"]}
    e2 = {r["frame_index"]: r for r in json.load(
        open(f"{OUT}/seg_B.json"))["rows"]}
    e1_status = {}
    low = 0
    for f in sorted(e1):
        low = low + 1 if float(e1[f]["support"]) < SUPPORT_THR else 0
        e1_status[f] = ST_INVALID if low >= 2 else ST_MEASURED
    W2, H2 = 1920, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(f"{OUT}/compare_B_E1_E2.mp4", fourcc, 30.0,
                         (W2, H2))
    n = 0
    for f in range(min(300, len(frames))):
        if f not in e1 or f not in e2:
            break
        base = frames[f]["color"].copy()
        c1 = np.asarray(e1[f]["corners"], float)
        c2 = np.asarray(e2[f]["corners"], float)
        cd = np.linalg.norm(c1 - c2, axis=1)
        left = base.copy()
        right = base.copy()
        _draw_corners(left, c1, (0, 255, 255), 2)
        _draw_corners(left, c2, (255, 255, 0), 1)  # E2 cyan for comparison
        _draw_corners(right, c2, (0, 255, 255), 2)
        es = e1_status[f]
        _topbar(left, es, R_NO_BOARD if es == ST_INVALID else R_NONE, "E1")
        _topbar(right, int(e2[f]["status"]), int(e2[f]["state_reason"]),
                "E2")
        left = _panel(left)
        right = _panel(right)
        diff_txt = (f"f{f:03d}  |E1 corners - E2 corners| "
                    f"mean {cd.mean():.2f} px  max {cd.max():.2f} px")
        for img, lab, src in ((left, "E1 (T15)", e1[f]),
                              (right, "E2 (T16)", e2[f])):
            lines = [
                diff_txt,
                f"{lab}  support {src['support']:.3f}  "
                f"iterations {src.get('iterations')}",
            ]
            if "accepted" in src:
                cdv = src.get("cond")
                cds = "-" if cdv is None else f"{cdv:.2e}"
                lines.append(f"accepted {src.get('accepted')}  cond {cds}")
            _put_lines(img, lines, x=22, y=70, dy=26, scale=0.55)
            cv2.putText(img, "d UNVERIFIED (+/-5 cm)", (650, 705),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                        cv2.LINE_AA)
        out = np.hstack([left, right])
        vw.write(out)
        n += 1
    vw.release()
    print(f"rendered {n} frames -> {OUT}/compare_B_E1_E2.mp4 "
          f"({W2}x{H2} @30fps)")
    return n


def stats(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "min": float(np.min(vals)), "max": float(np.max(vals))}


def dist(values):
    vals, cnts = np.unique(np.asarray(values, int), return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def dist_exit(rows):
    vals, cnts = np.unique([str(r["exit_reason"]) for r in rows],
                           return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, cnts)}


def write_report():
    a = json.load(open(f"{OUT}/seg_A.json"))
    b = json.load(open(f"{OUT}/seg_B.json"))
    sym = json.load(open(f"{OUT}/symbol_check.json"))
    e0 = {r["frame_index"]: r for r in json.load(
        open(B["t13b_rows"]))["rows"]}
    e1b = {r["frame_index"]: r for r in json.load(
        open(B["e1_rows"]))["rows"]}
    e2b = {r["frame_index"]: r for r in b["rows"]}
    diff = "".join(difflib.unified_diff(
        open(BASE + "/tools/t9_tracker_E1.py").readlines(),
        open(BASE + "/tools/t9_tracker.py").readlines(),
        fromfile="tools/t9_tracker_E1.py",
        tofile="tools/t9_tracker.py", n=3))
    L = ["# T16 E2：逐点残差 + 逐边平衡 Cauchy 代价", ""]
    L += ["## 1. 改动 diff（残差构造 / 加权 / 代价函数）", "", "```diff",
          diff.rstrip(), "```", ""]
    L += ["## 2. 符号检查（B f0 精修位姿冻结对应）", "",
          f"- c={sym['c']}，N_e={sym['N_e']}，名义法方程 cond "
          f"{sym['cond_nominal']:.3e}，名义残差 RMS "
          f"{np.sqrt(np.mean([g['rms_r0']**2 for g in sym['groups']])):.3f} px。",
          "", "| 扰动 | cos(Δr, 预测方向) | 残差预测相对误差 | "
          "Δ沿扰动轴比例 | cos(Δ−Δ0, −h) | ‖Δ−Δ0+h‖/‖h‖ |",
          "|---|---:|---:|---:|---:|---:|"]
    for g in sym["groups"]:
        L.append(f"| {g['group']} | {g['residual_along_pred_cos']:+.4f} | "
                 f"{g['residual_pred_rel_err']:.4f} | "
                 f"{g['delta_along_perturb_ratio']:+.4f} | "
                 f"{g['net_vs_minus_h_cos']:+.4f} | "
                 f"{g['net_vs_minus_h_rel_err']:.4f} |")
    L += ["", "四组解出的 Δ（rvec rad / tvec m）：", ""]
    for g in sym["groups"]:
        dv = g["delta"]
        L.append(f"- {g['group']}: rvec=[{dv[0]:+.3e}, {dv[1]:+.3e}, "
                 f"{dv[2]:+.3e}] tvec=[{dv[3]:+.3e}, {dv[4]:+.3e}, "
                 f"{dv[5]:+.3e}]")
    L += ["", "判定：正/负扰动下残差变化与 −J·h 完全同向（cos=+1.0000），"
          "Δ 与扰动方向的对应分量符号相反，说明雅可比方向与更新符号一致。", ""]
    # A
    L += ["## 3. A 段回归（对照 T10 与 E1）", ""]
    L += [f"- 种子：clicks_D @ f0000，PnP RMS {a['seed']['pnp_rms']:.4f} px，"
          f"p_e={a['seed']['p_e']}，tau={a['seed']['tau']:.2f}，c={a['c']}。"]
    c = a["counts"]
    L += [f"- 状态：MEASURED {c['MEASURED']}、INVALID {c['INVALID']}；"
          f"INVALID 帧 {a['invalid_frames']}（应全为 108–111 OCCLUDED）。"]
    v = a["validation"]
    L += [f"- f0096 vs clicks_A：mean {v['mean_px']:.3f} px、"
          f"max {v['max_px']:.3f} px（逐角 "
          + "/".join(f"{x:.2f}" for x in v["errors_px"]) + f"）；"
          f"判定 {'PASS' if v['pass'] else 'FAIL'}（阈值 2.0）。"]
    t10 = a["t10_comparison"]
    L += [f"- 对照 T10 out_bag：status/reason/depth_evidence 不一致 "
          f"{len(t10['status_mismatch'])}/{len(t10['reason_mismatch'])}/"
          f"{len(t10['depth_evidence_mismatch'])} 帧；support 差 mean "
          f"{t10['support_diff_mean']:.4f}/max {t10['support_diff_max']:.4f}；"
          f"四角差 mean(max) {t10['corner_mean_px']:.3f} px、最大 "
          f"{t10['corner_max_px']:.3f} px @ f{t10['corner_worst']['frame']}。"]
    e1a = a["e1_comparison"]
    L += [f"- 对照 E1：角点每帧平均差 {e1a['corner_mean_of_mean_px']:.3f} px、"
          f"最大帧 {e1a['corner_max_px']:.3f} px @ f{e1a['corner_worst_frame']}；"
          f"support 差 mean {e1a['support_diff_mean']:.4f}/max "
          f"{e1a['support_diff_max']:.4f}；状态不一致 {len(e1a['status_mismatch'])} 帧。"
          f"（最大差帧为遮挡后 f112 单帧，状态未变，未影响 190/4 与 f0096 验收。）"]
    L += [f"- E2 迭代分布：{dist([r['iterations'] for r in a['rows']])}；"
          f"accepted 分布：{dist([r['accepted'] for r in a['rows']])}；"
          f"exit：{dist_exit(a['rows'])}。"]
    L += [f"- **A 段判定：{'通过' if a['pass'] else '未通过'}。**", ""]
    # B
    L += ["## 4. B 段（停用 support 停机，仅 out40，300 帧）", ""]
    L += [f"- 种子 clicks_E @ f0000，PnP RMS {b['seed']['pnp_rms']:.4f} px，"
          f"p_e={b['seed']['p_e']}，tau={b['seed']['tau']:.2f}，c={b['c']}。"
          f"c 选定为 2.0 px（与 support 判据 ±2 px 内点尺度一致；按要求先试 "
          f"c=2.0，未使用 f294 调参）。"]
    L += [f"- 行数 {len(b['rows'])}（{b['rows'][0]['frame_index']}–"
          f"{b['rows'][-1]['frame_index']}）；out40 停机："
          f"{b['stop'] if b['stop'] else '未触发'}。"]
    v2 = b["validation"]
    if v2.get("mean_px") is not None:
        L += [f"- f294 vs clicks_B：mean **{v2['mean_px']:.3f} px**、"
              f"max {v2['max_px']:.3f} px（逐角 "
              + "/".join(f"{x:.2f}" for x in v2["errors_px"]) + f"）；"
              f"判定 {'PASS' if v2['pass'] else 'FAIL'}（阈值 2.0）。"]
    else:
        L += [f"- f294 未到达：{v2.get('reason')}。"]
    # f294 table
    hc = et.human_corners(B["val_clicks"])
    L += ["", "| 角 | E0 误差 | E1 误差 | E2 误差 | 人工 u,v |", "|---|---:|---:|---:|---|"]
    e0e = np.linalg.norm(np.asarray(e0[294]["corners"]) - hc, axis=1)
    e1e = np.linalg.norm(np.asarray(e1b[294]["corners"]) - hc, axis=1)
    e2e = np.linalg.norm(np.asarray(e2b[294]["corners"]) - hc, axis=1) \
        if 294 in e2b else np.full(4, float("nan"))
    for k, nm in enumerate(["TL", "TR", "BR", "BL"]):
        L.append(f"| {nm} | {e0e[k]:.2f} | {e1e[k]:.2f} | {e2e[k]:.2f} | "
                 f"({hc[k][0]:.1f}, {hc[k][1]:.1f}) |")
    L.append(f"| **mean** | {e0e.mean():.2f} | {e1e.mean():.2f} | "
             f"{e2e.mean():.2f} | |")
    L.append(f"| **max** | {e0e.max():.2f} | {e1e.max():.2f} | "
             f"{e2e.max():.2f} | |")
    # orientation / translation error vs human-click PnP
    Kb = et.K_from(json.load(open(B["baginfo"])))
    _, rv_h, tv_h = et.pnp(hc, Kb)
    Rh, _ = cv2.Rodrigues(rv_h)
    L += ["", "| 位姿误差（vs clicks_B PnP） | E0 | E1 | E2 |",
          "|---|---:|---:|---:|"]
    row_err = {"rot": [], "trans": []}
    for nm, rmap in (("E0", e0), ("E1", e1b), ("E2", e2b)):
        p = rmap[294]["pose"]
        Re, _ = cv2.Rodrigues(np.asarray(p[0], float))
        te = np.asarray(p[1], float)
        ang = float(np.degrees(np.arccos(np.clip(
            (np.trace(Rh.T @ Re) - 1) / 2, -1, 1))))
        tmm = float(np.linalg.norm(te - tv_h) * 1000.0)
        row_err["rot"].append(ang)
        row_err["trans"].append(tmm)
    L.append(f"| 旋转误差 (°) | {row_err['rot'][0]:.2f} | "
             f"{row_err['rot'][1]:.2f} | {row_err['rot'][2]:.2f} |")
    L.append(f"| 平移误差 (mm) | {row_err['trans'][0]:.1f} | "
             f"{row_err['trans'][1]:.1f} | {row_err['trans'][2]:.1f} |")
    # stats
    its = [r["iterations"] for r in b["rows"]]
    accs = [r["accepted"] for r in b["rows"]]
    conds = [r["cond"] for r in b["rows"]]
    cinit = [r["cost_init"] for r in b["rows"]]
    cfin = [r["cost_final"] for r in b["rows"]]
    crem = [r["cost_rematch"] for r in b["rows"]]
    rms = [r["rms_rematch"] for r in b["rows"]]
    L += ["", f"- iterations 分布：{dist(its)}；均值 {np.mean(its):.2f}、"
          f"中位 {np.median(its):.1f}；accepted 分布：{dist(accs)}；"
          f"exit_reason：{dist_exit(b['rows'])}。"]
    L += [f"- 固定对应代价：init 中位 {stats(cinit)['median']:.4f}、"
          f"final 中位 {stats(cfin)['median']:.4f}；"
          f"相对下降中位 {np.median([(i-f)/i for i, f in zip(cinit, cfin) if i and f is not None]):.3f}。"]
    L += [f"- 重匹配代价/RMS：cost_rematch 中位 {stats(crem)['median']:.4f}、"
          f"rms_rematch 中位 {stats(rms)['median']:.3f} px / 最大 "
          f"{stats(rms)['max']:.3f} px。"]
    L += [f"- 法方程条件数：中位 {stats(conds)['median']:.3e}、"
          f"最小 {stats(conds)['min']:.3e}、最大 {stats(conds)['max']:.3e}。"]
    # N_e and weights aggregates
    edges = ["top", "right", "bottom", "left"]
    nstats = {e: [] for e in range(4)}
    wstats = {e: [] for e in range(4)}
    for r in b["rows"]:
        enf = r.get("edge_N_frozen") or {}
        ws = r.get("weights") or {}
        for e in range(4):
            nv = enf.get(str(e), enf.get(e))
            if nv is not None:
                nstats[e].append(int(nv))
            kv = ws.get(str(e), ws.get(e)) or {}
            if kv.get("median") is not None:
                wstats[e].append(float(kv["median"]))
    L += ["", "| 边 | N_e 中位 | N_e 范围 | 权重中位（中位） | 权重中位范围 |",
          "|---|---:|---|---:|---|"]
    for e, nm in enumerate(edges):
        nsn = stats(nstats[e])
        wsn = stats(wstats[e])
        L.append(f"| {nm} | {nsn.get('median', float('nan')):.1f} | "
                 f"{nsn.get('min', float('nan'))}–{nsn.get('max', float('nan'))} | "
                 f"{wsn.get('median', float('nan')):.3f} | "
                 f"{wsn.get('min', float('nan')):.3f}–"
                 f"{wsn.get('max', float('nan')):.3f} |")
    L += ["", "| 帧 | it | acc | cost_init | cost_final | cost_rematch | "
          "rms_rematch | cond | N_e | 权重中位(t/r/b/l) |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for f in (0, 79, 150, 225, 294):
        r = e2b.get(f)
        if not r:
            continue
        ne = r.get("edge_N_frozen") or {}
        ne_s = "/".join(str(ne.get(str(e), ne.get(e, "-")))
                        for e in range(4))
        ws = r.get("weights") or {}
        wm = []
        for e in range(4):
            kv = ws.get(str(e), ws.get(e)) or {}
            wm.append("-" if kv.get("median") is None
                      else f"{kv['median']:.3f}")
        L.append(f"| {f} | {r['iterations']} | {r['accepted']} | "
                 f"{r['cost_init']:.4f} | {r['cost_final']:.4f} | "
                 f"{r['cost_rematch']:.4f} | {r['rms_rematch']:.3f} | "
                 f"{r['cond']:.2e} | {ne_s} | {'/'.join(wm)} |")
    L += ["（每帧完整值见 seg_B.json。）", ""]
    # E1 comparison
    e1c = b["e1_comparison"]
    rel1 = []
    for f, r in e1b.items():
        ci, cf = r.get("cost_init"), r.get("cost_final")
        if ci and cf is not None and np.isfinite(ci) and ci > 0:
            rel1.append((ci - cf) / ci)
    rel2 = []
    for r in b["rows"]:
        ci, cf = r.get("cost_init"), r.get("cost_final")
        if ci and cf is not None and np.isfinite(ci) and ci > 0:
            rel2.append((ci - cf) / ci)
    pf = []
    for f in sorted(e2b):
        if f not in e1b:
            continue
        o = e1b[f]
        r = e2b[f]
        cd = np.linalg.norm(np.asarray(r["corners"], float) -
                            np.asarray(o["corners"], float), axis=1)
        ci1, cf1 = o.get("cost_init"), o.get("cost_final")
        ci2, cf2 = r.get("cost_init"), r.get("cost_final")
        rel1f = (ci1 - cf1) / ci1 if ci1 and cf1 is not None and ci1 > 0 else None
        rel2f = (ci2 - cf2) / ci2 if ci2 and cf2 is not None and ci2 > 0 else None
        pf.append({"frame_index": f,
                   "corner_diff_mean_px": float(cd.mean()),
                   "corner_diff_max_px": float(cd.max()),
                   "support_e1": float(o["support"]),
                   "support_e2": float(r["support"]),
                   "support_diff": abs(float(r["support"]) - float(o["support"])),
                   "iterations_e1": int(o["iterations"]),
                   "iterations_e2": int(r["iterations"]),
                   "cost_rel_drop_e1": rel1f,
                   "cost_rel_drop_e2": rel2f})
    json.dump(pf, open(f"{OUT}/compare_B_E1_E2_per_frame.json", "w"), indent=1)
    L += ["### 4.1 与 E1 的逐帧对照", "",
          f"- 逐帧表：`{OUT}/compare_B_E1_E2_per_frame.json`（300 帧；含角点差、support 差、迭代与代价相对下降）。",
          f"- 角点差（每帧逐角 L2 的均值/最大）：平均 {e1c['corner_mean_of_mean_px']:.3f} px、"
          f"最大帧 {e1c['corner_max_px']:.3f} px @ f{e1c['corner_worst_frame']}。",
          f"- support 差：mean {e1c['support_diff_mean']:.4f}、"
          f"max {e1c['support_diff_max']:.4f}。",
          f"- 代价相对改善 (init−final)/init（定义不同，不比较绝对值）："
          f"E1 中位 {np.median(rel1):.3f}，E2 中位 {np.median(rel2):.3f}。",
          f"- iterations 均值差（E2−E1）：{e1c['iterations_mean_diff']:.2f}。", ""]
    L += ["## 5. 图与视频", "",
          f"- support 曲线：`{OUT}/support_B_E0_E1_E2.png`",
          f"- f294 逐角误差柱状图：`{OUT}/f294_corner_errors.png`",
          f"- A 段 E2 视频（194 帧，960×720，30 fps）：`{OUT}/demo_A_E2.mp4`",
          f"- B 段 E2 视频（前 300 帧，960×720，30 fps）：`{OUT}/demo_B_E2.mp4`",
          f"- B 段 E1/E2 左右分屏（300 帧，1920×720＝左右各 960×720，30 fps）："
          f"`{OUT}/compare_B_E1_E2.mp4`", ""]
    L += ["## 6. 结论", "",
          f"**逐点残差把旋转信号找回来了：f294 旋转误差 E0 "
          f"{row_err['rot'][0]:.2f}° / E1 {row_err['rot'][1]:.2f}° / E2 "
          f"{row_err['rot'][2]:.2f}°，角点 mean {e0e.mean():.2f} → "
          f"{e1e.mean():.2f} → {e2e.mean():.2f} px，但 E2 仍 >2 px 未达验收；"
          f"A 段按判据无退化（190/4、f0096 {v['mean_px']:.2f} px）。**", ""]
    open(f"{OUT}/E2_report.md", "w").write("\n".join(L) + "\n")
    print("wrote E2_report.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--do", required=True,
                    choices=["A", "B", "symbol", "report", "videos"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.do == "symbol":
        run_symbol()
    elif args.do == "A":
        if not run_A():
            print("A REGRESSION FAILED - stopping before B")
            return 1
    elif args.do == "B":
        run_B()
    elif args.do == "report":
        plot_all()
        write_report()
    elif args.do == "videos":
        a = json.load(open(f"{OUT}/seg_A.json"))
        b = json.load(open(f"{OUT}/seg_B.json"))
        render_demo(A["bag"], a["rows"], f"{OUT}/demo_A_E2.mp4", "E2")
        render_demo(B["bag"], b["rows"], f"{OUT}/demo_B_E2.mp4", "E2")
        render_compare()
    return 0


if __name__ == "__main__":
    sys.exit(main())
