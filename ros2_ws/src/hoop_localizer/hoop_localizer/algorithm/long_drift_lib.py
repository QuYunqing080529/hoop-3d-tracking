#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-long-drift-L shared library: frozen motion + state decoupling + schedules.

Read-only with respect to tracker, frozen result directories and labels.  The
only writes are under work/G1_long_drift/.
"""
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import cv2
import numpy as np

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/G1_long_drift"

import c44_common as C  # noqa: E402
from c44_common import et, t16  # noqa: E402
import motion_narrow_lib as M  # noqa: E402
import state_decouple_lib as SD  # noqa: E402
import pipeline_lib as PL  # noqa: E402

W_IMG, H_IMG = 960, 720
DURATIONS = [10, 20, 30, 60]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _exact_from_label(doc, fallback_corners):
    origin = doc.get("origin")
    src = C.resolve_origin(origin) if origin else None
    if src and src.endswith(".json"):
        try:
            d = json.load(open(src))
            pts = d.get("points")
            if isinstance(pts, list) and len(pts) == 8:
                return np.asarray(C.bhg.human_corners(pts), np.float64)
        except Exception:
            pass
    return np.asarray(fallback_corners, np.float64)


def load_gold(seg):
    """Load labels_human gold (corners rounded) + exact human corners + category."""
    out = {}
    di = {}
    di_path = "/mnt/f/bigtask_ml/data/dataset_index.json"
    if os.path.isfile(di_path):
        di = {x["id"]: x for x in json.load(open(di_path))["frames"]}
    for p in sorted(glob.glob(f"/mnt/f/bigtask_ml/data/labels_human/{seg}_f*.json")):
        doc = json.load(open(p))
        hid = os.path.basename(p)[:-5]
        f = int(doc["frame"])
        corners = np.asarray(doc["corners"], np.float64)
        exact = _exact_from_label(doc, corners)
        out[f] = {
            "id": hid, "frame": f,
            "corners": corners,
            "exact_human_corners": exact,
            "origin": doc.get("origin"),
            "category": di.get(hid, {}).get("category"),
            "visibility": doc.get("visibility"),
        }
    return out


def seed_corners(seg):
    if seg == "A":
        return np.asarray(et.human_corners(t16.A["seed_clicks"]), np.float64), t16.A["seed_clicks"]
    if seg == "B":
        return np.asarray(et.human_corners(t16.B["seed_clicks"]), np.float64), t16.B["seed_clicks"]
    if seg == "C":
        return np.asarray(et.human_corners(C.CLICKS_F), np.float64), C.CLICKS_F
    raise ValueError(seg)


def seg_K(seg):
    if seg == "A":
        return et.K_from(json.load(open(t16.A["baginfo"])))
    if seg == "B":
        return et.K_from(json.load(open(t16.B["baginfo"])))
    if seg == "C":
        return et.K_from(json.load(open(C.BAGINFO)))
    raise ValueError(seg)


def seg_cache(seg):
    return (f"{C.CACHE}/{seg}_gray.npy", f"{C.CACHE}/{seg}_depth.npy",
            f"{C.CACHE}/{seg}_meta.json")


def seg_nframes(seg):
    if seg == "A":
        return 194
    if seg == "B":
        return 687
    if seg == "C":
        return 287
    raise ValueError(seg)


def build_schedules(seg, gold):
    """L1=plan every30, L2=plan every60; nearest label, tie earlier, dedupe."""
    nf = seg_nframes(seg)
    labels = sorted(gold)
    out = {}
    for name, step in [("L1", 30), ("L2", 60)]:
        plan = list(range(step, nf, step))
        chosen = []
        for p in plan:
            # nearest available label, tie earlier
            best = min(labels, key=lambda f: (abs(f - p), f))
            if best not in chosen and best != 0:
                chosen.append(best)
        chosen = sorted(set(chosen))
        prev = 0
        intervals = []
        for f in chosen:
            intervals.append({"from": prev, "to": f, "actual_interval": f - prev})
            prev = f
        out[name] = {
            "plan_step": step,
            "planned_frames": plan,
            "restart_frames": chosen,
            "intervals": intervals,
        }
    # L0 only f0 init
    out["L0"] = {"plan_step": None, "planned_frames": [], "restart_frames": [], "intervals": []}
    out["_common"] = {
        "init_frames": sorted(set([0] + out["L1"]["restart_frames"] + out["L2"]["restart_frames"])),
        "gold_frames": labels,
    }
    return out


def eval_manifest(seg, gold, schedules):
    all_labels = sorted(gold)
    init_union = set(schedules["_common"]["init_frames"])
    common = [f for f in all_labels if f not in init_union]
    excluded = [f for f in all_labels if f in init_union]
    pair = {}
    for g in ["L0", "L1", "L2"]:
        # L0/L1/L2 all cover full segment; targets are common labels minus group's own init? rule says all groups jointly exclude any init
        tset = set(common)
        pair[g] = {"n_targets": len(tset)}
    return {
        "seg": seg,
        "all_label_frames": all_labels,
        "init_union": sorted(init_union),
        "excluded_label_frames": excluded,
        "excluded_reasons": {str(f): ("init_frame" if f in init_union else "other") for f in excluded},
        "common_targets": common,
        "n_common_targets": len(common),
        "group_target_sets": {g: sorted(common) for g in ["L0", "L1", "L2"]},
        "missing_reasons": {"excluded_by_init_union": len(excluded)},
        "pairwise_common": {
            "L0_L1": len(common), "L0_L2": len(common), "L1_L2": len(common)
        },
    }


def old_status(ok, support, low_run, x_out, area_jump, depth_ev):
    if not ok:
        status, reason = t16.ST_INVALID, t16.R_NO_BOARD
    elif low_run >= 2:
        status, reason = t16.ST_INVALID, t16.R_NO_BOARD
    elif x_out or area_jump:
        status, reason = t16.ST_INVALID, t16.R_DEG
    else:
        status, reason = t16.ST_MEASURED, t16.R_NONE
    if depth_ev == 3:
        status, reason = t16.ST_INVALID, t16.R_OCCLUDED
    return int(status), int(reason)


def _edges_summary(r):
    try:
        return t16.edges_of(r)
    except Exception:
        return {}


def run_trajectory(seg, group, K, gray, depth, gold, schedules):
    """Run one L group for one segment. No gold used for decisions except
    human restart frames scheduled from labels (diagnostic restarts)."""
    nf = seg_nframes(seg)
    labels = gold
    seed_c, seed_path = seed_corners(seg)
    # exact human corners for restarts: f0 uses clicks seed; restart frames use label exact human
    schedule = schedules[group]["restart_frames"]
    init_frames = set([0] + list(schedule))
    if group == "L0":
        init_frames = {0}
    init_kind = {}
    for f in sorted(init_frames):
        if f == 0:
            init_kind[0] = "seed_clicks"
        else:
            init_kind[f] = "human_label_restart"
    rows = []
    low = 0
    last_area = None
    prev_corners = None
    pose = None
    p_e = None
    tau0 = None
    since_init = 0
    since_trusted = 0
    reset_count = 0
    for idx in range(nf):
        g = np.asarray(gray[idx])
        dep = np.asarray(depth[idx])
        is_init = idx in init_frames
        if is_init:
            reset_count += (1 if idx != 0 else 0)
            if idx == 0:
                hc = seed_c
            else:
                hc = np.asarray(labels[idx]["exact_human_corners"], np.float64)
            rms0, rv0, tv0 = et.pnp(hc, K)
            pose = (np.asarray(rv0, np.float64).reshape(3),
                    np.asarray(tv0, np.float64).reshape(3))
            p_e, tau0 = et.polarity_from_seed(g, K, pose)
            p_e = [int(x) for x in p_e]
            tau0 = float(tau0)
            # fresh initial state
            low = 0
            last_area = None
            prev_corners = None
            since_init = 0
        # prediction / pre-update pose
        motion_stats = None
        pred_reliable = False
        pred_source = "none"
        pred_reason = ""
        used_fallback = False
        window = M.NARROW_WINDOW
        pnp_rms_pred = None
        if is_init:
            pose_use = pose
            pred_reliable = True
            pred_source = "seed_identity" if idx == 0 else "human_restart_identity"
            pred_reason = "start_anchor" if idx == 0 else "human_label_restart"
            window = M.NARROW_WINDOW
        else:
            # for subsequent frames after reset, prev_corners is always set by previous row
            poly_prev = (C.pose_corners(pose, K) if prev_corners is None
                         else np.asarray(prev_corners, np.float64))
            Hstep, st = M.estimate_step_homography(np.asarray(gray[idx - 1]), g, poly_prev)
            motion_stats = st
            if Hstep is not None and st.get("reliable"):
                pc = M.warp_pts(Hstep, poly_prev)
                rms_p, rvp, tvp = et.pnp(pc, K)
                pnp_rms_pred = float(rms_p) if np.isfinite(rms_p) else None
                if np.isfinite(rms_p) and rms_p <= M.PNP_MAX_RMS_PX and tvp[2] > 0:
                    pose_use = (np.asarray(rvp, np.float64).reshape(3),
                                np.asarray(tvp, np.float64).reshape(3))
                    pred_reliable = True
                    pred_source = "motion_homography"
                    pred_reason = "ok"
                    window = M.NARROW_WINDOW
                else:
                    used_fallback = True
                    pred_reason = "pnp_rms_too_large"
                    pose_use = pose
                    window = M.ORIGINAL_WINDOW
            else:
                used_fallback = True
                pred_reason = st.get("reason", "motion_failed")
                pose_use = pose
                window = M.ORIGINAL_WINDOW
        corners_pre = C.pose_corners(pose_use, K)
        r = et.track_once(g, pose_use, K, p_e, window, c=C.C_SCALE)
        ok = bool(r.get("ok"))
        support = float(r.get("support", 0.0))
        rms = float(r.get("rms", 0.0)) if ok else 0.0
        if ok:
            pose_out = (np.asarray(r["pose"][0], np.float64).reshape(3),
                        np.asarray(r["pose"][1], np.float64).reshape(3))
            corners = C.pose_corners(pose_out, K)
        else:
            pose_out = pose
            corners = (np.asarray(prev_corners, np.float64)
                       if prev_corners is not None else C.pose_corners(pose_out, K))
        corners = np.asarray(corners, np.float64)
        o40 = t16.out40(corners)
        low_new = (0 if is_init else low) + (1 if support < t16.SUPPORT_THR else 0)
        x_out_corners = bool(np.any(corners[:, 0] < 0) or np.any(corners[:, 0] > W_IMG - 1) or
                             np.any(corners[:, 1] < 0) or np.any(corners[:, 1] > H_IMG - 1))
        area = abs(float(cv2.contourArea(corners.astype(np.float32))))
        area_jump = (last_area is not None and last_area > 1.0 and
                     abs(area - last_area) / last_area > 0.50)
        dep_feat = SD.depth_spatial_evidence(corners, pose_out, dep, K)
        ev = int(dep_feat["depth_evidence"])
        dz = float(dep_feat["depth_dz"])
        vratio = float(dep_feat["valid_ratio"])
        nvalid = int(dep_feat["nvalid"])
        status, reason = old_status(ok, support, low_new, x_out_corners, area_jump, ev)
        base_row = {
            "seg": seg, "group": group, "frame_index": int(idx),
            "is_init_frame": bool(is_init),
            "init_kind": init_kind.get(idx),
            "correction_action": ("HUMAN_RESTART" if init_kind.get(idx) == "human_label_restart"
                                  else ("SEED_INIT" if is_init else "NONE")),
            "restart_index": int(reset_count) if is_init else None,
            "ok": bool(ok), "reason_original": r.get("reason", ""),
            "support": support, "rms": rms,
            "corners": corners.tolist(),
            "pose": [pose_out[0].reshape(3).tolist(), pose_out[1].reshape(3).tolist()],
            "edges": _edges_summary(r),
            "visible_ratio": float(t16.t12.visible_ratio(corners)),
            "iterations": int(r.get("iterations", 0)),
            "accepted": int(r.get("accepted", 0)),
            "exit_reason": r.get("exit_reason"),
            "n_valid": r.get("n_valid"),
            "rms_rematch": r.get("rms_rematch"),
            "old_box": not bool(ok),
            "low_run": int(low_new),
            "x_out": bool(x_out_corners),
            "area_jump": bool(area_jump),
            "area_px": float(area),
            "out40": [bool(v) for v in o40],
            "window": float(window),
            "prediction_reliable": bool(pred_reliable),
            "prediction_used": bool(pred_reliable),
            "prediction_source": pred_source,
            "prediction_reason": pred_reason,
            "used_fallback": bool(used_fallback),
            "motion_stats": motion_stats,
            "pnp_rms_pred": pnp_rms_pred,
            "p_e": [int(x) for x in p_e],
            "seed_tau": float(tau0) if tau0 is not None else None,
            "corners_pre": corners_pre.tolist(),
            "pose_pre": [[float(x) for x in np.asarray(pose_use[0]).reshape(-1)],
                         [float(x) for x in np.asarray(pose_use[1]).reshape(-1)]],
            "pred_to_result_corner_mean_px": float(
                np.mean(np.linalg.norm(corners - corners_pre, axis=1))),
            "status": int(status), "state_reason": int(reason),
            "depth_evidence": ev, "depth_dz": dz,
            "depth_valid_ratio": vratio, "depth_nvalid": nvalid,
        }
        pub = PL.publish_v2(base_row, pose_out, corners, dep_feat, K,
                            prediction_reliable=bool(pred_reliable))
        row = dict(base_row)
        row.update(pub)
        row["trusted_writeback"] = bool(
            row.get("visual_reliable") and row.get("publish_confidence") == "TRUSTED")
        # distances / bookkeeping
        if is_init:
            since_init = 0
        else:
            since_init += 1
        if row["trusted_writeback"]:
            since_trusted = 0
        else:
            since_trusted += 1
        row["frames_since_last_init"] = int(since_init)
        row["frames_since_last_trusted"] = int(since_trusted)
        rows.append(row)
        # update loop state
        prev_corners = corners
        low = low_new
        last_area = area
        if ok:
            pose = pose_out
        else:
            # keep previous pose (or human pose at init)
            pose = pose_out
    return rows


def edge_profile_candidates(pose_pre, gray, K, p_e, window):
    """Per-edge candidate peaks and selected peaks at pre-update pose.
    Returns dict with candidates and selected stats; label-free.
    """
    blur, gx, gy, mag = et.gradient_maps(gray)
    tau = float(np.percentile(mag, 75))
    pts3, ids, proj, normals = et.edge_geometry(pose_pre, K)
    offs = np.arange(-window, window + 1e-9, 0.25)
    meas = et.sample_signed(pose_pre, K, gx, gy, mag, p_e, window)
    stats = et.edge_stats(meas, tau)
    out = {"tau": tau, "window": float(window), "edges": {}}
    h, w = mag.shape
    for e, ename in enumerate(et.EDGE_NAMES):
        idxs = [i for i in range(len(proj)) if int(ids[i]) == e]
        prof = []
        mags = []
        for i in idxs:
            p = proj[i]; n = normals[i]
            if p[0] < 0 or p[0] > w - 1 or p[1] < 0 or p[1] > h - 1:
                continue
            pos = p[None, :] + offs[:, None] * n[None, :]
            gxs = et.bilinear(gx, pos[:, 0], pos[:, 1])
            gys = et.bilinear(gy, pos[:, 0], pos[:, 1])
            mm = et.bilinear(mag, pos[:, 0], pos[:, 1])
            signed = gxs * n[0] + gys * n[1]
            prof.append(p_e[e] * signed)
            mags.append(mm)
        if prof:
            prof = np.asarray(prof, float)
            mags = np.asarray(mags, float)
            mean_score = prof.mean(axis=0)
            # local maxima on mean score, positive
            cand = []
            Klen = len(offs)
            for k in range(1, Klen - 1):
                if mean_score[k] > 0 and mean_score[k] >= mean_score[k - 1] and mean_score[k] >= mean_score[k + 1]:
                    # require interior local max; support fraction at this offset
                    sup_frac = float(np.mean((prof[:, k] > 0) & (mags[:, k] > tau)))
                    cand.append({
                        "offset_px": float(offs[k]),
                        "mean_score_over_tau": float(mean_score[k] / max(tau, 1e-9)),
                        "support_frac": sup_frac,
                    })
            cand.sort(key=lambda z: -z["mean_score_over_tau"])
            cand = cand[:5]
        else:
            cand = []
        st = stats.get(e, {})
        out["edges"][ename] = {
            "candidates": cand,
            "selected_delta_px": st.get("delta"),
            "selected_sigma_px": st.get("sigma"),
            "support_at_pred": st.get("support"),
            "valid_ratio_at_pred": st.get("valid_ratio"),
            "n_at_pred": st.get("n"),
            "face_delta_px": row_edge_delta(st),
        }
    return out


def row_edge_delta(st):
    return st.get("delta")
