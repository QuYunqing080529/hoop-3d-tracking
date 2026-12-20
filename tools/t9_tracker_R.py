#!/usr/bin/env python3
"""Independent right-edge outer recapture module (G3b-R / G3b_R_cont).

Imported read-only C1 tracker: tools/t9_tracker.py (697 lines, SHA256
ee9414cc1f78d43844592aadd315d2031ffee88c711f0d4f619163ece039d73b).
Right-edge logic is isolated here; t9_tracker.py is never modified.
No human clicks enter hypothesis generation, identity checks, selection or solve.
"""
import json
import math
import os
import sys

import cv2
import numpy as np

BASE = "/mnt/f/bigtask"
sys.path.insert(0, os.path.join(BASE, "tools"))
import t9_tracker as et

W = et.W          # 1.050 m
H = et.H          # 0.750 m
D_RIM = np.array([0.525, 0.150, 0.3505], float)
EDGES = ["top", "right", "bottom", "left"]
RIGHT = 1

# Independent switch: "off" keeps C1 behaviour; others enable right recapture.
MODES = ("off", "0mm_visible", "R_visible", "R_full")
MODE = "off"
OFFSETS_MM = [0.0, 36.0, 40.0]
P_E = [1, 1, 1, 1]
WINDOW = 6.0
HALF_NARROW = 3.0
C_CAUCHY = 2.0
MAX_ITER = 8
LAM0 = 1e-3
D_STEP = 0.25
HUBER_K = 1.345
INLIER_TOL = 1.5


def set_mode(mode):
    """Independent switch for right-edge recapture."""
    global MODE
    if mode not in MODES:
        raise ValueError(f"unknown right recapture mode: {mode}")
    MODE = mode
    return MODE


def human_reference(clicks_rel, K):
    path = os.path.join(BASE, clicks_rel)
    hc = et.human_corners(path)
    rms, rv, tv = et.pnp(hc, K)
    return hc, (np.asarray(rv, float), np.asarray(tv, float)), float(rms)


def hoop_center(pose):
    rv, tv = pose
    R, _ = cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))
    t = np.asarray(tv, float).reshape(3)
    return R @ D_RIM + t


def pose_metrics(pose, K, hc_clicks, hp):
    corners = np.asarray(et.pose_to_corners(pose, K), float)
    err = np.linalg.norm(corners - hc_clicks, axis=1)
    dc = (hoop_center(pose) - hoop_center(hp)) * 1000.0
    return {
        "corners": corners.tolist(),
        "corner_errors_px": [float(x) for x in err],
        "corner_mean_px": float(err.mean()),
        "corner_max_px": float(err.max()),
        "hoop_diff_mm": float(np.linalg.norm(dc)),
        "hoop_diff_xyz_mm": [float(x) for x in dc],
    }


def baseline_c1(gray, g1_pose, K):
    return et.track_once(gray, g1_pose, K, P_E, window=WINDOW,
                         max_iter=MAX_ITER, c=C_CAUCHY)


# ------------------------- geometry / line fitting -------------------------

def shifted_right(pose, K, offset_mm):
    pts3, ids, proj0, normals0 = et.edge_geometry(pose, K)
    idx = np.where(ids == RIGHT)[0]
    ts = (np.arange(40, dtype=np.float64) + 0.5) / 40.0
    x = W + offset_mm / 1000.0
    pts3s = np.array([[x, H * (1.0 - t), 0.0] for t in ts], float)
    proj = et.project(pose, K, pts3s)
    return proj, normals0[idx], pts3s


def _tls_line(P, w=None):
    if w is None:
        w = np.ones(len(P))
    w = w / w.sum()
    mu = (P * w[:, None]).sum(axis=0)
    X = P - mu
    cov = (X * w[:, None]).T @ X
    ev, evec = np.linalg.eigh(cov)
    n = evec[:, 0]
    return n, -float(n @ mu)


def huber_line_fit(P):
    """Huber IRLS total least-squares line; returns unit normal n and c."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return None
    n, c = _tls_line(P)
    for _ in range(30):
        r = P @ n + c
        sig = max(1.4826 * float(np.median(np.abs(r))), 0.25)
        th = HUBER_K * sig
        w = np.where(np.abs(r) <= th, 1.0,
                     th / np.maximum(np.abs(r), 1e-12))
        n, c = _tls_line(P, w)
    n = n / np.linalg.norm(n)
    return n, c / np.linalg.norm(n)


def sample_narrow(pose, K, offset_mm, gx, gy, mag, tau):
    """Project X=W+offset; within +/-3px find nearest qualified (+polarity)
    local peak at each of 40 samples. Records negative-polarity/bevel peaks and
    ambiguity."""
    proj, normals, _ = shifted_right(pose, K, offset_mm)
    h, w = mag.shape
    offs = np.arange(-HALF_NARROW, HALF_NARROW + 1e-9, D_STEP)
    rows = []
    for i, (p, n) in enumerate(zip(proj, normals)):
        rec = {"sample": i, "proj": [float(p[0]), float(p[1])],
               "normal": [float(n[0]), float(n[1])],
               "qualified": False, "ambiguous": False,
               "q": None, "delta": None, "mag": None, "signed": None,
               "n_positive_peaks": 0, "n_negative_peaks": 0,
               "bevel_negative_excluded": False}
        if not (0 <= p[0] < w - 1 and 0 <= p[1] < h - 1):
            rows.append(rec)
            continue
        pos = p[None, :] + offs[:, None] * n[None, :]
        gxs = et.bilinear(gx, pos[:, 0], pos[:, 1])
        gys = et.bilinear(gy, pos[:, 0], pos[:, 1])
        mm = et.bilinear(mag, pos[:, 0], pos[:, 1])
        signed = gxs * n[0] + gys * n[1]
        pos_peaks = []
        neg_peaks = []
        for k in range(1, len(offs) - 1):
            # subpixel peak position
            v0, v1, v2 = signed[k - 1], signed[k], signed[k + 1]
            den = v0 - 2 * v1 + v2
            d = offs[k]
            if abs(den) > 1e-12:
                d += 0.5 * (v0 - v2) / den * D_STEP
            if (signed[k] > 0 and signed[k] >= signed[k - 1]
                    and signed[k] >= signed[k + 1] and mm[k] >= tau):
                pos_peaks.append({"delta": float(d), "mag": float(mm[k]),
                                  "signed": float(signed[k])})
            if (signed[k] < 0 and signed[k] <= signed[k - 1]
                    and signed[k] <= signed[k + 1] and mm[k] >= tau):
                neg_peaks.append({"delta": float(d), "mag": float(mm[k]),
                                  "signed": float(signed[k])})
        rec["n_positive_peaks"] = len(pos_peaks)
        rec["n_negative_peaks"] = len(neg_peaks)
        rec["bevel_negative_excluded"] = len(neg_peaks) > 0
        if pos_peaks:
            pos_peaks.sort(key=lambda z: abs(z["delta"]))
            best = pos_peaks[0]
            # ambiguity: a second comparable positive peak inside the band
            amb = any(abs(z["delta"] - best["delta"]) < 1.0 and
                      z["mag"] >= 0.5 * best["mag"]
                      for z in pos_peaks[1:])
            rec["qualified"] = True
            rec["ambiguous"] = bool(amb)
            rec["delta"] = best["delta"]
            rec["mag"] = best["mag"]
            rec["signed"] = best["signed"]
            q = p + best["delta"] * n
            rec["q"] = [float(q[0]), float(q[1])]
        rows.append(rec)
    return rows, proj, normals


def dark_band_stats(gray, line, proj, normals, sample_indices):
    n, c = line
    n2 = float(n @ n)
    inward_means = []
    outward_means = []
    diffs = []
    for i in sample_indices:
        p = proj[i]
        nrm = normals[i]
        q = p - ((n @ p + c) / n2) * n
        iv, ov = [], []
        for dist in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]:
            pin = q - dist * nrm
            pout = q + dist * nrm
            iv.append(float(et.bilinear(gray,
                                        np.array([pin[0]]),
                                        np.array([pin[1]]))[0]))
            ov.append(float(et.bilinear(gray,
                                        np.array([pout[0]]),
                                        np.array([pout[1]]))[0]))
        im = float(np.mean(iv))
        om = float(np.mean(ov))
        inward_means.append(im)
        outward_means.append(om)
        diffs.append(im - om)
    im = np.asarray(inward_means)
    df = np.asarray(diffs)
    frac = float(np.mean((im < 120.0) & (df < -15.0))) if len(im) else 0.0
    return {
        "inward_mean_median": float(np.median(inward_means))
        if inward_means else None,
        "outward_mean_median": float(np.median(outward_means))
        if outward_means else None,
        "diff_median": float(np.median(diffs)) if diffs else None,
        "continuous_dark_fraction": frac,
    }

def make_hypothesis(gray, blur, gx, gy, mag, tau, pose, K, offset_mm):
    rows, proj, normals = sample_narrow(pose, K, offset_mm, gx, gy, mag, tau)
    # identity/fit inputs exclude position-ambiguous points
    fit_rows = [r for r in rows if r["qualified"] and not r["ambiguous"]]
    pts = np.array([r["q"] for r in fit_rows], float)
    hyp = {
        "offset_mm": float(offset_mm),
        "n_samples": 40,
        "n_qualified": int(sum(r["qualified"] for r in rows)),
        "n_ambiguous_excluded": int(sum(
            r["qualified"] and r["ambiguous"] for r in rows)),
        "n_bevel_negative_excluded": int(sum(
            r["bevel_negative_excluded"] for r in rows)),
        "fit_ok": False,
        "line": None,
        "n_fit_points": int(len(fit_rows)),
        "n_inliers": 0,
        "inlier_samples": [],
        "inlier_indices": [],
        "inlier_density": 0.0,
        "coverage_span_fraction": 0.0,
        "coverage_span_mm": 0.0,
        "coverage_span_px": 0.0,
        "angle_deg": None,
        "rms_inlier_px": None,
        "gradient": {},
        "dark_band": {},
        "identity": {"pass": False, "checks": {}, "reject_reasons": []},
        "rows": rows,
    }
    if len(pts) < 4:
        hyp["identity"]["reject_reasons"] = ["fewer_than_4_points_for_huber"]
        return hyp
    line = huber_line_fit(pts)
    if line is None:
        hyp["identity"]["reject_reasons"] = ["huber_fit_failed"]
        return hyp
    n, c = line
    # orient normal outward consistent with projected right edge outward normal
    mean_nrm = np.mean([normals[r["sample"]] for r in fit_rows], axis=0)
    if float(n @ mean_nrm) < 0:
        n, c = -n, -c
    line = (n, c)
    r = pts @ n + c
    inl = np.abs(r) <= INLIER_TOL
    idxs = [fit_rows[j]["sample"] for j in range(len(fit_rows)) if inl[j]]
    n_inl = int(inl.sum())
    hyp["fit_ok"] = True
    hyp["line"] = {"a": float(n[0]), "b": float(n[1]), "c": float(c)}
    hyp["n_inliers"] = n_inl
    hyp["inlier_samples"] = idxs
    hyp["inlier_indices"] = idxs
    hyp["rms_inlier_px"] = float(np.sqrt(np.mean(r[inl] ** 2))) if n_inl else None
    # projected edge tangent
    tang = proj[-1] - proj[0]
    tang /= max(np.linalg.norm(tang), 1e-12)
    lt = np.array([-n[1], n[0]])
    hyp["angle_deg"] = float(np.degrees(np.arccos(
        min(1.0, abs(float(np.dot(lt, tang)))))))
    if idxs:
        s0, s1 = min(idxs), max(idxs)
        span_n = s1 - s0 + 1
        hyp["coverage_span_fraction"] = float(span_n / 40.0)
        hyp["coverage_span_mm"] = float(span_n / 40.0 * H * 1000.0)
        # range along fitted line tangent among inlier points
        P_in = np.array([fit_rows[j]["q"] for j in range(len(fit_rows))
                         if inl[j]], float)
        ts = P_in @ lt
        hyp["coverage_span_px"] = float(ts.max() - ts.min())
        hyp["inlier_density"] = float(n_inl / span_n)
    mags = [fit_rows[j]["mag"] for j in range(len(fit_rows)) if inl[j]]
    signs = [fit_rows[j]["signed"] for j in range(len(fit_rows)) if inl[j]]
    hyp["gradient"] = {
        "median_mag_inliers": float(np.median(mags)) if mags else None,
        "median_signed_inliers": float(np.median(signs)) if signs else None,
        "positive_signed_fraction": float(np.mean(
            np.asarray(signs) > 0)) if signs else 0.0,
    }
    hyp["dark_band"] = dark_band_stats(
        gray, line, proj, normals, idxs) if idxs else {}
    ch = {
        "at_least_8_inliers": n_inl >= 8,
        "coverage_span_min_0.35": hyp["coverage_span_fraction"] >= 0.35,
        "inlier_density_min_0.5": hyp["inlier_density"] >= 0.5,
        "direction_angle_le_3deg": hyp["angle_deg"] is not None
        and hyp["angle_deg"] <= 3.0,
        "inlier_rms_le_1.0px": hyp["rms_inlier_px"] is not None
        and hyp["rms_inlier_px"] <= 1.0,
        "dark_band_fraction_ge_0.65": hyp["dark_band"].get(
            "continuous_dark_fraction", 0.0) >= 0.65,
        "dark_band_contrast_le_-25": hyp["dark_band"].get(
            "diff_median", 0.0) is not None
        and hyp["dark_band"].get("diff_median", 0.0) <= -25.0,
        "positive_polarity": hyp["gradient"].get(
            "positive_signed_fraction", 0.0) >= 0.9,
    }
    reasons = [k for k, v in ch.items() if not v]
    hyp["identity"] = {"pass": len(reasons) == 0, "checks": ch,
                       "reject_reasons": reasons}
    return hyp


def select_hypothesis(hyps):
    """Passing-identity hypotheses ranked by inlier votes; ties keep earlier."""
    passing = [h for h in hyps if h["fit_ok"] and h["identity"]["pass"]]
    if not passing:
        return None, "no_hypothesis_passed_identity"
    best = passing[0]
    for h in passing[1:]:
        if h["n_inliers"] > best["n_inliers"]:
            best = h
    return best, None


def line_point_distance_params(line):
    n, c = line
    return np.array([-c * n[0], -c * n[1]], float), n / np.linalg.norm(n)


def compare_second_line(pose, K, selected, other):
    n_s = np.array([selected["line"]["a"], selected["line"]["b"]], float)
    c_s = selected["line"]["c"]
    n_o = np.array([other["line"]["a"], other["line"]["b"]], float)
    c_o = other["line"]["c"]
    # common sample span
    in_s = set(selected["inlier_samples"])
    in_o = set(other["inlier_samples"])
    common = sorted(in_s & in_o)
    if not common:
        common = list(range(40))
    # points on selected line closest to its projected samples
    proj_s, normals_s, _ = shifted_right(pose, K, selected["offset_mm"])
    q_s = []
    for i in common:
        p = proj_s[i]
        q_s.append(p - ((n_s @ p + c_s) / (n_s @ n_s)) * n_s)
    q_s = np.asarray(q_s, float)
    # signed distance of selected-line points to other line along other normal
    signed_vals = q_s @ n_o + c_o
    # other outward > selected means q_s is inside other line -> negative
    actual_signed_outward = -float(np.median(signed_vals))
    # expected projected separation for offset difference
    p_s, _, _ = shifted_right(pose, K, selected["offset_mm"])
    p_o, _, _ = shifted_right(pose, K, other["offset_mm"])
    exp_vals = []
    for i in common:
        d = p_o[i] - p_s[i]
        exp_vals.append(float(d @ n_s))
    expected = float(np.median(exp_vals))
    ratio = abs(actual_signed_outward) / max(abs(expected), 1e-9)
    expected_sign = 1.0 if other["offset_mm"] > selected["offset_mm"] else -1.0
    ordering_ok = bool(np.sign(actual_signed_outward) == np.sign(expected_sign))
    spacing_ok = bool(0.5 <= ratio <= 1.5)
    return {
        "other_offset_mm": float(other["offset_mm"]),
        "other_n_inliers": int(other["n_inliers"]),
        "other_identity_pass": bool(other["identity"]["pass"]),
        "common_samples": common,
        "n_common_samples": len(common),
        "actual_signed_outward_px": float(actual_signed_outward),
        "expected_signed_outward_px": float(expected),
        "spacing_ratio": float(ratio),
        "ordering_ok": ordering_ok,
        "spacing_ok": spacing_ok,
        "consistent": bool(ordering_ok and spacing_ok),
        "role": "outer" if other["offset_mm"] > selected["offset_mm"] + 1e-6
        else "inner",
    }


def target_from_selected(selected, variant):
    line = (np.array([selected["line"]["a"], selected["line"]["b"]],
                     float), float(selected["line"]["c"]))
    if variant == "full":
        active = list(range(40))
    else:
        active = sorted(selected["inlier_samples"])
    rows = {int(r["sample"]): r for r in selected["rows"]}
    return {
        "selected_offset_mm": float(selected["offset_mm"]),
        "selected_n_inliers": int(selected["n_inliers"]),
        "line": line,
        "active_samples": active,
        "rows": rows,
        "variant": variant,
        "bevel_negative_excluded": int(selected["n_bevel_negative_excluded"]),
        "ambiguous_excluded": int(selected["n_ambiguous_excluded"]),
    }


def build_active_measurement(pose, K, target, gx, gy, mag):
    """Other edges: standard C1 sample_signed; right edge: bound outer target."""
    m = et.sample_signed(pose, K, gx, gy, mag, P_E, WINDOW)
    valid = m["valid"]
    # other edges standard
    other_idx = np.where(valid & (m["ids"] != RIGHT))[0]
    pts3_o = m["pts3"][other_idx]
    ids_o = m["ids"][other_idx]
    nrm_o = m["normals"][other_idx]
    p_o = m["proj"][other_idx] + \
        m["deltas"][other_idx][:, None] * nrm_o
    # model right edge samples
    pts3_all, ids_all, proj_all, nrm_all = et.edge_geometry(pose, K)
    ridx = np.where(ids_all == RIGHT)[0]
    pts3_r = pts3_all[ridx]
    proj_r = proj_all[ridx]
    nrm_r = nrm_all[ridx]
    n_t, c_t = target["line"]
    right_pts3, right_ids, right_nrm, right_pobs = [], [], [], []
    right_active_samples = []
    target_deltas = []
    dup_excluded = []
    for k in target["active_samples"]:
        p = proj_r[k]
        nm = nrm_r[k]
        if target["variant"] == "full":
            den = float(n_t @ nm)
            if abs(den) < 1e-6:
                continue
            delta = -(float(n_t @ p) + c_t) / den
            pobs = p + delta * nm
            target_deltas.append(float(delta))
        else:
            row = target["rows"][k]
            if row["q"] is None:
                continue
            pobs = np.asarray(row["q"], float)
            target_deltas.append(float(np.dot(pobs - p, nm)))
        # duplicate peak guard: same peak may not serve two constraints
        if len(p_o):
            dist = np.linalg.norm(p_o - pobs[None, :], axis=1)
            if np.any(dist <= 2.0):
                dup_excluded.append(int(k))
                continue
        right_pts3.append(pts3_r[k])
        right_ids.append(RIGHT)
        right_nrm.append(nm)
        right_pobs.append(pobs)
        right_active_samples.append(int(k))
    right_pts3 = np.asarray(right_pts3, float).reshape(-1, 3)
    right_ids = np.asarray(right_ids, int)
    right_nrm = np.asarray(right_nrm, float).reshape(-1, 2)
    right_pobs = np.asarray(right_pobs, float).reshape(-1, 2)
    pts3 = np.vstack([pts3_o, right_pts3])
    ids = np.concatenate([ids_o, right_ids])
    normals = np.vstack([nrm_o, right_nrm])
    p_obs = np.vstack([p_o, right_pobs])
    N_e = {e: int(np.sum(ids == e)) for e in range(4)}
    return {
        "pts3": pts3, "ids": ids, "normals": normals, "p_obs": p_obs,
        "N_e": N_e, "dup_excluded_samples": dup_excluded,
        "right_active_samples": right_active_samples,
        "n_right_active": int(len(right_ids)),
        "n_other_active": int(len(ids_o)),
        "target_deltas_median": float(np.median(target_deltas))
        if target_deltas else None,
    }


def _edge_res_stats(meas, tau):
    stats = et.edge_stats(meas, tau)
    return stats


def standard_rematch(pose, K, grad_maps, tau):
    blur, gx, gy, mag = grad_maps
    m = et.sample_signed(pose, K, gx, gy, mag, P_E, WINDOW)
    stats = et.edge_stats(m, tau)
    valid = m["valid"]
    ids_v = m["ids"][valid]
    deltas = m["deltas"]
    N = {e: int(np.sum(ids_v == e)) for e in range(4)}
    cost = et.cauchy_cost(deltas[valid], ids_v, N, C_CAUCHY) \
        if all(N[e] > 0 for e in range(4)) else None
    rms = float(np.sqrt(np.mean(deltas[valid] ** 2))) if valid.any() else None
    mean_w = {}
    if valid.any() and all(N[e] > 0 for e in range(4)):
        w = et.cauchy_weights(deltas[valid], ids_v, N, C_CAUCHY)
        for e in range(4):
            msk = ids_v == e
            mean_w[str(e)] = float(np.mean(w[msk])) if msk.any() else None
    else:
        for e in range(4):
            mean_w[str(e)] = None
    if valid.any():
        sup_ok = (m["peaks"][valid] > tau) & \
                 (np.abs(deltas[valid]) <= 2.0)
        support = float(sup_ok.mean())
    else:
        support = 0.0
    good = all(stats[e]["delta"] is not None and
               abs(stats[e]["delta"]) <= 2.0 for e in range(4))
    return {
        "pose": pose,
        "stats": {e: stats[e] for e in range(4)},
        "N": N,
        "n_valid": int(valid.sum()),
        "cost": cost,
        "rms": rms,
        "support": support,
        "good": bool(good),
        "ok": bool(valid.any() and good),
        "mean_cauchy_weights": mean_w,
        "valid_mask": valid.tolist(),
        "deltas": [float(x) if np.isfinite(x) else None for x in deltas],
        "ids": m["ids"].tolist(),
        "peaks": [float(x) if np.isfinite(x) else None
                  for x in m["peaks"]],
    }


def track_bound(gray, K, grad_maps, pose_init, tau, target):
    blur, gx, gy, mag = grad_maps
    pose = (np.asarray(pose_init[0], float).copy(),
            np.asarray(pose_init[1], float).copy())
    lam = LAM0
    accepted = 0
    cost_init = None
    cost_final = None
    exit_reason = "max_iter"
    rounds = []
    fail_reason = None
    for it in range(1, MAX_ITER + 1):
        act = build_active_measurement(pose, K, target, gx, gy, mag)
        N_e = act["N_e"]
        if any(N_e[e] < 5 for e in range(4)):
            fail_reason = "edge_has_fewer_than_5_active_points"
            exit_reason = "few_valid"
            cost_final = cost_init
            break
        r_old, _ = et.frozen_residuals(
            pose, K, act["pts3"], act["p_obs"], act["normals"])
        old_cost = et.cauchy_cost(r_old, act["ids"], N_e, C_CAUCHY)
        if cost_init is None:
            cost_init = old_cost
        try:
            step, w, cond, _, _ = et.frozen_solve(
                pose, K, act["pts3"], act["p_obs"], act["normals"],
                act["ids"], N_e, C_CAUCHY, lam)
        except np.linalg.LinAlgError:
            exit_reason = "singular"
            cost_final = old_cost
            break
        new_pose = (pose[0] + step[:3], pose[1] + step[3:])
        r_new, proj_new = et.frozen_residuals(
            new_pose, K, act["pts3"], act["p_obs"], act["normals"])
        R_new, _ = cv2.Rodrigues(np.asarray(new_pose[0]).reshape(3, 1))
        z_new = act["pts3"] @ R_new.T[:, 2] + new_pose[1][2]
        oob = (np.any(proj_new[:, 0] < 0)
               or np.any(proj_new[:, 0] > mag.shape[1] - 1)
               or np.any(proj_new[:, 1] < 0)
               or np.any(proj_new[:, 1] > mag.shape[0] - 1)
               or np.any(z_new <= 0.1))
        trial_cost = None if oob else et.cauchy_cost(
            r_new, act["ids"], N_e, C_CAUCHY)
        accepted_round = False
        if oob:
            lam *= 10.0
            exit_reason = "invalid_trial"
            cost_final = old_cost
        elif trial_cost < old_cost - 1e-7:
            pose = new_pose
            lam = max(1e-6, lam / 3.0)
            accepted += 1
            accepted_round = True
            cost_final = trial_cost
            if old_cost - trial_cost < 1e-4:
                exit_reason = "converged"
            else:
                exit_reason = "max_iter"
        else:
            lam *= 10.0
            exit_reason = "no_improvement"
            cost_final = old_cost
        edge_res = {}
        for e in range(4):
            msk = act["ids"] == e
            edge_res[str(e)] = (float(np.median(r_new[msk]))
                                if msk.any() else None)
        rounds.append({
            "iteration": it,
            "N_e": {str(k): int(v) for k, v in N_e.items()},
            "n_right_active": int(act["n_right_active"]),
            "dup_excluded_samples": act["dup_excluded_samples"],
            "step_norm": float(np.linalg.norm(step)),
            "step": [float(x) for x in step],
            "cost_before": float(old_cost),
            "trial_cost": None if trial_cost is None
            else float(trial_cost),
            "delta_cost": None if trial_cost is None
            else float(old_cost - trial_cost),
            "accepted": bool(accepted_round),
            "oob": bool(oob),
            "exit_after": exit_reason,
            "cond": float(cond),
            "edge_residual_median_px": edge_res,
            "mean_weight_by_edge": {
                str(e): float(np.mean(w[act["ids"] == e]))
                if np.any(act["ids"] == e) else None
                for e in range(4)},
        })
        if accepted_round and exit_reason == "converged":
            break
    # final active measurement at accepted pose
    final_act = build_active_measurement(pose, K, target, gx, gy, mag)
    Nf = final_act["N_e"]
    final_edges = {}
    if all(Nf[e] > 0 for e in range(4)):
        rf, _ = et.frozen_residuals(
            pose, K, final_act["pts3"], final_act["p_obs"],
            final_act["normals"])
        wf = et.cauchy_weights(rf, final_act["ids"], Nf, C_CAUCHY)
        for e in range(4):
            msk = final_act["ids"] == e
            final_edges[str(e)] = {
                "n": int(Nf[e]),
                "residual_median_px": float(np.median(rf[msk])),
                "residual_mean_abs_px": float(np.mean(np.abs(rf[msk]))),
                "mean_cauchy_weight": float(np.mean(wf[msk])),
                "weight_min": float(np.min(wf[msk])),
                "weight_max": float(np.max(wf[msk])),
            }
    rem = standard_rematch(pose, K, grad_maps, tau)
    return {
        "pose": [pose[0].tolist(), pose[1].tolist()],
        "iterations": int(len(rounds)),
        "accepted": int(accepted),
        "exit_reason": exit_reason,
        "fail_reason": fail_reason,
        "cost_init": None if cost_init is None else float(cost_init),
        "cost_final": None if cost_final is None else float(cost_final),
        "rounds": rounds,
        "final_active_edges": final_edges,
        "final_active_n_right": int(final_act["n_right_active"]),
        "final_active_dup_excluded": final_act["dup_excluded_samples"],
        "final_active_target_delta_median": final_act[
            "target_deltas_median"],
        "rematch": rem,
        "target": {
            "selected_offset_mm": target["selected_offset_mm"],
            "selected_n_inliers": target["selected_n_inliers"],
            "variant": target["variant"],
            "active_samples": target["active_samples"],
            "bevel_negative_excluded": target["bevel_negative_excluded"],
            "ambiguous_excluded": target["ambiguous_excluded"],
        },
    }


def compact_hypothesis(hyp, keep_rows=False):
    rec = {
        "offset_mm": float(hyp["offset_mm"]),
        "n_qualified": int(hyp["n_qualified"]),
        "n_ambiguous_excluded": int(hyp["n_ambiguous_excluded"]),
        "n_bevel_negative_excluded": int(
            hyp["n_bevel_negative_excluded"]),
        "fit_ok": bool(hyp["fit_ok"]),
        "line": hyp["line"],
        "n_fit_points": int(hyp["n_fit_points"]),
        "n_inliers": int(hyp["n_inliers"]),
        "inlier_samples": list(hyp["inlier_samples"]),
        "inlier_density": float(hyp["inlier_density"]),
        "coverage_span_fraction": float(hyp["coverage_span_fraction"]),
        "coverage_span_mm": float(hyp["coverage_span_mm"]),
        "coverage_span_px": float(hyp["coverage_span_px"]),
        "angle_deg": hyp["angle_deg"],
        "rms_inlier_px": hyp["rms_inlier_px"],
        "gradient": hyp["gradient"],
        "dark_band": hyp["dark_band"],
        "identity": hyp["identity"],
    }
    if keep_rows:
        rec["rows"] = hyp["rows"]
    return rec


def build_hypotheses(gray, grad_maps, pose, K, tau, offsets):
    blur, gx, gy, mag = grad_maps
    return [make_hypothesis(gray, blur, gx, gy, mag, tau, pose, K, off)
            for off in offsets]


def select_and_record(pose, K, hyps):
    """Return selected (identity-passing max votes), vote-only winner, and
    whether identity checks changed the decision."""
    selected, reason = select_hypothesis(hyps)
    fit_hyps = [h for h in hyps if h["fit_ok"]]
    vote_winner = None
    for h in fit_hyps:
        if vote_winner is None or h["n_inliers"] > vote_winner["n_inliers"]:
            vote_winner = h
    vote_off = None if vote_winner is None else float(vote_winner["offset_mm"])
    sel_off = None if selected is None else float(selected["offset_mm"])
    identity_changed = bool(vote_off != sel_off)
    return selected, {
        "selected_offset_mm": sel_off,
        "select_reason": reason,
        "vote_only_winner_offset_mm": vote_off,
        "vote_only_winner_n_inliers": (None if vote_winner is None
                                       else int(vote_winner["n_inliers"])),
        "final_winner_offset_mm": sel_off,
        "identity_changed_decision": identity_changed,
    }


def second_line_checks(pose, K, hyps, selected):
    if selected is None:
        return [], False
    checks = []
    for h in hyps:
        if (h is selected or not h["fit_ok"] or
                not h["identity"]["pass"]):
            continue
        checks.append(compare_second_line(pose, K, selected, h))
    checks.sort(key=lambda z: -z["other_n_inliers"])
    conflict = any(c["consistent"] and
                   c["other_n_inliers"] > selected["n_inliers"]
                   for c in checks)
    return checks, bool(conflict)


def common_region_compare(base_rem, cand_rem):
    out = {}
    base_valid = np.asarray(base_rem["valid_mask"], bool)
    cand_valid = np.asarray(cand_rem["valid_mask"], bool)
    base_ids = np.asarray(base_rem["ids"], int)
    for e in range(4):
        in_e = base_ids == e
        common_idx = np.where(in_e & base_valid & cand_valid)[0]
        if len(common_idx):
            bd = [base_rem["deltas"][i] for i in common_idx]
            cd = [cand_rem["deltas"][i] for i in common_idx]
            out[str(e)] = {
                "n_common": int(len(common_idx)),
                "base_median_px": float(np.median(bd)),
                "cand_median_px": float(np.median(cd)),
                "base_mean_abs_px": float(np.mean(np.abs(bd))),
                "cand_mean_abs_px": float(np.mean(np.abs(cd))),
            }
        else:
            out[str(e)] = {"n_common": 0}
    return out


def update_diagnostics(base_rem, cand_rem, res, selected):
    b_right_idx = set(i for i, (idv, v) in enumerate(
        zip(base_rem["ids"], base_rem["valid_mask"]))
        if idv == RIGHT and v)
    active_samples = set(res["target"]["active_samples"])
    b_right_samples = set(i % 40 for i in b_right_idx)
    missing = sorted(b_right_samples - active_samples)
    common = common_region_compare(base_rem, cand_rem)
    edge_d = {}
    for e in range(4):
        b = base_rem["stats"][e]
        c = cand_rem["stats"][e]
        edge_d[str(e)] = {
            "base_delta": b["delta"], "cand_delta": c["delta"],
            "base_n": b["n"], "cand_n": c["n"],
            "base_support": b["support"], "cand_support": c["support"],
        }
    return {
        "baseline_right_valid_n": int(len(b_right_idx)),
        "baseline_right_samples": sorted(b_right_samples),
        "candidate_active_right_n": int(res["final_active_n_right"]),
        "active_samples": sorted(active_samples),
        "missing_vs_baseline_n": len(missing),
        "missing_vs_baseline_samples": missing,
        "duplicate_excluded_samples": res["final_active_dup_excluded"],
        "bevel_negative_excluded": res["target"]["bevel_negative_excluded"],
        "ambiguous_excluded": res["target"]["ambiguous_excluded"],
        "base_rematch_cost": None if base_rem["cost"] is None
        else float(base_rem["cost"]),
        "cand_rematch_cost": None if cand_rem["cost"] is None
        else float(cand_rem["cost"]),
        "rematch_cost_delta": None if (
            base_rem["cost"] is None or cand_rem["cost"] is None)
        else float(cand_rem["cost"] - base_rem["cost"]),
        "common_visible_region": common,
        "rematch_edges": edge_d,
    }


def update_decision(base_rem, cand_rem, res, upd, selected):
    reasons = []
    checks = {}
    if res["exit_reason"] == "few_valid" or res["fail_reason"]:
        reasons.append("solver_few_valid")
    if res["final_active_n_right"] < 8:
        reasons.append("right_active_points_below_8")
    if upd["baseline_right_valid_n"] > 0:
        ratio = res["final_active_n_right"] / float(
            upd["baseline_right_valid_n"])
        checks["right_active_vs_baseline_ratio"] = ratio
        if ratio < 0.35:
            reasons.append("right_active_points_dropped_too_much")
    if len(upd["duplicate_excluded_samples"]) > 0:
        reasons.append("duplicate_peak_constraint_conflict")
    for e in ["2", "3"]:
        b_n = upd["rematch_edges"][e]["base_n"]
        c_n = upd["rematch_edges"][e]["cand_n"]
        checks[f"edge{e}_n_ratio"] = (c_n / b_n) if b_n else 0.0
        if b_n and c_n < 0.8 * b_n:
            reasons.append(f"edge{e}_points_dropped")
        cand_delta = upd["rematch_edges"][e]["cand_delta"]
        checks[f"edge{e}_cand_abs_delta"] = (
            abs(cand_delta) if cand_delta is not None else None)
        if cand_delta is not None and abs(cand_delta) > 1.5:
            reasons.append(f"edge{e}_residual_too_large")
        ae = res["final_active_edges"].get(e)
        if ae is not None and abs(ae["residual_median_px"]) > 1.0:
            reasons.append(f"active_edge{e}_residual_too_large")
        z = upd["common_visible_region"].get(e, {})
        if z.get("n_common", 0) > 0:
            checks[f"edge{e}_common_meanabs"] = [
                z["base_mean_abs_px"], z["cand_mean_abs_px"]]
            if z["cand_mean_abs_px"] > 2.0:
                reasons.append(f"edge{e}_common_region_residual_large")
    br = upd["rematch_edges"]["1"]["base_support"]
    cr = upd["rematch_edges"]["1"]["cand_support"]
    checks["right_support_delta"] = cr - br if (
        br is not None and cr is not None) else None
    if br is not None and cr is not None and cr < br - 0.10:
        reasons.append("right_support_collapsed")
    return {"pass": len(reasons) == 0, "checks": checks,
            "reject_reasons": reasons, "fallback_to_c1": len(reasons) > 0}


def right_recapture_frame(gray, grad_maps, pose_c1, K, tau,
                          mode=None, keep_rows=False):
    """Evaluate right-edge recapture at pose_c1.

    Does not modify pose_c1; returns a dict with the applied pose only when
    accepted. Rejected/no-candidate frames must fall back to C1 by caller.
    """
    eff = MODE if mode is None else mode
    if eff not in MODES:
        raise ValueError(f"unknown right recapture mode: {eff}")
    if eff == "off":
        return {"mode": eff, "enabled": False}
    offsets = [0.0] if eff == "0mm_visible" else list(OFFSETS_MM)
    variant = "full" if eff == "R_full" else "visible"
    hyps = build_hypotheses(gray, grad_maps, pose_c1, K, tau, offsets)
    selected, sel_rec = select_and_record(pose_c1, K, hyps)
    comp = [compact_hypothesis(h, keep_rows=keep_rows) for h in hyps]
    second, conflict = second_line_checks(pose_c1, K, hyps, selected)
    out = {
        "mode": eff,
        "enabled": True,
        "variant": variant,
        "offsets_evaluated_mm": offsets,
        "hypotheses": comp,
        "selected_offset_mm": sel_rec["selected_offset_mm"],
        "selected_n_inliers": (None if selected is None
                               else int(selected["n_inliers"])),
        "selected_line": None if selected is None else selected["line"],
        "selected_span_fraction": (None if selected is None
                                   else float(selected["coverage_span_fraction"])),
        "selected_span_mm": (None if selected is None
                             else float(selected["coverage_span_mm"])),
        "selected_inlier_samples": (None if selected is None
                                    else list(selected["inlier_samples"])),
        "selected_n_bevel_negative_excluded": (
            None if selected is None
            else int(selected["n_bevel_negative_excluded"])),
        "selected_n_ambiguous_excluded": (
            None if selected is None
            else int(selected["n_ambiguous_excluded"])),
        "selection": sel_rec,
        "second_line_checks": second,
        "evidence_conflict": conflict,
        "accepted": False,
        "fallback_to_c1": True,
        "fallback_reasons": [],
        "solver": None,
        "update_diagnostics": None,
        "update_decision": None,
        "applied_pose": None,
        "pose_for_next_frame": None,
        "keep_rows": bool(keep_rows),
    }
    if selected is None:
        out["fallback_reasons"] = [sel_rec["select_reason"] or
                                   "no_hypothesis_passed_identity"]
        return out
    target = target_from_selected(selected, variant)
    res = track_bound(gray, K, grad_maps, pose_c1, tau, target)
    base_rem = standard_rematch(pose_c1, K, grad_maps, tau)
    cand_rem = res["rematch"]
    upd = update_diagnostics(base_rem, cand_rem, res, selected)
    dec = update_decision(base_rem, cand_rem, res, upd, selected)
    reasons = list(dec["reject_reasons"])
    if conflict:
        reasons.append("evidence_conflict_second_line")
    accepted = (len(reasons) == 0)
    out.update({
        "accepted": bool(accepted),
        "fallback_to_c1": bool(not accepted),
        "fallback_reasons": ([] if accepted else
                             (reasons or ["update_rejected"])),
        "solver": res,
        "update_diagnostics": upd,
        "update_decision": dec,
        "applied_pose": [res["pose"][0], res["pose"][1]] if accepted
        else None,
        "pose_for_next_frame": [res["pose"][0], res["pose"][1]] if accepted
        else None,
    })
    return out
