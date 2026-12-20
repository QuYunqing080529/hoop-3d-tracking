#!/usr/bin/env python3
"""T14: depth-consistency gate on top of the unchanged T9b tracker (B only).

track_once is called exactly as before. After each refinement we decide
whether to ADOPT the pose:
  project corners to depth coords (/3), shrink quad 8% toward its centroid,
  sample 200 points uniformly, compare Z_obs with Z_pred from the pose.
Fail -> keep previous pose, INVALID, local reason 14 (DEPTH_MISMATCH).
10 consecutive fails -> loss; pose frozen, remaining frames diagnostic only.
"""
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
import rosbag2_py
from hoop_interfaces.msg import HoopObservation, HoopState

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et          # noqa: E402  (read-only use)
import t12_segment as t12        # noqa: E402

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T14"
BAG = ("/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
       "Stream_20261204_233735_531/recording.mcap")
BAGINFO = BASE + "/data/baginfo/Stream_20261204_233735_531.json"
SEED_CLICKS = BASE + "/data/frames/233735_531/clicks_E.json"
VAL_CLICKS = BASE + "/data/frames/233735_531/clicks_B.json"
MAX_FRAMES = 300
SUPPORT_THR = 0.45
RIM_D = np.array([0.525, 0.150, 0.3505], np.float64)
BASE_FRAME = "base_link"
DEPTH_MISMATCH = 14
N_SAMPLES = 200
SHRINK = 0.08
DZ_TOL = 0.15
VALID_MIN = 0.50
CONS_MIN = 0.60
PLANE_TOL = 0.25
STOP_FAILS = 10
PROBE_FRAMES = [79, 150, 225, 294]
CORNER_NAMES = ["TL", "TR", "BR", "BL"]


def expected_z(u, v, R, t, K):
    n = R[:, 2]
    d = np.array([(u - K[0, 2]) / K[0, 0],
                  (v - K[1, 2]) / K[1, 1], 1.0])
    den = float(np.dot(n, d))
    if abs(den) < 1e-9:
        return None
    return float(np.dot(n, t)) / den


def shrink_quad(q, frac=SHRINK):
    c = q.mean(axis=0)
    return c + (1.0 - frac) * (q - c)


def sample_quad(q, n=N_SAMPLES):
    rng = np.random.default_rng(0)

    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]
    a = abs(cross2(q[1] - q[0], q[2] - q[0])) / 2.0
    b = abs(cross2(q[2] - q[0], q[3] - q[0])) / 2.0
    n1 = int(round(n * a / (a + b))) if (a + b) > 1e-12 else n // 2
    n1 = min(max(n1, 0), n)
    n2 = n - n1
    out = []
    for tri, m in (((q[0], q[1], q[2]), n1), ((q[0], q[2], q[3]), n2)):
        if m == 0:
            continue
        u = rng.random(m)
        v = rng.random(m)
        s = np.sqrt(u)
        out.append((1 - s)[:, None] * tri[0] +
                   (s * (1 - v))[:, None] * tri[1] +
                   (s * v)[:, None] * tri[2])
    return np.vstack(out) if out else np.zeros((0, 2))


def depth_gate(depth, corners_color, pose, K):
    q = shrink_quad(np.asarray(corners_color, np.float64) / 3.0)
    pts = sample_quad(q)
    rvec, tvec = pose
    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))
    t = np.asarray(tvec).reshape(3)
    flags = np.zeros(len(pts), np.int8)   # 0 invalid, 1 consistent, 2 not
    zobs, zpred = [], []
    for i, (xd, yd) in enumerate(pts):
        xi = int(round(xd))
        yi = int(round(yd))
        if xi < 0 or yi < 0 or xi >= depth.shape[1] or yi >= depth.shape[0]:
            continue
        z = float(depth[yi, xi])
        if not (math.isfinite(z) and 0.5 < z < 5.0):
            continue
        u = (xd + 0.5) * 3.0 - 0.5
        v = (yd + 0.5) * 3.0 - 0.5
        zp = expected_z(u, v, R, t, K)
        if zp is None or not (0.1 < zp < 20.0):
            continue
        zobs.append(z)
        zpred.append(zp)
        flags[i] = 1
    n_valid = len(zobs)
    zobs = np.asarray(zobs)
    zpred = np.asarray(zpred)
    if n_valid:
        res = zobs - zpred
        consistent = np.abs(res) < DZ_TOL
        valid_idx = np.where(flags == 1)[0]
        for j, ii in enumerate(valid_idx):
            flags[ii] = 1 if consistent[j] else 2
        cons_frac = float(consistent.mean())
        dz_med = float(np.median(res[~consistent])) if (~consistent).any() else 0.0
        med_obs = float(np.median(zobs))
        med_pred = float(np.median(zpred))
        plane_dev = abs(med_obs - med_pred)
    else:
        cons_frac = 0.0
        dz_med = 0.0
        med_obs = med_pred = None
        plane_dev = float("inf")
    valid_frac = n_valid / float(N_SAMPLES)
    plane_perp = abs(float(np.dot(R[:, 2], t)))
    passed = (valid_frac >= VALID_MIN and cons_frac >= CONS_MIN and
              plane_dev <= PLANE_TOL)
    stat = {"n_valid": n_valid, "valid_frac": float(valid_frac),
            "consistent_frac": float(cons_frac), "dz_median": dz_med,
            "median_zobs": med_obs, "median_zpred": med_pred,
            "plane_dev": float(plane_dev), "plane_perp": plane_perp,
            "pass": bool(passed)}
    return stat, pts, flags


def publish_record(frames, rows, K, R_bc, t_bc, out_seg):
    if os.path.exists(out_seg):
        shutil.rmtree(out_seg)
    log = open(f"{OUT}/record_B.log", "w")
    rec = subprocess.Popen(
        ["ros2", "bag", "record", "-s", "mcap", "-o", out_seg,
         "/hoop/estimate", "/hoop/observation"],
        stdout=log, stderr=subprocess.STDOUT)
    time.sleep(3.0)
    rclpy.init()
    node = Node("t14_pub_B")
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                     history=HistoryPolicy.KEEP_LAST, depth=100)
    pub_o = node.create_publisher(HoopObservation, "/hoop/observation", qos)
    pub_s = node.create_publisher(HoopState, "/hoop/estimate", qos)
    deadline = time.time() + 10.0
    while time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if pub_o.get_subscription_count() > 0 and \
                pub_s.get_subscription_count() > 0:
            break
    time.sleep(0.5)
    last_valid = None
    for row in rows:
        idx = row["frame_index"]
        sec, ns = row["stamp"].split(".")
        stamp_sec, stamp_ns = int(sec), int(ns)
        obs = HoopObservation()
        obs.header.stamp.sec = stamp_sec
        obs.header.stamp.nanosec = stamp_ns
        obs.header.frame_id = frames[idx]["frame_id"]
        obs.frame_index = idx
        st = HoopState()
        st.header.stamp.sec = stamp_sec
        st.header.stamp.nanosec = stamp_ns
        st.header.frame_id = BASE_FRAME
        st.frame_index = idx
        st.position_std = float("nan")
        st.horizon_ms = 0.0
        c = np.asarray(row["corners"], np.float64)
        adopted = bool(row["adopted"])
        status = int(row["status"])
        reason = int(row["reason"])
        basis = (HoopState.BASIS_BOARD if status == HoopState.STATUS_MEASURED
                 else HoopState.BASIS_NONE)
        if status == HoopState.STATUS_MEASURED:
            R, _ = cv2.Rodrigues(np.asarray(row["pose"][0]).reshape(3, 1))
            p_cam = R @ RIM_D + np.asarray(row["pose"][1]).reshape(3)
            last_valid = R_bc @ p_cam + t_bc
        pos = last_valid if last_valid is not None else np.zeros(3)
        obs.processed = adopted
        obs.rim_found = False
        obs.board_corners = [float(v) for v in c.reshape(-1)] if adopted else [0.0] * 8
        obs.board_corner_status = [1 if adopted else 0] * 4
        obs.board_reproj_rms = float(row.get("rms") or 0.0)
        obs.support = float(row["support"]) if adopted else 0.0
        obs.depth_evidence = 2 if row["gate_pass"] else 0
        obs.depth_valid_ratio = float(row["valid_frac"])
        obs.depth_dz = float(row["dz_median"])
        obs.error_code = reason
        obs.error_detail = row["detail"]
        st.status = status
        st.basis = int(basis)
        st.reason = reason
        st.reason_detail = row["detail"]
        st.position.x = float(pos[0])
        st.position.y = float(pos[1])
        st.position.z = float(pos[2])
        pub_o.publish(obs)
        pub_s.publish(st)
        time.sleep(0.002)
    time.sleep(2.0)
    rec.send_signal(signal.SIGINT)
    try:
        rec.wait(timeout=20)
    except subprocess.TimeoutExpired:
        rec.kill()
        rec.wait()
    log.close()
    node.destroy_node()
    rclpy.shutdown()
    # verify
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=out_seg, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    n_obs = n_state = 0
    stamps = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/hoop/observation":
            n_obs += 1
            m = deserialize_message(data, HoopObservation)
            stamps.append((m.header.stamp.sec, m.header.stamp.nanosec))
        elif topic == "/hoop/estimate":
            n_state += 1
    src = [(int(r["stamp"].split(".")[0]), int(r["stamp"].split(".")[1]))
           for r in rows]
    info = {"n_obs": n_obs, "n_state": n_state, "n_rows": len(rows),
            "stamp_match": sorted(stamps) == sorted(src)}
    print(f"bag obs={n_obs} state={n_state} stamp_match={info['stamp_match']}",
          flush=True)
    return info


def make_figure(frames, depth, rows, K):
    tiles = []
    for f in PROBE_FRAMES:
        r = rows[f]
        key = tuple(int(x) for x in r["stamp"].split("."))
        dep = depth.get(key)
        c = np.asarray(r["corners"], np.float64)
        img = frames[f]["color"].copy()
        cv2.polylines(img, [np.vstack([c, c[0]]).astype(np.int32)],
                      True, (0, 255, 255), 2, cv2.LINE_AA)
        if f == 294:
            h = et.human_corners(VAL_CLICKS)
            cv2.polylines(img, [np.vstack([h, h[0]]).astype(np.int32)],
                          True, (0, 255, 0), 1, cv2.LINE_AA)
        txt = (f"f{f} {'PASS' if r['gate_pass'] else 'FAIL'} "
               f"v={r['valid_frac']:.2f} c={r['consistent_frac']:.2f} "
               f"dz={r['dz_median']:+.2f}")
        cv2.putText(img, txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(("rgb", img))
        if dep is None:
            d8 = np.zeros((240, 320, 3), np.uint8)
        else:
            norm = np.clip((dep - 0.5) / 3.0 * 255.0, 0, 255).astype(np.uint8)
            d8 = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
            stat, pts, flags = depth_gate(dep, c, r["pose"], K)
            for (xd, yd), fl in zip(pts, flags):
                col = (0, 255, 0) if fl == 1 else ((0, 0, 255) if fl == 2
                                                   else (128, 128, 128))
                cv2.circle(d8, (int(round(xd)), int(round(yd))), 1, col, -1)
            q = (c / 3.0).astype(np.int32)
            cv2.polylines(d8, [q], True, (0, 255, 255), 1, cv2.LINE_AA)
        dbig = cv2.resize(d8, (960, 720), interpolation=cv2.INTER_NEAREST)
        cv2.polylines(dbig, [np.vstack([c, c[0]]).astype(np.int32)],
                      True, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(dbig, "depth (m, turbo)", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(dbig, "depth (m, turbo)", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)
        tiles.append(("depth", dbig))
    sheet = np.zeros((4 * 360, 2 * 480, 3), np.uint8)
    for i, (kind, im) in enumerate(tiles):
        y, x = divmod(i, 2)
        sheet[y * 360:(y + 1) * 360, x * 480:(x + 1) * 480] = \
            cv2.resize(im, (480, 360))
    cv2.imwrite(f"{OUT}/depth_gate_frames.png", sheet)


def main():
    os.makedirs(OUT, exist_ok=True)
    frames, depth, tf = t12.read_bag(BAG, need_depth=True)
    K = et.K_from(json.load(open(BAGINFO)))
    R_bc, t_bc = t12.base_cam_transform(tf)
    hc = et.human_corners(SEED_CLICKS)
    rms0, rvec0, tvec0 = et.pnp(hc, K)
    pose = (np.asarray(rvec0, np.float64).reshape(3),
            np.asarray(tvec0, np.float64).reshape(3))
    p_e, tau = et.polarity_from_seed(frames[0]["gray"], K, pose)
    print(f"frames={len(frames)} depth={len(depth)} seed pnp={rms0:.4f} "
          f"p_e={p_e} tau={tau:.2f}", flush=True)

    rows = []
    fail_run = 0
    first_fail = None
    longest = 0
    stop_frame = None
    low45 = 0
    last_area = None
    for idx in range(min(MAX_FRAMES, len(frames))):
        fr = frames[idx]
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0)
        ok = bool(r.get("ok"))
        sup = float(r.get("support", 0.0))
        cand = r["pose"] if ok else pose
        key = tuple(int(x) for x in fr["stamp_text"].split("."))
        dep = depth.get(key)
        cand_corners = et.pose_to_corners(cand, K)
        if dep is None:
            gate = {"n_valid": 0, "valid_frac": 0.0,
                    "consistent_frac": 0.0, "dz_median": 0.0,
                    "median_zobs": None, "median_zpred": None,
                    "plane_dev": float("inf"), "plane_perp": 0.0,
                    "pass": False}
        else:
            gate, _, _ = depth_gate(dep, cand_corners, cand, K)
        passed = gate["pass"]
        if passed:
            fail_run = 0
            if ok:
                pose = cand
                adopted = True
            else:
                adopted = False
        else:
            fail_run += 1
            longest = max(longest, fail_run)
            if first_fail is None:
                first_fail = idx
            adopted = False
        corners = et.pose_to_corners(pose, K)
        vis = t12.visible_ratio(corners)
        if sup < SUPPORT_THR:
            low45 += 1
        else:
            low45 = 0
        x_out = bool(np.any(corners[:, 0] < 0) or
                     np.any(corners[:, 0] > 959) or
                     np.any(corners[:, 1] < 0) or
                     np.any(corners[:, 1] > 719))
        area = abs(float(cv2.contourArea(corners.astype(np.float32))))
        area_jump = (last_area is not None and last_area > 1.0 and
                     abs(area - last_area) / last_area > 0.50)
        last_area = area
        if not passed:
            status, reason = HoopState.STATUS_INVALID, DEPTH_MISMATCH
            detail = "DEPTH_MISMATCH"
        elif not ok:
            status, reason = HoopState.STATUS_INVALID, HoopState.REASON_NO_BOARD
            detail = "tracking failed"
        elif low45 >= 2:
            status, reason = HoopState.STATUS_INVALID, HoopState.REASON_NO_BOARD
            detail = "support low / tracking lost"
        elif x_out or area_jump:
            status, reason = HoopState.STATUS_INVALID, HoopState.REASON_DEGENERATE
            detail = "corners outside / area jump"
        else:
            status, reason = HoopState.STATUS_MEASURED, HoopState.REASON_NONE
            detail = ""
        rows.append({
            "frame_index": idx, "stamp": fr["stamp_text"], "ok": ok,
            "adopted": adopted, "support": sup, "visible_ratio": float(vis),
            "corners": np.asarray(corners, np.float64).tolist(),
            "pose": [np.asarray(pose[0], np.float64).reshape(3).tolist(),
                     np.asarray(pose[1], np.float64).reshape(3).tolist()],
            "iterations": int(r.get("iterations", 0)), "rms": r.get("rms"),
            "n_valid": int(r.get("n_valid", 0)),
            "edges": {et.EDGE_NAMES[int(k)]: {"delta": v.get("delta")}
                      for k, v in (r.get("edges") or {}).items()},
            "gate_pass": passed,
            "valid_frac": gate["valid_frac"],
            "consistent_frac": gate["consistent_frac"],
            "dz_median": gate["dz_median"],
            "median_zobs": gate["median_zobs"],
            "median_zpred": gate["median_zpred"],
            "plane_dev": gate["plane_dev"],
            "plane_perp": gate["plane_perp"],
            "status": int(status), "reason": int(reason), "detail": detail,
        })
        if idx % 20 == 0 or not passed:
            print(f"f{idx} ok={ok} sup={sup:.3f} gate={passed} "
                  f"v={gate['valid_frac']:.3f} c={gate['consistent_frac']:.3f} "
                  f"dz={gate['dz_median']:+.3f} adopted={adopted} "
                  f"status={int(status)}", flush=True)
        if fail_run >= STOP_FAILS:
            stop_frame = idx
            print(f"DEPTH LOSS stop at f{idx} ({fail_run} consecutive fails)",
                  flush=True)
            break

    # diagnostic rows after the stop: frozen pose, no track_once
    if stop_frame is not None:
        for idx in range(len(rows), MAX_FRAMES):
            fr = frames[idx]
            key = tuple(int(x) for x in fr["stamp_text"].split("."))
            dep = depth.get(key)
            corners = et.pose_to_corners(pose, K)
            if dep is None:
                gate = {"n_valid": 0, "valid_frac": 0.0,
                        "consistent_frac": 0.0, "dz_median": 0.0,
                        "median_zobs": None, "median_zpred": None,
                        "plane_dev": float("inf"), "plane_perp": 0.0,
                        "pass": False}
            else:
                gate, _, _ = depth_gate(dep, corners, pose, K)
            rows.append({
                "frame_index": idx, "stamp": fr["stamp_text"], "ok": False,
                "adopted": False, "support": 0.0,
                "visible_ratio": float(t12.visible_ratio(corners)),
                "corners": np.asarray(corners, np.float64).tolist(),
                "pose": [np.asarray(pose[0], np.float64).reshape(3).tolist(),
                         np.asarray(pose[1], np.float64).reshape(3).tolist()],
                "iterations": 0, "rms": None, "n_valid": 0, "edges": {},
                "gate_pass": gate["pass"],
                "valid_frac": gate["valid_frac"],
                "consistent_frac": gate["consistent_frac"],
                "dz_median": gate["dz_median"],
                "median_zobs": gate["median_zobs"],
                "median_zpred": gate["median_zpred"],
                "plane_dev": gate["plane_dev"],
                "plane_perp": gate["plane_perp"],
                "status": int(HoopState.STATUS_INVALID),
                "reason": DEPTH_MISMATCH,
                "detail": f"pose frozen after depth loss at f{stop_frame}",
            })

    row294 = rows[294]
    hcv = et.human_corners(VAL_CLICKS)
    c294 = np.asarray(row294["corners"], np.float64)
    err = np.linalg.norm(c294 - hcv, axis=1)
    val = {"frame": 294, "mean_px": float(err.mean()),
           "max_px": float(err.max()), "errors_px": err.tolist(),
           "pass": bool(err.mean() <= 2.0),
           "tracked": c294.tolist(), "human": hcv.tolist(),
           "pose": row294["pose"], "frozen": row294["detail"].startswith("pose frozen")}

    bag_info = publish_record(frames, rows, K, R_bc, t_bc,
                              f"{OUT}/out_bag_B")
    make_figure(frames, depth, rows, K)

    gate_frames = [r for r in rows if r["frame_index"] <= (stop_frame if stop_frame is not None else 299)]
    n_pass = sum(1 for r in gate_frames if r["gate_pass"])
    last_adopted = max([r["frame_index"] for r in rows if r["adopted"]],
                       default=None)
    status_counts = {"MEASURED": 0, "INVALID": 0,
                     "DEPTH_MISMATCH": 0, "NO_BOARD": 0, "DEGENERATE": 0}
    for r in rows:
        if r["status"] == HoopState.STATUS_MEASURED:
            status_counts["MEASURED"] += 1
        else:
            status_counts["INVALID"] += 1
            if r["reason"] == DEPTH_MISMATCH:
                status_counts["DEPTH_MISMATCH"] += 1
            elif r["reason"] == HoopState.REASON_NO_BOARD:
                status_counts["NO_BOARD"] += 1
            elif r["reason"] == HoopState.REASON_DEGENERATE:
                status_counts["DEGENERATE"] += 1
    doc = {"segment": "B", "bag": BAG, "baginfo": BAGINFO,
           "seed_clicks": SEED_CLICKS, "seed_pnp_rms": float(rms0),
           "p_e": p_e, "tau": float(tau), "max_frames": MAX_FRAMES,
           "thresholds": {"valid_min": VALID_MIN, "cons_min": CONS_MIN,
                          "plane_tol": PLANE_TOL, "dz_tol": DZ_TOL,
                          "shrink": SHRINK, "n_samples": N_SAMPLES,
                          "stop_fails": STOP_FAILS},
           "rows": rows, "first_fail": first_fail,
           "longest_fail_run": longest, "stop_frame": stop_frame,
           "gate_pass_frames": n_pass,
           "validation_f294": val, "status_counts": status_counts,
           "bag": bag_info, "video": None}
    json.dump(doc, open(f"{OUT}/seg_B.json", "w"), indent=1)

    # report
    L = ["# T14：深度一致性判据（仅 B 段）", "",
         "## 0. 条件与判据", "",
         f"- bag：`{BAG}`；种子 `{SEED_CLICKS}` @ f0000，"
         f"PnP RMS {rms0:.4f} px，p_e={p_e}，tau={tau:.2f}。",
         "- 跟踪算法未改：仍调用 `t9_tracker.track_once(gray, pose, K, p_e, 6.0)`；"
         "采样/极性/δ_e/加权/τ/support 阈值/W/H/d 均未改。",
         f"- 运行 {len(rows)} 行（max_frames={MAX_FRAMES}）；跟踪在 "
         f"{'f' + str(stop_frame) if stop_frame is not None else '末尾'} 停止，"
         "之后只对冻结位姿做深度诊断、不再调用 track_once。"
         "support<0.40 停机未启用；唯一停机是深度判据连续 10 帧失败。",
         "- 深度判据：四角逐点 /3 投到深度图；四边形向质心 8% 内缩后"
         "按面积均匀采样 200 点；`0.5 < Z_obs < 5.0` 为有效；"
         "`|Z_obs - Z_pred| < 0.15 m` 为一致。",
         "- 判定：valid_frac≥0.50、consistent_frac≥0.60、"
         "|median(Z_obs)−板平面距离|≤0.25 m 三条同时满足。"
         "本实现把“板平面距离”按光轴 Z 语义取同批采样点 Z_pred 的中位数："
         "B 段板面斜视 53–60°，垂直平面距 |n·t|≈1.0–1.13 m 与光轴深度差 0.25–0.30 m，"
         "直接对比会在 f0 就误伤；`plane_perp` 仅作诊断保留。",
         "- 失败帧：不采纳该帧精修位姿，沿用上一帧，INVALID reason=14 "
         "(DEPTH_MISMATCH，msg 未改)；成功帧照常采纳，并把 valid_frac 写入 "
         "depth_valid_ratio、dz_median 写入 depth_dz、depth_evidence=2。", ""]

    L += ["## 1. 判据行为", "",
          f"- 判据通过的帧：{n_pass}/{len(gate_frames)}（至停止帧）；"
          f"首次失败：**f{first_fail if first_fail is not None else '—'}**；"
          f"最长连续失败：{longest} 帧；"
          f"10 帧停机：{'f' + str(stop_frame) if stop_frame is not None else '未触发'}。"]
    if first_fail is not None:
        rf = rows[first_fail]
        L.append(f"- 首次失败 f{first_fail}：valid {rf['valid_frac']:.3f}、"
                 f"consistent {rf['consistent_frac']:.3f}（<0.60）、"
                 f"dz_med {rf['dz_median']:+.3f} m、plane_dev "
                 f"{rf['plane_dev']:.3f} m。")
        L.append(f"- 最后一次采纳位姿：f{last_adopted}；停止前连续失败 "
                 f"{longest} 帧，f{stop_frame} 判丢失；f{stop_frame + 1}–299 "
                 "只对冻结位姿做诊断。")
    L += [
          f"- 状态统计（300 帧）：MEASURED {status_counts['MEASURED']}，"
          f"INVALID {status_counts['INVALID']}（DEPTH_MISMATCH "
          f"{status_counts['DEPTH_MISMATCH']}、NO_BOARD "
          f"{status_counts['NO_BOARD']}、DEGENERATE "
          f"{status_counts['DEGENERATE']}）。",
          f"- 录制：obs {bag_info['n_obs']}、state {bag_info['n_state']}、"
          f"stamp_match {bag_info['stamp_match']}。", ""]

    sample = list(range(0, 280, 15)) + [294]
    L += ["## 2. 每帧 valid_frac / consistent_frac / dz_median（20 帧抽样）", "",
          "| frame | valid | consistent | dz_med (m) | plane_dev (m) | pass | adopted | support | status |",
          "|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for f in sample:
        r = rows[f]
        stat = ("MEASURED" if r["status"] == HoopState.STATUS_MEASURED
                else f"INVALID/{r['reason']}")
        L.append(f"| {f} | {r['valid_frac']:.3f} | {r['consistent_frac']:.3f} | "
                 f"{r['dz_median']:+.3f} | {r['plane_dev']:.3f} | "
                 f"{'PASS' if r['gate_pass'] else 'FAIL'} | "
                 f"{int(r['adopted'])} | {r['support']:.3f} | {stat} |")
    L += ["", "（adopted=1 表示该帧精修位姿被采用；停止后帧为冻结位姿诊断值。）", ""]

    L += ["## 3. f294 位姿与逐角误差", "",
          f"- 位姿 rvec={np.round(np.asarray(val['pose'][0]), 4).tolist()}，"
          f"tvec={np.round(np.asarray(val['pose'][1]), 4).tolist()}"
          + (f"（f{last_adopted} 冻结值）" if val["frozen"] else "") + "。",
          f"- f294 gate：valid {row294['valid_frac']:.3f}、consistent "
          f"{row294['consistent_frac']:.3f}、dz_med {row294['dz_median']:+.3f} m、"
          f"{'PASS' if row294['gate_pass'] else 'FAIL'}"
          + ("（冻结位姿）" if val["frozen"] else "") + "。",
          "", "| 角 | 跟踪 u,v | 人工 u,v | 误差 px |",
          "|---|---|---|---:|"]
    for i, name in enumerate(CORNER_NAMES):
        L.append(f"| {name} | ({c294[i,0]:.1f}, {c294[i,1]:.1f}) | "
                 f"({hcv[i,0]:.1f}, {hcv[i,1]:.1f}) | {err[i]:.2f} |")
    L += ["", f"- 逐角 **mean {val['mean_px']:.2f} px，max {val['max_px']:.2f} px**"
          f"（验收 mean≤2 px）：**{'通过' if val['pass'] else '未通过'}**。", ""]

    L += ["## 4. 图", "",
          f"- `{OUT}/depth_gate_frames.png`：f79/f150/f225/f294 的 RGB 跟踪叠加"
          "（黄框；f294 另画人工绿框）与深度伪彩（turbo，0.5–3.5 m；"
          "采样点绿=一致、红=不一致、灰=无效）。", ""]

    L += ["## 5. 结论", ""]
    if val["pass"]:
        L.append("**判据保住了 f294：mean "
                 f"{val['mean_px']:.2f} px ≤2 px。** 首次深度失败 f"
                 f"{first_fail}，位姿未被漂移帧带走。")
    else:
        L.append(f"**按验收口径，判据没有保住 f294：mean "
                 f"{val['mean_px']:.2f} px >2 px。** 判据本身在 f{first_fail} "
                 f"首次触发、f{stop_frame} 连续 {longest} 帧失败后判丢失；"
                 f"最后一次采纳位姿在 f{last_adopted}，f294 是冻结位姿，"
                 "无法覆盖继续移动的画面。按约定不调阈值，停在此处。"
                 "（首次失败落在 f150–f225 的漂移窗口内，说明深度判据确实"
                 "在漂移处报警；但冻结位姿不是 f294 的有效跟踪。）")
    L.append("")

    open(f"{OUT}/report_B.md", "w").write("\n".join(L) + "\n")
    print("wrote", f"{OUT}/report_B.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
