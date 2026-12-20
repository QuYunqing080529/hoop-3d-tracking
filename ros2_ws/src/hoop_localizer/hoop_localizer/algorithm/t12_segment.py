#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""T12 segment: track, publish/record, validate, render one segment."""
import argparse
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
from sensor_msgs.msg import CompressedImage, Image
from tf2_msgs.msg import TFMessage

from hoop_interfaces.msg import HoopObservation, HoopState

import t9_tracker as et  # noqa: E402

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T12"
BASE_FRAME = "base_link"
CAM_FRAME = "camera_color_optical_frame"
REASON_NO_SEED = 14  # local semantic code; no msg change
BASE_R_CAM = np.array([[0.0, 0.0, 1.0],
                       [-1.0, 0.0, 0.0],
                       [0.0, -1.0, 0.0]], np.float64)
D = np.array([0.525, 0.150, 0.3505], np.float64)
W = 1.050
H = 0.750

SPECS = {
    "A": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/"
                 "Stream_20261204_234019_315/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_234019_315.json",
          "validation_frame": 96,
          "validation_clicks": BASE + "/data/frames/234019_315/clicks_A.json"},
    "B": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
                 "Stream_20261204_233735_531/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_233735_531.json",
          "validation_frame": 294,
          "validation_clicks": BASE + "/data/frames/233735_531/clicks_B.json"},
    "C": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233804_453/"
                 "Stream_20261204_233804_453/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_233804_453.json",
          "validation_frame": 140,
          "validation_clicks": BASE + "/data/frames/233804_453/clicks_C.json"},
    "D": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_233830_707/"
                 "Stream_20261204_233830_707/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_233830_707.json",
          "validation_frame": None, "validation_clicks": None},
    "E": {"bag": "/mnt/c/Users/admin/Downloads/Stream_20261204_2342/"
                 "Stream_20261204_234216_895/recording.mcap",
          "baginfo": BASE + "/data/baginfo/Stream_20261204_234216_895.json",
          "validation_frame": None, "validation_clicks": None},
}


def stamp_key(s):
    return (int(s.sec), int(s.nanosec))


def qmat(x, y, z, w):
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], np.float64)


def read_bag(path, need_depth=True):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    frames = []
    depth = {}
    tf = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/camera/color/image/compressed":
            m = deserialize_message(data, CompressedImage)
            arr = np.frombuffer(bytes(m.data), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            frames.append({"index": len(frames), "stamp": stamp_key(m.header.stamp),
                           "stamp_text": f"{m.header.stamp.sec}.{m.header.stamp.nanosec:09d}",
                           "frame_id": m.header.frame_id or CAM_FRAME,
                           "gray": gray, "color": img})
        elif need_depth and topic == "/camera/depth/image_rect":
            m = deserialize_message(data, Image)
            if m.encoding in ("32FC1", "32FC1; float32"):
                arr = np.frombuffer(bytes(m.data), np.float32).reshape(
                    m.height, m.width).copy()
            elif m.encoding in ("16UC1", "mono16"):
                arr = np.frombuffer(bytes(m.data), np.uint16).reshape(
                    m.height, m.width).astype(np.float32) / 1000.0
            else:
                arr = None
            if arr is not None:
                depth[stamp_key(m.header.stamp)] = arr
        elif topic == "/tf_static":
            tf.append(deserialize_message(data, TFMessage))
    return frames, depth, tf


def base_cam_transform(tf_msgs):
    R_cl = np.eye(3)
    t_cl = np.zeros(3)
    for fm in tf_msgs:
        for tr in fm.transforms:
            if tr.header.frame_id == "camera_link" and \
                    tr.child_frame_id == "camera_color_optical_frame":
                q = tr.transform.rotation
                R_cl = qmat(q.x, q.y, q.z, q.w)
                t_cl = np.array([tr.transform.translation.x,
                                 tr.transform.translation.y,
                                 tr.transform.translation.z], np.float64)
    return BASE_R_CAM @ R_cl, BASE_R_CAM @ t_cl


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


def expected_z(u, v, R, tvec, K):
    n = R[:, 2]
    t = tvec.reshape(3)
    d = np.array([(u - K[0, 2]) / K[0, 0],
                  (v - K[1, 2]) / K[1, 1], 1.0])
    den = float(np.dot(n, d))
    if abs(den) < 1e-9:
        return None
    return float(np.dot(n, t)) / den


def depth_evidence(corners, pose, depth, K):
    if depth is None:
        return 0, 0.0, 0.0, 0
    cd = np.asarray(corners, np.float64) / 3.0
    xmin = max(0, int(math.floor(cd[:, 0].min())))
    xmax = min(depth.shape[1] - 1, int(math.ceil(cd[:, 0].max())))
    ymin = max(0, int(math.floor(cd[:, 1].min())))
    ymax = min(depth.shape[0] - 1, int(math.ceil(cd[:, 1].max())))
    if xmax <= xmin or ymax <= ymin:
        return 0, 0.0, 0.0, 0
    gx = np.linspace(xmin, xmax, 24)
    gy = np.linspace(ymin, ymax, 24)
    samples = [(x, y) for y in gy for x in gx
               if inside_polygon(x, y, cd)]
    if not samples:
        return 0, 0.0, 0.0, 0
    if len(samples) > 200:
        idx = np.linspace(0, len(samples) - 1, 200).astype(int)
        samples = [samples[i] for i in idx]
    total = 200
    valid = 0
    close = []
    R, _ = cv2.Rodrigues(np.asarray(pose[0]).reshape(3, 1))
    tvec = np.asarray(pose[1]).reshape(3)
    for xd, yd in samples:
        zi = int(round(yd))
        xi = int(round(xd))
        z = float(depth[zi, xi])
        if not (math.isfinite(z) and 0.8 < z < 2.5):
            continue
        u = (xd + 0.5) * 3.0 - 0.5
        v = (yd + 0.5) * 3.0 - 0.5
        ze = expected_z(u, v, R, tvec, K)
        if ze is None:
            continue
        valid += 1
        if z < ze - 0.30:
            close.append(z - ze)
    ratio = valid / float(total)
    fc = len(close) / float(valid) if valid else 0.0
    dz = float(np.median(close)) if close else 0.0
    ev = 0 if ratio < 0.10 else (3 if fc > 0.15 else 2)
    return ev, dz, ratio, valid


def visible_ratio(corners):
    c = np.asarray(corners, np.float64)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    vis = []
    lens = []
    for a, b in edges:
        p0, p1 = c[a], c[b]
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        full = math.hypot(dx, dy)
        lens.append(full)
        if full < 1e-12:
            vis.append(0.0)
            continue
        p = [-dx, dx, -dy, dy]
        q = [x0, 959 - x0, y0, 719 - y0]
        u1, u2 = 0.0, 1.0
        ok = True
        for pi, qi in zip(p, q):
            if abs(pi) < 1e-15:
                if qi < 0:
                    ok = False
                    break
                continue
            r = qi / pi
            if pi < 0:
                u1 = max(u1, r)
            else:
                u2 = min(u2, r)
            if u1 > u2:
                ok = False
                break
        vis.append(max(0.0, u2 - u1) * full if ok else 0.0)
    total = sum(lens)
    return float(sum(vis) / total) if total > 1e-12 else 0.0


def slope_edges(rows):
    out = {}
    for name in et.EDGE_NAMES:
        xs, ys = [], []
        for r in rows:
            ed = (r.get("edges") or {}).get(name)
            if ed is None or ed.get("delta") is None:
                continue
            xs.append(r["frame_index"])
            ys.append(float(ed["delta"]))
        if len(xs) < 10:
            out[name] = None
            continue
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        sl = float(np.polyfit(xs, ys, 1)[0])
        out[name] = {"slope_px_per_frame": sl,
                     "abs_slope": abs(sl),
                     "n": int(len(xs)),
                     "cumulative_px": float(sl * (xs.max() - xs.min()))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True, choices=list(SPECS))
    ap.add_argument("--rim-z", type=float, default=float(D[2]))
    args = ap.parse_args()
    seg = args.segment
    sp = SPECS[seg]
    OUT_SEG = f"{OUT}/out_bag_{seg}"
    VIDEO = f"{OUT}/demo_{seg}.mp4"
    os.makedirs(OUT, exist_ok=True)
    K = et.K_from(json.load(open(sp["baginfo"])))
    mode = json.load(open(OUT + "/regression.json")).get("chosen")
    if mode not in ("nearest", "strongest"):
        raise SystemExit("no chosen regression mode")
    need_depth = seg != "E"
    frames, depth, tf = read_bag(sp["bag"], need_depth=need_depth)
    R_bc, t_bc = base_cam_transform(tf)
    print(f"{seg}: frames={len(frames)} depth={len(depth)} mode={mode}", flush=True)

    if seg == "E":
        seed = None
    else:
        seed = json.load(open(f"{OUT}/seed_{seg}.json"))
    k = int(seed["formal_seed_frame"]) if seed else None
    p_e = seed.get("p_e") if seed else None
    rows = {}
    loss_frame = None
    loss_kind = None
    if seed is not None:
        pose = (np.asarray(seed["pose"][0], np.float64),
                np.asarray(seed["pose"][1], np.float64))
        seed_edges = seed.get("edges") or {}
        seed_edges = {et.EDGE_NAMES[int(kk)] if str(kk).isdigit() else kk: vv
                      for kk, vv in seed_edges.items()}
        seed_corners = np.asarray(seed.get("corners",
                                           et.pose_to_corners(pose, K)),
                                  np.float64)
        rows[k] = {"frame_index": k, "stamp": frames[k]["stamp_text"],
                   "ok": True, "reason": "", "support": float(seed.get("support", 0.0)),
                   "iterations": 0, "rms": 0.0,
                   "coarse_ok": None, "coarse_iterations": 0,
                   "coarse_support": None,
                   "corners": seed_corners.tolist(),
                   "visible_ratio": float(seed.get("visible_ratio", visible_ratio(seed_corners))),
                   "visibility_limited": bool(0.60 <= visible_ratio(seed_corners) < 0.80),
                   "edges": seed_edges, "pose": [np.asarray(pose[0]).tolist(),
                                                  np.asarray(pose[1]).tolist()]}
        low = 0
        high = 0
        prev = pose
        prev2 = None
        for idx in range(k + 1, len(frames)):
            fr = frames[idx]
            r = et.track_once_t12(fr["gray"], pose, K, p_e,
                                  prev_pose=prev, prev2_pose=prev2,
                                  ridge_mode=mode)
            ok = bool(r.get("ok"))
            if ok:
                pose = r["pose"]
            corners = et.pose_to_corners(pose, K)
            sup = float(r.get("support", 0.0))
            vis = visible_ratio(corners)
            edges = {et.EDGE_NAMES[int(name)]: {"delta": v.get("delta"),
                                                  "sigma": v.get("sigma"),
                                                  "support": v.get("support"),
                                                  "valid_ratio": v.get("valid_ratio"),
                                                  "n": v.get("n")}
                     for name, v in (r.get("edges") or {}).items()}
            row = {"frame_index": idx, "stamp": fr["stamp_text"],
                   "ok": ok, "reason": r.get("reason", ""), "support": sup,
                   "iterations": int(r.get("iterations", 0)),
                   "rms": r.get("rms"), "coarse_ok": r.get("coarse_ok"),
                   "coarse_iterations": r.get("coarse_iterations"),
                   "coarse_support": r.get("coarse_support"),
                   "corners": np.asarray(corners, float).tolist(),
                   "visible_ratio": vis,
                   "visibility_limited": bool(0.60 <= vis < 0.80),
                   "edges": edges,
                   "pose": [np.asarray(pose[0]).tolist(),
                            np.asarray(pose[1]).tolist()]}
            rows[idx] = row
            prev2, prev = prev, pose
            if sup < 0.40:
                low += 1
            else:
                low = 0
            if low >= 3:
                loss_frame, loss_kind = idx, "support<0.40 x3"
                break
            any_big = any((ed.get("delta") is not None and
                           abs(float(ed["delta"])) > 2.0)
                          for ed in edges.values())
            high = high + 1 if any_big else 0
            if high >= 10:
                loss_frame, loss_kind = idx, "|delta_e|>2 x10"
                break
            if idx % 50 == 0:
                print(f"{seg} frame={idx} support={sup:.3f} vis={vis:.3f} ok={ok}", flush=True)
    rows_list = [rows[i] for i in sorted(rows)]
    valid_frame = sp["validation_frame"]
    val = None
    if valid_frame is not None:
        if valid_frame in rows:
            hc = et.human_corners(sp["validation_clicks"])
            e = np.linalg.norm(np.asarray(rows[valid_frame]["corners"]) - hc, axis=1)
            val = {"frame": valid_frame, "mean_px": float(e.mean()),
                   "max_px": float(e.max()), "errors_px": e.tolist(),
                   "pass": bool(float(e.mean()) <= 2.0)}
        else:
            val = {"frame": valid_frame, "pass": False,
                   "reason": "frame not tracked"}
    slopes = slope_edges(rows_list)

    # publish + record
    if os.path.exists(OUT_SEG):
        shutil.rmtree(OUT_SEG)
    log = open(f"{OUT}/segment_{seg}_record.log", "w")
    rec = subprocess.Popen(
        ["ros2", "bag", "record", "-s", "mcap", "-o", OUT_SEG,
         "/hoop/estimate", "/hoop/observation"],
        stdout=log, stderr=subprocess.STDOUT)
    time.sleep(3.0)
    rclpy.init()
    node = Node(f"t12_pub_{seg}")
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
    counts = {"MEASURED": 0, "INVALID": 0, "NO_SEED": 0,
              "NO_TARGET": 0, "OCcluded": 0, "DEGENERATE": 0,
              "NO_BOARD": 0, "visibility_limited": 0}
    for fr in frames:
        idx = fr["index"]
        key = (int(fr["stamp"][0]) if False else fr["stamp"])
        stamp = None
        # reconstruct stamp from text
        sec, ns = fr["stamp_text"].split(".")
        stamp_sec, stamp_ns = int(sec), int(ns)
        obs = HoopObservation()
        obs.header.stamp.sec = stamp_sec
        obs.header.stamp.nanosec = stamp_ns
        obs.header.frame_id = fr["frame_id"]
        obs.frame_index = idx
        st = HoopState()
        st.header.stamp.sec = stamp_sec
        st.header.stamp.nanosec = stamp_ns
        st.header.frame_id = BASE_FRAME
        st.frame_index = idx
        st.position_std = float("nan")
        st.horizon_ms = 0.0
        st.basis = HoopState.BASIS_NONE
        st.status = HoopState.STATUS_INVALID
        st.reason = HoopState.REASON_NONE
        st.reason_detail = ""
        obs.processed = False
        obs.support = 0.0
        obs.depth_evidence = 0
        obs.depth_dz = 0.0
        obs.depth_valid_ratio = 0.0
        obs.board_reproj_rms = 0.0
        obs.error_code = HoopState.REASON_NONE
        obs.error_detail = ""
        obs.rim_found = False
        pos = np.zeros(3)
        if seg == "E":
            st.status = HoopState.STATUS_INVALID
            st.reason = HoopState.REASON_NO_TARGET
            st.reason_detail = "NO_TARGET"
            obs.error_code = HoopState.REASON_NO_TARGET
            obs.error_detail = "NO_TARGET"
            counts["NO_TARGET"] += 1
            counts["INVALID"] += 1
        elif idx < k:
            st.status = HoopState.STATUS_INVALID
            st.reason = REASON_NO_SEED
            st.reason_detail = f"NO_SEED: before formal seed {k}"
            obs.error_code = REASON_NO_SEED
            obs.error_detail = f"NO_SEED: before formal seed {k}"
            counts["NO_SEED"] += 1
            counts["INVALID"] += 1
        else:
            row = rows.get(idx)
            if row is None:
                st.status = HoopState.STATUS_INVALID
                st.reason = HoopState.REASON_NO_BOARD
                st.reason_detail = "tracking lost / no row"
                obs.error_code = HoopState.REASON_NO_BOARD
                obs.error_detail = "tracking lost / no row"
                counts["NO_BOARD"] += 1
                counts["INVALID"] += 1
            else:
                c = np.asarray(row["corners"], np.float64)
                vis = float(row["visible_ratio"])
                depth_arr = depth.get(tuple(map(int, [stamp_sec, stamp_ns]))) if need_depth else None
                ev, dz, ratio_valid, nvalid = (depth_evidence(c, (np.asarray(row["pose"][0]),
                                                                      np.asarray(row["pose"][1])),
                                                                  depth_arr, K) if depth_arr is not None else (0, 0.0, 0.0, 0))
                reason = HoopState.REASON_NONE
                status = HoopState.STATUS_MEASURED
                basis = HoopState.BASIS_BOARD
                detail = ""
                if (not row["ok"]) or row["support"] < 0.40:
                    status, basis, reason = HoopState.STATUS_INVALID, HoopState.BASIS_NONE, HoopState.REASON_NO_BOARD
                    detail = "support low / tracking lost"
                    counts["NO_BOARD"] += 1
                elif vis < 0.60:
                    status, basis, reason = HoopState.STATUS_INVALID, HoopState.BASIS_NONE, HoopState.REASON_DEGENERATE
                    detail = f"visible_ratio={vis:.4f} < 0.60"
                    counts["DEGENERATE"] += 1
                elif ev == 3:
                    status, basis, reason = HoopState.STATUS_INVALID, HoopState.BASIS_NONE, HoopState.REASON_OCCLUDED
                    detail = "depth close occluder"
                    counts["OCcluded"] += 1
                if 0.60 <= vis < 0.80:
                    counts["visibility_limited"] += 1
                    node.get_logger().info(f"{seg} frame={idx} visibility_limited={vis:.4f} status={status}")
                if status == HoopState.STATUS_MEASURED:
                    counts["MEASURED"] += 1
                else:
                    counts["INVALID"] += 1
                st.status = status
                st.basis = basis
                st.reason = reason
                st.reason_detail = detail
                obs.error_code = reason
                obs.error_detail = detail
                obs.processed = True
                obs.board_corners = [float(v) for v in c.reshape(-1)]
                obs.board_corner_status = [1 if row["ok"] else 0] * 4
                obs.support = float(row["support"])
                obs.depth_evidence = int(ev)
                obs.depth_dz = float(dz)
                obs.depth_valid_ratio = float(ratio_valid)
                obs.board_reproj_rms = float(row.get("rms") or 0.0)
                R, _ = cv2.Rodrigues(np.asarray(row["pose"][0]).reshape(3, 1))
                p_cam = R @ np.array([D[0], D[1], args.rim_z]) + np.asarray(row["pose"][1]).reshape(3)
                p_base = R_bc @ p_cam + t_bc
                if reason == HoopState.REASON_NONE:
                    last_valid = p_base.copy()
                pos = last_valid if last_valid is not None else np.zeros(3)
        st.position.x = float(pos[0])
        st.position.y = float(pos[1])
        st.position.z = float(pos[2])
        obs.rim_found = False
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
    print(f"{seg}: out_bag={OUT_SEG} counts={counts}", flush=True)

    # render video from source bag + recorded messages
    render_cmd = [sys.executable, BASE + "/tools/t12_render_video.py",
                  "--source", sp["bag"], "--out-bag", OUT_SEG,
                  "--out", VIDEO, "--fps", "30"]
    r = subprocess.run(render_cmd, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    print(f"{seg}: render rc={r.returncode}\n{r.stdout[-4000:]}", flush=True)
    vid_frames = None
    cap = cv2.VideoCapture(VIDEO)
    if cap.isOpened():
        vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    else:
        vw = vh = 0
    video_ok = bool(vid_frames == len(frames) and vw == 960 and vh == 720)
    result = {
        "segment": seg, "frames": len(frames), "seed_frame": k,
        "no_seed_frames": k if k is not None else len(frames),
        "mode": mode, "tracked_rows": len(rows),
        "success_rows": sum(1 for r in rows_list if r["ok"]),
        "loss_frame": loss_frame, "loss_kind": loss_kind,
        "validation": val, "slopes": slopes,
        "status_counts": counts,
        "out_bag": OUT_SEG, "video": VIDEO,
        "video_frames": vid_frames, "video_size": [vw, vh],
        "video_ok": video_ok,
    }
    json.dump(result, open(f"{OUT}/seg_{seg}.json", "w"), indent=2)
    lines = [f"# T12 segment {seg}", "",
             f"- frames: {len(frames)}",
             f"- formal seed frame: {k}",
             f"- NO_SEED frames: {result['no_seed_frames']}",
             f"- tracked rows: {len(rows)}; ok rows: {result['success_rows']}",
             f"- loss: {loss_frame} ({loss_kind})",
             f"- validation: {val}",
             f"- status counts: {counts}",
             f"- video: {VIDEO} ({vid_frames} frames, {vw}x{vh})",
             "", "## edges"]
    for name, v in slopes.items():
        lines.append(f"- {name}: {v}")
    open(f"{OUT}/seg_{seg}.md", "w").write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
