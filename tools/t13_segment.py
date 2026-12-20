#!/usr/bin/env python3
"""T13: run the verified baseline t9_tracker.py on segments B/C/D.

No tracker edits, no parameter changes. One causal pass per segment:
seed at frame 0 from clicks_E/F/G, track forward with the previous pose,
record every frame, publish/record, render video, validate.

Stop rule (task): support < 0.40 for 3 consecutive frames -> record loss
frame, stop advancing/tracking; remaining frames are published INVALID.
Status rule: T10 localizer semantics (support < 0.45 x2 -> NO_BOARD,
corners outside / area jump -> DEGENERATE, depth_evidence 3 -> OCCLUDED).
"""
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
from hoop_interfaces.msg import HoopObservation, HoopState

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et          # noqa: E402  (read-only use)
import t12_segment as t12        # noqa: E402  (read_bag/depth/vis helpers)

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T13"
BASE_FRAME = "base_link"
SUPPORT_THR = 0.45      # T10 localizer status threshold (unchanged)
STOP_THR = 0.40         # task stop threshold (unchanged)
RIM_D = np.array([0.525, 0.150, 0.3505], np.float64)

SEGMENTS = {
    "B": {"bag": t12.SPECS["B"]["bag"],
          "baginfo": t12.SPECS["B"]["baginfo"],
          "clicks": BASE + "/data/frames/233735_531/clicks_E.json",
          "val_frame": 294,
          "val_clicks": BASE + "/data/frames/233735_531/clicks_B.json"},
    "C": {"bag": t12.SPECS["C"]["bag"],
          "baginfo": t12.SPECS["C"]["baginfo"],
          "clicks": BASE + "/data/frames/233804_453/clicks_F.json",
          "val_frame": 140,
          "val_clicks": BASE + "/data/frames/233804_453/clicks_C.json"},
    "D": {"bag": t12.SPECS["D"]["bag"],
          "baginfo": t12.SPECS["D"]["baginfo"],
          "clicks": BASE + "/data/frames/233830_707/clicks_G.json",
          "val_frame": None,
          "val_clicks": None},
}


def track_sequence(frames, K, seed_pose, p_e, outdir, seg):
    rows = []
    pose = seed_pose
    low = 0
    loss_frame = None
    loss_kind = None
    for idx, fr in enumerate(frames):
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0)
        ok = bool(r.get("ok"))
        sup = float(r.get("support", 0.0))
        if ok:
            pose = r["pose"]
        corners = et.pose_to_corners(pose, K)
        vis = t12.visible_ratio(corners)
        edges = {}
        for name, v in (r.get("edges") or {}).items():
            edges[et.EDGE_NAMES[int(name)]] = {
                "delta": v.get("delta"), "sigma": v.get("sigma"),
                "support": v.get("support"),
                "valid_ratio": v.get("valid_ratio"), "n": v.get("n")}
        rows.append({
            "frame_index": idx, "stamp": fr["stamp_text"],
            "ok": ok, "reason": r.get("reason", ""),
            "support": sup,
            "iterations": int(r.get("iterations", 0)),
            "rms": r.get("rms"), "n_valid": int(r.get("n_valid", 0)),
            "corners": np.asarray(corners, np.float64).tolist(),
            "visible_ratio": float(vis),
            "edges": edges,
            "pose": [np.asarray(pose[0], np.float64).reshape(3).tolist(),
                     np.asarray(pose[1], np.float64).reshape(3).tolist()],
        })
        if sup < STOP_THR:
            low += 1
        else:
            low = 0
        if idx % 50 == 0:
            print(f"{seg} frame={idx} ok={ok} support={sup:.3f} "
                  f"vis={vis:.3f} it={rows[-1]['iterations']}", flush=True)
        if low >= 3:
            loss_frame, loss_kind = idx, "support<0.40 x3"
            print(f"{seg} LOSS frame={idx} support={sup:.3f}", flush=True)
            # evidence frame
            img = fr["color"].copy()
            c = np.asarray(rows[-1]["corners"], np.float64)
            cv2.polylines(img, [np.vstack([c, c[0]]).astype(np.int32)],
                          True, (0, 255, 255), 2, cv2.LINE_AA)
            for p in c:
                cv2.circle(img, tuple(np.round(p).astype(int)), 3,
                           (0, 255, 255), -1)
            cv2.putText(img, f"LOSS f{idx} support={sup:.3f}",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(f"{outdir}/fail_{seg}_f{idx}.png", img)
            break
    return rows, loss_frame, loss_kind


def publish_record(frames, rows, depth, seg, K, R_bc, t_bc, out_seg):
    if os.path.exists(out_seg):
        shutil.rmtree(out_seg)
    log = open(f"{OUT}/record_{seg}.log", "w")
    rec = subprocess.Popen(
        ["ros2", "bag", "record", "-s", "mcap", "-o", out_seg,
         "/hoop/estimate", "/hoop/observation"],
        stdout=log, stderr=subprocess.STDOUT)
    time.sleep(3.0)
    rclpy.init()
    node = Node(f"t13_pub_{seg}")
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
    by_idx = {r["frame_index"]: r for r in rows}
    loss_frame = rows[-1]["frame_index"] if len(rows) < len(frames) else None
    low45 = 0
    last_area = None
    last_valid = None
    counts = {"MEASURED": 0, "INVALID": 0,
              "NO_BOARD": 0, "DEGENERATE": 0, "OCCLUDED": 0}
    depth_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for fr in frames:
        idx = fr["index"]
        sec, ns = fr["stamp_text"].split(".")
        stamp_sec, stamp_ns = int(sec), int(ns)
        key = (stamp_sec, stamp_ns)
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
        st.reason = HoopState.REASON_NO_BOARD
        st.reason_detail = ""
        obs.processed = False
        obs.support = 0.0
        obs.depth_evidence = 0
        obs.depth_dz = 0.0
        obs.depth_valid_ratio = 0.0
        obs.board_reproj_rms = 0.0
        obs.error_code = HoopState.REASON_NO_BOARD
        obs.error_detail = ""
        obs.rim_found = False
        pos = last_valid if last_valid is not None else np.zeros(3)
        row = by_idx.get(idx)
        if row is None:
            detail = f"tracking stopped at frame {loss_frame}"
            st.reason_detail = detail
            obs.error_detail = detail
            counts["NO_BOARD"] += 1
            counts["INVALID"] += 1
        else:
            c = np.asarray(row["corners"], np.float64)
            vis = float(row["visible_ratio"])
            sup = float(row["support"])
            if sup < SUPPORT_THR:
                low45 += 1
            else:
                low45 = 0
            x_out = bool(np.any(c[:, 0] < 0) or np.any(c[:, 0] > 959) or
                         np.any(c[:, 1] < 0) or np.any(c[:, 1] > 719))
            area = abs(float(cv2.contourArea(c.astype(np.float32))))
            area_jump = (last_area is not None and last_area > 1.0 and
                         abs(area - last_area) / last_area > 0.50)
            last_area = area
            depth_arr = depth.get(key)
            if depth_arr is not None:
                ev, dz, ratio_valid, nvalid = t12.depth_evidence(
                    c, (np.asarray(row["pose"][0]),
                        np.asarray(row["pose"][1])), depth_arr, K)
            else:
                ev, dz, ratio_valid, nvalid = 0, 0.0, 0.0, 0
            depth_counts[int(ev)] = depth_counts.get(int(ev), 0) + 1
            status = HoopState.STATUS_MEASURED
            basis = HoopState.BASIS_BOARD
            reason = HoopState.REASON_NONE
            detail = ""
            if (not row["ok"]) or low45 >= 2:
                status, basis, reason = (HoopState.STATUS_INVALID,
                                         HoopState.BASIS_NONE,
                                         HoopState.REASON_NO_BOARD)
                detail = "support low / tracking lost"
            elif x_out or area_jump:
                status, basis, reason = (HoopState.STATUS_INVALID,
                                         HoopState.BASIS_NONE,
                                         HoopState.REASON_DEGENERATE)
                detail = "corners outside / area jump"
            if ev == 3:
                status, basis, reason = (HoopState.STATUS_INVALID,
                                         HoopState.BASIS_NONE,
                                         HoopState.REASON_OCCLUDED)
                detail = "depth close occluder"
            R, _ = cv2.Rodrigues(np.asarray(row["pose"][0]).reshape(3, 1))
            p_cam = R @ RIM_D + np.asarray(row["pose"][1]).reshape(3)
            p_base = R_bc @ p_cam + t_bc
            if status == HoopState.STATUS_MEASURED:
                last_valid = p_base.copy()
                counts["MEASURED"] += 1
            else:
                counts["INVALID"] += 1
                if reason == HoopState.REASON_OCCLUDED:
                    counts["OCCLUDED"] += 1
                elif reason == HoopState.REASON_DEGENERATE:
                    counts["DEGENERATE"] += 1
                else:
                    counts["NO_BOARD"] += 1
            pos = last_valid if last_valid is not None else np.zeros(3)
            obs.processed = True
            obs.board_corners = [float(v) for v in c.reshape(-1)]
            obs.board_corner_status = [1 if row["ok"] else 0] * 4
            obs.support = sup
            obs.depth_evidence = int(ev)
            obs.depth_dz = float(dz)
            obs.depth_valid_ratio = float(ratio_valid)
            obs.board_reproj_rms = float(row.get("rms") or 0.0)
            obs.error_code = int(reason)
            obs.error_detail = detail
            st.status = int(status)
            st.basis = int(basis)
            st.reason = int(reason)
            st.reason_detail = detail
            row["status"] = int(status)
            row["reason_code"] = int(reason)
            row["depth_evidence"] = int(ev)
            row["depth_dz"] = float(dz)
            row["depth_valid_ratio"] = float(ratio_valid)
            row["visible_ratio"] = vis
            assert 0.0 <= vis <= 1.0, vis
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
    # verify recorded bag
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=out_seg, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    n_obs = n_state = 0
    stamps_obs = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/hoop/observation":
            n_obs += 1
            m = deserialize_message(data, HoopObservation)
            stamps_obs.append((m.header.stamp.sec, m.header.stamp.nanosec))
        elif topic == "/hoop/estimate":
            n_state += 1
    src_stamps = [(int(fr["stamp_text"].split(".")[0]),
                   int(fr["stamp_text"].split(".")[1])) for fr in frames]
    bag_info = {"n_obs": n_obs, "n_state": n_state,
                "n_frames": len(frames),
                "stamp_match": sorted(stamps_obs) == sorted(src_stamps)}
    print(f"{seg} bag n_obs={n_obs} n_state={n_state} "
          f"stamp_match={bag_info['stamp_match']}", flush=True)
    return counts, depth_counts, bag_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True, choices=list(SEGMENTS))
    args = ap.parse_args()
    seg = args.segment
    sp = SEGMENTS[seg]
    os.makedirs(OUT, exist_ok=True)
    K = et.K_from(json.load(open(sp["baginfo"])))
    frames, depth, tf = t12.read_bag(sp["bag"], need_depth=True)
    print(f"{seg}: frames={len(frames)} depth={len(depth)} "
          f"tf_static={len(tf)} K_fx={K[0,0]:.3f}", flush=True)
    R_bc, t_bc = t12.base_cam_transform(tf)

    hc = et.human_corners(sp["clicks"])
    rms0, rvec0, tvec0 = et.pnp(hc, K)
    seed_pose = (np.asarray(rvec0, np.float64).reshape(3),
                 np.asarray(tvec0, np.float64).reshape(3))
    seed_img = frames[0]["gray"]
    p_e, tau = et.polarity_from_seed(seed_img, K, seed_pose)
    print(f"{seg}: seed frame 0 pnp_rms={rms0:.4f} p_e={p_e} "
          f"tau={tau:.2f} D={RIM_D.tolist()}", flush=True)

    rows, loss_frame, loss_kind = track_sequence(
        frames, K, seed_pose, p_e, OUT, seg)
    success = sum(1 for r in rows if r["ok"])
    counts, depth_counts, bag_info = publish_record(
        frames, rows, depth, seg, K, R_bc, t_bc,
        f"{OUT}/out_bag_{seg}")

    val = None
    vf = sp["val_frame"]
    if vf is not None:
        row = next((r for r in rows if r["frame_index"] == vf), None)
        if row is None:
            val = {"frame": vf, "pass": False,
                   "reason": "frame not tracked (lost earlier)"}
        else:
            hcv = et.human_corners(sp["val_clicks"])
            e = np.linalg.norm(np.asarray(row["corners"]) - hcv, axis=1)
            val = {"frame": vf, "mean_px": float(e.mean()),
                   "max_px": float(e.max()), "errors_px": e.tolist(),
                   "pass": bool(e.mean() <= 2.0)}
    slopes = t12.slope_edges(rows)

    video = f"{OUT}/demo_{seg}.mp4"
    cmd = [sys.executable, BASE + "/tools/t12_render_video.py",
           "--source", sp["bag"], "--out-bag", f"{OUT}/out_bag_{seg}",
           "--out", video, "--fps", "30"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    print(f"{seg}: render rc={r.returncode}\n{r.stdout[-2000:]}", flush=True)
    cap = cv2.VideoCapture(video)
    vid_frames = vw = vh = None
    if cap.isOpened():
        vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    video_ok = bool(vid_frames == len(frames) and vw == 960 and vh == 720)

    result = {
        "segment": seg, "bag": sp["bag"], "baginfo": sp["baginfo"],
        "seed_clicks": sp["clicks"], "seed_frame": 0,
        "seed_pnp_rms": float(rms0), "p_e": p_e, "tau": float(tau),
        "rim_d": RIM_D.tolist(), "support_thr_status": SUPPORT_THR,
        "stop_thr": STOP_THR,
        "frames_total": len(frames),
        "frames_with_depth": len(depth),
        "rows": rows, "tracked_rows": len(rows),
        "success_rows": success,
        "loss_frame": loss_frame, "loss_kind": loss_kind,
        "validation": val, "slopes": slopes,
        "status_counts": counts, "depth_counts": depth_counts,
        "bag": bag_info, "video": video,
        "video_frames": vid_frames, "video_size": [vw, vh],
        "video_ok": video_ok,
    }
    json.dump(result, open(f"{OUT}/seg_{seg}.json", "w"), indent=1)
    vis = np.array([r["visible_ratio"] for r in rows])
    sup = np.array([r["support"] for r in rows])
    lines = [
        f"# T13 segment {seg}", "",
        f"- bag: `{sp['bag']}`",
        f"- frames total: {len(frames)}; tracked rows: {len(rows)}; "
        f"ok rows: {success}",
        f"- seed: frame 0 from `{sp['clicks']}`, PnP RMS "
        f"{rms0:.4f} px, p_e={p_e}",
        f"- loss: {loss_frame} ({loss_kind})",
        f"- validation: {val}",
        f"- status counts: {counts}",
        f"- depth evidence counts: {depth_counts}",
        f"- visible_ratio: min {vis.min():.4f}, bins "
        f"<0.60 {(vis < 0.60).sum()}, 0.60-0.80 "
        f"{((vis >= 0.60) & (vis < 0.80)).sum()}, >=0.80 "
        f"{(vis >= 0.80).sum()}",
        f"- support: min {sup.min():.4f}, median {np.median(sup):.4f}, "
        f"max {sup.max():.4f}",
        f"- bag: obs {bag_info['n_obs']}, state {bag_info['n_state']}, "
        f"stamp_match {bag_info['stamp_match']}",
        f"- video: `{video}` ({vid_frames} frames, {vw}x{vh}, "
        f"960x720-ok={video_ok})",
        "", "## edges (px/frame)"]
    for name, v in slopes.items():
        lines.append(f"- {name}: {v}")
    open(f"{OUT}/seg_{seg}.md", "w").write("\n".join(lines) + "\n")
    print(f"{seg}: done loss={loss_frame} rows={len(rows)} "
          f"ok={success} counts={counts} video_ok={video_ok}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
