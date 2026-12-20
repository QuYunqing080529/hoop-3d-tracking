#!/usr/bin/env python3
"""Render a demo MP4 from the source bag images + out_bag messages.

No screen recording: every frame is decoded from the source bag and drawn.
"""
import argparse
import math
import os

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage
from tf2_msgs.msg import TFMessage

from hoop_interfaces.msg import HoopObservation, HoopState

# base_link -> camera_link static transform used by the T10 launch.
BASE_R_CAM = np.array([[0.0, 0.0, 1.0],
                       [-1.0, 0.0, 0.0],
                       [0.0, -1.0, 0.0]], np.float64)
BASE_T_CAM = np.zeros(3)

REASON = {
    0: "NONE", 2: "NO_TARGET", 4: "NO_BOARD", 6: "OCCLUDED",
    9: "DEGENERATE", 13: "PROCESS_ERROR", 14: "NO_SEED",
}


def key(stamp):
    return (int(stamp.sec), int(stamp.nanosec))


def quat_matrix(x, y, z, w):
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], np.float64)


def read_source(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    frames = []
    K = None
    D = None
    tf = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/camera/color/image/compressed":
            frames.append(deserialize_message(data, CompressedImage))
        elif topic == "/camera/color/camera_info" and K is None:
            m = deserialize_message(data, CameraInfo)
            K = np.array(m.k, np.float64).reshape(3, 3)
            D = np.array(m.d, np.float64).reshape(-1, 1)
        elif topic == "/tf_static":
            tf.append(deserialize_message(data, TFMessage))
    return frames, K, D, tf


def read_output(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    obs = {}
    state = {}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/hoop/observation":
            m = deserialize_message(data, HoopObservation)
            obs[key(m.header.stamp)] = m
        elif topic == "/hoop/estimate":
            m = deserialize_message(data, HoopState)
            state[key(m.header.stamp)] = m
    return obs, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/mnt/c/Users/admin/Downloads/"
                    "Stream_20261204_234019_315/"
                    "Stream_20261204_234019_315/recording.mcap")
    ap.add_argument("--out-bag", default="/mnt/f/bigtask/work/T10/out_bag")
    ap.add_argument("--out", default="/mnt/f/bigtask/work/T10/demo.mp4")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    frames, K, D, tf_msgs = read_source(args.source)
    obs, state = read_output(args.out_bag)
    frames.sort(key=lambda m: key(m.header.stamp))
    print(f"source frames={len(frames)} obs={len(obs)} state={len(state)}")
    if K is None:
        raise SystemExit("no source CameraInfo")

    # camera_link -> camera_color_optical_frame from source /tf_static
    R_cl_c = np.eye(3)
    t_cl_c = np.zeros(3)
    for fm in tf_msgs:
        for tr in fm.transforms:
            if tr.header.frame_id == "camera_link" and \
                    tr.child_frame_id == "camera_color_optical_frame":
                q = tr.transform.rotation
                R_cl_c = quat_matrix(q.x, q.y, q.z, q.w)
                t_cl_c = np.array([tr.transform.translation.x,
                                   tr.transform.translation.y,
                                   tr.transform.translation.z], np.float64)
    R_base_cam = BASE_R_CAM @ R_cl_c
    t_base_cam = BASE_R_CAM @ t_cl_c + BASE_T_CAM

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = None
    n = 0
    for m in frames:
        arr = np.frombuffer(bytes(m.data), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        k = key(m.header.stamp)
        o = obs.get(k)
        s = state.get(k)
        if vw is None:
            vw = cv2.VideoWriter(args.out, fourcc, args.fps,
                                 (img.shape[1], img.shape[0]))
            if not vw.isOpened():
                raise SystemExit(f"cannot open video writer {args.out}")
        # board corners (yellow)
        if o is not None and o.processed:
            bc = np.asarray(o.board_corners, np.float64).reshape(-1, 2)
            if len(bc) == 4 and np.all(np.isfinite(bc)):
                q = np.vstack([bc, bc[0]]).astype(np.int32)
                cv2.polylines(img, [q], True, (0, 255, 255), 2,
                              cv2.LINE_AA)
                for p in bc:
                    cv2.circle(img, tuple(np.round(p).astype(int)), 3,
                               (0, 255, 255), -1)
        # rim center: base -> camera
        rim_ok = False
        if s is not None and np.isfinite([s.position.x, s.position.y,
                                          s.position.z]).all():
            p_base = np.array([s.position.x, s.position.y, s.position.z])
            p_cam = R_base_cam.T @ (p_base - t_base_cam)
            if p_cam[2] > 0.1:
                uv, _ = cv2.projectPoints(
                    p_cam.reshape(1, 1, 3), np.zeros(3),
                    np.zeros(3), K, D)
                u, v = uv.reshape(2)
                if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                    rim_ok = True
                    c = (int(round(u)), int(round(v)))
                    cv2.drawMarker(img, c, (0, 0, 255),
                                   cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
                    cv2.circle(img, c, 9, (0, 0, 255), 2, cv2.LINE_AA)
        status = int(s.status) if s is not None else 3
        reason = int(s.reason) if s is not None else 13
        status_name = "MEASURED" if status == 1 else "INVALID"
        color = (0, 170, 0) if status == 1 else (0, 0, 220)
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), color, -1)
        cv2.putText(img, status_name, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(img, "reason=" + REASON.get(reason, str(reason)),
                    (160, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        # left panel
        panel = np.zeros_like(img)
        cv2.rectangle(panel, (10, 42), (455, 210), (0, 0, 0), -1)
        img = cv2.addWeighted(panel, 0.55, img, 0.45, 0)
        stamp = f"{m.header.stamp.sec}.{m.header.stamp.nanosec:09d}"
        pos = "nan"
        if s is not None:
            pos = f"{s.position.x:+.3f},{s.position.y:+.3f},{s.position.z:+.3f}"
        support = o.support if o is not None else float("nan")
        ev = o.depth_evidence if o is not None else 0
        lines = [
            f"frame {n:03d}  stamp {stamp}",
            f"status {status_name}  reason {REASON.get(reason, reason)}",
            f"position(base) {pos} m",
            f"support {support:.3f}  depth_evidence {ev}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(img, line, (22, 72 + 32 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(img, "d UNVERIFIED (+/-5 cm)", (650, 705),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                    cv2.LINE_AA)
        vw.write(img)
        n += 1
    if vw is not None:
        vw.release()
    print(f"rendered {n} frames -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
