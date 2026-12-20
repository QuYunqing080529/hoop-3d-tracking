#!/usr/bin/env python3
"""Extract /camera/depth/image_rect matching a color header stamp.

Saves <out>.npy (float32 meters) and <out>.json metadata.
"""
import argparse
import json
import os

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image


def st(msg):
    return (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--stamp", required=True, help="sec.nanosec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--color-frame", required=True)
    args = ap.parse_args()

    sec, nsec = args.stamp.split(".")
    target = (int(sec), int(nsec))

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=args.bag, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))

    img = None
    img_bag = None
    infos = []
    while reader.has_next():
        topic, data, bag_ns = reader.read_next()
        if topic == "/camera/depth/image_rect":
            msg = deserialize_message(data, Image)
            if st(msg) == target:
                img, img_bag = msg, bag_ns
        elif topic == "/camera/depth/camera_info":
            msg = deserialize_message(data, CameraInfo)
            if st(msg) == target:
                infos.append(msg)

    if img is None:
        raise SystemExit(f"depth image at stamp {args.stamp} not found")

    if img.encoding in ("32FC1", "32FC1; float32"):
        arr = np.frombuffer(bytes(img.data), dtype=np.float32).reshape(
            img.height, img.width).copy()
        dtype = "float32"
        unit = "m"
    elif img.encoding in ("16UC1", "mono16"):
        arr = np.frombuffer(bytes(img.data), dtype=np.uint16).reshape(
            img.height, img.width).astype(np.float32) / 1000.0
        dtype = "uint16->float32/1000"
        unit = "m"
    else:
        raise SystemExit(f"unsupported depth encoding: {img.encoding}")

    info = infos[0] if infos else None
    meta = {
        "color_frame": args.color_frame,
        "color_stamp": args.stamp,
        "depth_stamp": f"{st(img)[0]}.{st(img)[1]:09d}",
        "depth_width": int(img.width),
        "depth_height": int(img.height),
        "encoding": img.encoding,
        "dtype": dtype,
        "unit": unit,
        "depth_bag_time_ns": int(img_bag),
        "depth_frame_id": img.header.frame_id,
        "depth_K": (list(info.k) if info is not None else None),
        "depth_D": (list(info.d) if info is not None else None),
        "camera_info_match": "exact_header_stamp" if info is not None else "missing",
        "depth_info_frame_id": (info.header.frame_id if info is not None else None),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out + ".npy", arr)
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=2)

    valid = np.isfinite(arr) & (arr > 0)
    print(f"{args.color_frame}: shape={arr.shape} encoding={img.encoding} "
          f"valid={valid.mean():.4f} range=({arr[valid].min():.3f},"
          f"{arr[valid].max():.3f}) K={meta['depth_K']}")


if __name__ == "__main__":
    main()
