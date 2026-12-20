#!/usr/bin/env python3
"""Cache color/depth CameraInfo from an MCAP bag.

Reads until both /camera/color/camera_info and /camera/depth/camera_info
have been seen, then stops.  All T9 scripts read the cache instead of
hard-coding fx/cx.
"""
import argparse
import json
import os

import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo

COLOR = "/camera/color/camera_info"
DEPTH = "/camera/depth/camera_info"
OUTDIR = "/mnt/f/bigtask/data/baginfo"


def stamp(msg):
    return {"sec": int(msg.header.stamp.sec),
            "nanosec": int(msg.header.stamp.nanosec),
            "text": f"{int(msg.header.stamp.sec)}."
                    f"{int(msg.header.stamp.nanosec):09d}"}


def info_dict(msg, topic):
    return {
        "topic": topic,
        "K": [float(v) for v in msg.k],
        "D": [float(v) for v in msg.d],
        "distortion_model": msg.distortion_model,
        "width": int(msg.width),
        "height": int(msg.height),
        "stamp": stamp(msg),
        "frame_id": msg.header.frame_id,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--outdir", default=OUTDIR)
    args = ap.parse_args()

    bag = os.path.abspath(args.bag)
    name = os.path.basename(os.path.dirname(bag))
    out = os.path.join(args.outdir, name + ".json")
    if os.path.exists(out) and not args.force:
        print(f"cached: {out}")
        return

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    color = None
    depth = None
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == COLOR and color is None:
            color = deserialize_message(data, CameraInfo)
        elif topic == DEPTH and depth is None:
            depth = deserialize_message(data, CameraInfo)
        if color is not None and depth is not None:
            break
    if color is None:
        raise SystemExit(f"missing {COLOR} in {bag}")

    doc = {
        "bag": bag,
        "bag_name": name,
        "color": info_dict(color, COLOR),
        "depth": info_dict(depth, DEPTH) if depth is not None else None,
    }
    os.makedirs(args.outdir, exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {out}")
    print(f"  color fx={color.k[0]:.6f} fy={color.k[4]:.6f} "
          f"cx={color.k[2]:.6f} cy={color.k[5]:.6f}")
    if depth is not None:
        print(f"  depth fx={depth.k[0]:.6f} fy={depth.k[4]:.6f} "
              f"cx={depth.k[2]:.6f} cy={depth.k[5]:.6f}")


if __name__ == "__main__":
    main()
