#!/usr/bin/env python3
"""Extract one 0-based CompressedImage frame and the matching CameraInfo from an MCAP bag."""
import argparse
import json
import os

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage

IMG_TOPIC = "/camera/color/image/compressed"
INFO_TOPIC = "/camera/color/camera_info"


def stamp_dict(stamp):
    return {
        "sec": int(stamp.sec),
        "nanosec": int(stamp.nanosec),
        "text": f"{int(stamp.sec)}.{int(stamp.nanosec):09d}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--frame", required=True)
    args = ap.parse_args()

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=args.bag, storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        ),
    )

    n_img = 0
    total_img = 0
    img_msg = None
    img_bag_ns = None
    infos = []
    while reader.has_next():
        topic, data, bag_ns = reader.read_next()
        if topic == IMG_TOPIC:
            if n_img == args.index and img_msg is None:
                img_msg = deserialize_message(data, CompressedImage)
                img_bag_ns = bag_ns
            n_img += 1
        elif topic == INFO_TOPIC:
            infos.append((bag_ns, deserialize_message(data, CameraInfo)))
    total_img = n_img

    if img_msg is None:
        raise SystemExit(f"frame index {args.index} not found; bag has {total_img} images")

    # CameraInfo matching: exact header stamp first, else nearest bag time.
    target = (int(img_msg.header.stamp.sec), int(img_msg.header.stamp.nanosec))
    info, match = None, None
    for bag_ns, ci in infos:
        if (int(ci.header.stamp.sec), int(ci.header.stamp.nanosec)) == target:
            info, match = ci, "exact_header_stamp"
            break
    if info is None:
        best = min(infos, key=lambda it: abs(it[0] - img_bag_ns))
        info, match = best[1], "nearest_bag_time"

    arr = np.asarray(img_msg.data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("cv2.imdecode failed (not a JPEG?)")

    os.makedirs(args.outdir, exist_ok=True)
    png = os.path.join(args.outdir, args.frame + ".png")
    if not cv2.imwrite(png, img):
        raise SystemExit(f"cv2.imwrite failed: {png}")

    meta = {
        "frame": args.frame,
        "bag": os.path.abspath(args.bag),
        "image_topic": IMG_TOPIC,
        "camera_info_topic": INFO_TOPIC,
        "index_0based": args.index,
        "total_image_messages": total_img,
        "image_file": png,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "header_stamp": stamp_dict(img_msg.header.stamp),
        "header_frame_id": img_msg.header.frame_id,
        "bag_time_ns": int(img_bag_ns),
        "camera_info_match": match,
        "camera_info_header_stamp": stamp_dict(info.header.stamp),
        "camera_info_frame_id": info.header.frame_id,
        "K": [float(v) for v in info.k],
        "D": [float(v) for v in info.d],
        "distortion_model": info.distortion_model,
    }
    js = os.path.join(args.outdir, args.frame + ".json")
    with open(js, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"saved {png} ({meta['width']}x{meta['height']})")
    print(f"saved {js}")
    print(f"index={args.index} total_images={total_img} stamp={meta['header_stamp']['text']} "
          f"camera_info_match={match}")


if __name__ == "__main__":
    main()
