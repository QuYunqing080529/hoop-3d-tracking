#!/usr/bin/env python3
"""Paced replay: publish one color/depth pair, wait for matching outputs, repeat.

This avoids QoS drops when the tracker is slower than real time.  The output
stamp is the source image stamp, so the recorded bag has an exact 1:1 stamp
match with the 194 source frames.
"""
import argparse
import json
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from rclpy.serialization import deserialize_message
import rosbag2_py
from sensor_msgs.msg import CompressedImage, Image
from tf2_msgs.msg import TFMessage

from hoop_interfaces.msg import HoopObservation, HoopState

COLOR_TOPIC = "/camera/color/image/compressed"
DEPTH_TOPIC = "/camera/depth/image_rect"
TF_STATIC_TOPIC = "/tf_static"


def key(stamp):
    return (int(stamp.sec), int(stamp.nanosec))


def read_bag(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    colors = []
    depths = []
    tf_static = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == COLOR_TOPIC:
            colors.append(deserialize_message(data, CompressedImage))
        elif topic == DEPTH_TOPIC:
            depths.append(deserialize_message(data, Image))
        elif topic == TF_STATIC_TOPIC:
            tf_static.append(deserialize_message(data, TFMessage))
    return colors, depths, tf_static


class Replay(Node):
    def __init__(self, bag, timeout_s=60.0):
        super().__init__("t10_replay")
        self.timeout_s = timeout_s
        self.colors, self.depths, self.tf_static = read_bag(bag)
        self.get_logger().info(
            f"source color={len(self.colors)} depth={len(self.depths)} "
            f"tf_static={len(self.tf_static)}")
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=100)
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=100)
        color_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=100)
        self.pub_color = self.create_publisher(
            CompressedImage, COLOR_TOPIC, color_qos)
        self.pub_depth = self.create_publisher(Image, DEPTH_TOPIC, qos)
        self.pub_tf = self.create_publisher(TFMessage, TF_STATIC_TOPIC,
                                            QoSProfile(
                                                reliability=ReliabilityPolicy.RELIABLE,
                                                history=HistoryPolicy.KEEP_LAST,
                                                depth=10,
                                                durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.sub_obs = self.create_subscription(
            HoopObservation, "/hoop/observation", self.on_obs, pub_qos)
        self.sub_state = self.create_subscription(
            HoopState, "/hoop/estimate", self.on_state, pub_qos)
        self.obs_stamps = set()
        self.state_stamps = set()
        self.cv = threading.Condition()
        self.done = False

    def on_obs(self, msg):
        with self.cv:
            self.obs_stamps.add(key(msg.header.stamp))
            self.cv.notify_all()

    def on_state(self, msg):
        with self.cv:
            self.state_stamps.add(key(msg.header.stamp))
            self.cv.notify_all()

    def wait_outputs(self, k):
        import time as _time
        deadline = _time.time() + self.timeout_s
        while _time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            with self.cv:
                if k in self.obs_stamps and k in self.state_stamps:
                    return True
        return False

    def run(self):
        # static TF once; give listeners time to latch
        for m in self.tf_static:
            self.pub_tf.publish(m)
        self.get_logger().info("published /tf_static once")
        # source pairs sorted by image stamp
        cmap = {key(m.header.stamp): m for m in self.colors}
        dmap = {key(m.header.stamp): m for m in self.depths}
        stamps = sorted(cmap.keys())
        missing = [s for s in stamps if s not in dmap]
        self.get_logger().info(
            f"pairs={len(stamps)} missing_depth={len(missing)}")
        for i, k in enumerate(stamps):
            self.pub_color.publish(cmap[k])
            self.pub_depth.publish(dmap[k])
            ok = self.wait_outputs(k)
            if not ok:
                self.get_logger().error(
                    f"timeout waiting outputs stamp={k[0]}.{k[1]:09d}")
                return False
            if i % 20 == 0:
                self.get_logger().info(
                    f"replayed {i}/{len(stamps)} stamp={k[0]}.{k[1]:09d}")
        self.get_logger().info("T10_REPLAY_DONE")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()
    rclpy.init()
    node = Replay(args.bag, args.timeout)
    ok = node.run()
    import os as _os
    import sys as _sys
    _sys.stdout.flush()
    _sys.stderr.flush()
    _os._exit(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())
