"""True online E1G+OPT3 hoop localizer ROS 2 node.

Subscribes to the bag color+depth topics, runs the frozen E1G+OPT3 pipeline on
each incoming image (no precomputed result rows), and publishes the same
/hoop/estimate, /hoop/observation, /hoop/debug_point topics.

N=30 confirmation is honoured by holding up to N_CONFIRM frames before
publishing a frame's final estimate (a rollback can only affect the last N
frames).  Outputs are therefore final-trajectory E1G estimates, delayed by
30 source frames in streaming; at bag end remaining rows are flushed.
"""
import json
import math
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PointStamped, TransformStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from tf2_ros import StaticTransformBroadcaster

from hoop_interfaces.msg import HoopObservation, HoopState

from hoop_localizer.confidence import ConfidenceTracker
from hoop_localizer.depth_radar import compute_depth_radar
from hoop_localizer.localizer import (
    BASIS_BOARD, DEFAULT_QUAT_XYZW, DEFAULT_XYZ, REASON_DEGENERATE, REASON_NO_BOARD,
    REASON_NO_PLANE, REASON_NONE, REASON_OCCLUDED, REASON_PROCESS_ERROR,
    STATUS_INVALID, STATUS_MEASURED, quat_to_matrix, reason_code, rodrigues,
)
from hoop_localizer.online_engine import OnlineE1GEngine


class OnlineLocalizer(Node):
    def __init__(self):
        super().__init__("hoop_localizer_online")
        self.declare_parameter("segment", "A")
        self.declare_parameter("bag", "")
        self.declare_parameter("dataset_root", "")
        self.declare_parameter("reference_root", "")
        self.declare_parameter("expected_frames", 0)
        self.declare_parameter("color_topic", "/camera/color/image/compressed")
        self.declare_parameter("depth_topic", "/camera/depth/image_rect")
        self.declare_parameter("topic_state", "/hoop/estimate")
        self.declare_parameter("topic_obs", "/hoop/observation")
        self.declare_parameter("topic_debug", "/hoop/debug_point")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("camera_frame_id", "camera_color_optical_frame")
        self.declare_parameter("base_from_camera_xyz", DEFAULT_XYZ,
                               ParameterDescriptor(description="Translation of camera optical frame in base_link [m]"))
        self.declare_parameter("base_from_camera_quat_xyzw", DEFAULT_QUAT_XYZW,
                               ParameterDescriptor(description="Rotation R_base_cam as quaternion xyzw"))
        self.declare_parameter("rim_offset_m", [0.525, 0.150, 0.3505])
        self.declare_parameter("output_json", "")
        self.declare_parameter("auto_exit", True)

        self.segment = str(self.get_parameter("segment").value).strip().upper()
        self.bag = str(self.get_parameter("bag").value or "")
        share = get_package_share_directory("hoop_localizer")
        self.dataset_root = str(self.get_parameter("dataset_root").value or "").strip()
        if not self.dataset_root:
            self.dataset_root = os.path.join(share, "datasets")
        self.dataset_dir = os.path.join(self.dataset_root, self.segment)
        self.reference_root = str(self.get_parameter("reference_root").value or "").strip()
        if not self.reference_root:
            self.reference_root = os.path.join(self.dataset_root, "reference")
        if not os.path.isfile(os.path.join(self.dataset_dir, "dataset.json")):
            # fallback for source-tree execution
            alt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")
            if os.path.isfile(os.path.join(alt, self.segment, "dataset.json")):
                self.dataset_root = alt; self.dataset_dir = os.path.join(alt, self.segment)
                if not os.path.isfile(os.path.join(self.reference_root, "confidence_model.json")):
                    self.reference_root = os.path.join(alt, "reference")
        dj = json.load(open(os.path.join(self.dataset_dir, "dataset.json")))
        ef = int(self.get_parameter("expected_frames").value or 0)
        self.expected_frames = ef if ef > 0 else int(dj.get("frames"))

        self.frame_id = self.get_parameter("frame_id").value
        self.camera_frame_id = self.get_parameter("camera_frame_id").value
        self.t_base_cam = np.asarray(self.get_parameter("base_from_camera_xyz").value, np.float64).reshape(3)
        q = self.get_parameter("base_from_camera_quat_xyzw").value
        self.R_base_cam = quat_to_matrix(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        self.rim_d = np.asarray(self.get_parameter("rim_offset_m").value, np.float64).reshape(3)
        self.output_json = str(self.get_parameter("output_json").value or "").strip()
        self.auto_exit = bool(self.get_parameter("auto_exit").value)

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=50)
        self.pub_state = self.create_publisher(HoopState, self.get_parameter("topic_state").value, qos)
        self.pub_obs = self.create_publisher(HoopObservation, self.get_parameter("topic_obs").value, qos)
        self.pub_debug = self.create_publisher(PointStamped, self.get_parameter("topic_debug").value, qos)

        self.tf_broadcaster = StaticTransformBroadcaster(self)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = self.frame_id
        tf.child_frame_id = self.camera_frame_id
        tf.transform.translation.x = float(self.t_base_cam[0])
        tf.transform.translation.y = float(self.t_base_cam[1])
        tf.transform.translation.z = float(self.t_base_cam[2])
        n = math.sqrt(sum(float(v) * float(v) for v in q)) or 1.0
        tf.transform.rotation.x = float(q[0]) / n
        tf.transform.rotation.y = float(q[1]) / n
        tf.transform.rotation.z = float(q[2]) / n
        tf.transform.rotation.w = float(q[3]) / n
        self.tf_broadcaster.sendTransform(tf)

        self.confidence = ConfidenceTracker(os.path.join(self.reference_root, "confidence_model.json"))
        self.engine = OnlineE1GEngine(
            self.segment, self.dataset_dir, self.reference_root,
            expected_frames=self.expected_frames, on_final_row=self.on_final_row,
            log=self.get_logger().info)
        self.msg_q = queue.Queue()
        self.published = []
        self.total_state = 0; self.total_obs = 0; self.counts = {}
        self.done = threading.Event()
        self._finish_started = False
        self._finish_lock = threading.Lock()
        self.stop_worker = False
        self.worker = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker.start()

        sub_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=2000)
        self.create_subscription(CompressedImage, self.get_parameter("color_topic").value,
                                 self.on_color, sub_qos)
        self.create_subscription(Image, self.get_parameter("depth_topic").value,
                                 self.on_depth, sub_qos)
        self.get_logger().info(
            f"ONLINE_LOCALIZER_START segment={self.segment} expected_frames={self.expected_frames} "
            f"bag={self.bag} algorithm=E1G+OPT3 online; base_from_camera_quat={q} xyz={self.t_base_cam.tolist()}; "
            f"N30 confirmation delay=30 frames; reference_root={self.reference_root}")

    def on_color(self, msg):
        key = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        self.msg_q.put(("color", key, bytes(msg.data)))

    def on_depth(self, msg):
        key = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        self.msg_q.put(("depth", key, bytes(msg.data), str(msg.encoding), int(msg.height), int(msg.width)))

    def worker_loop(self):
        pending_color = {}
        pending_depth = {}
        color_order = []
        next_idx = 0
        while not self.stop_worker:
            item = self.msg_q.get()
            if item is None:
                break
            kind = item[0]
            if kind == "color":
                key = item[1]
                arr = np.frombuffer(item[2], np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                pending_color[key] = gray
                color_order.append(key)
            else:
                key = item[1]
                enc, h, w = item[3], item[4], item[5]
                if enc in ("32FC1", "32FC1; float32"):
                    dep = np.frombuffer(item[2], np.float32).reshape(h, w).copy()
                elif enc in ("16UC1", "mono16"):
                    dep = np.frombuffer(item[2], np.uint16).reshape(h, w).astype(np.float32) / 1000.0
                else:
                    dep = np.zeros((h, w), np.float32)
                pending_depth[key] = dep
            while color_order and color_order[0] in pending_depth:
                key = color_order.pop(0)
                gray = pending_color.pop(key)
                dep = pending_depth.pop(key)
                if next_idx >= self.expected_frames:
                    continue
                try:
                    self.engine.feed_frame(next_idx, gray, dep, (key[0], key[1]))
                except Exception as e:
                    self.get_logger().error(f"online engine error frame={next_idx}: {e!r}")
                    raise
                next_idx += 1
                if self.engine.done and next_idx >= self.expected_frames:
                    break
            if self.engine.done and next_idx >= self.expected_frames:
                self.finish()
                break

    def on_final_row(self, row, stamp):
        sec, nanosec = int(stamp["sec"]), int(stamp["nanosec"])
        conf = self.confidence.score(row)
        decision = str(row.get("publish_decision", ""))
        if decision == "INVALID" or int(row.get("publish_status", 1)) != 1:
            status_label = "INVALID"; status = STATUS_INVALID
        else:
            status_label = "MEASURED"; status = STATUS_MEASURED
        publish_label = str(row.get("publish_label", status_label))
        publish_conf = str(row.get("publish_confidence", ""))
        pose = row.get("pose")
        if pose is not None:
            rvec = np.asarray(pose[0], np.float64).reshape(3)
            tvec = np.asarray(pose[1], np.float64).reshape(3)
            R_cb = rodrigues(rvec)
            p_cam = R_cb @ self.rim_d + tvec
            p_base = self.R_base_cam @ p_cam + self.t_base_cam
        else:
            p_base = np.zeros(3, np.float64)
        corners = row.get("corners") or [[0.0, 0.0]] * 4
        flat = [float(v) for v in np.asarray(corners, np.float64).reshape(-1)[:8]]
        if len(flat) < 8:
            flat += [0.0] * (8 - len(flat))
        reason_text = str(row.get("publish_reason", ""))
        if reason_text in ("", "None", "NONE"):
            reason_text = "" if status_label == "MEASURED" else publish_label
        reason = reason_code(reason_text)
        frame_index = int(row.get("frame_index", self.total_state))

        state = HoopState()
        state.header.stamp.sec = sec; state.header.stamp.nanosec = nanosec
        state.header.frame_id = self.frame_id
        state.frame_index = frame_index
        state.position = Point(x=float(p_base[0]), y=float(p_base[1]), z=float(p_base[2]))
        state.position_std = 0.0
        state.status = int(status); state.basis = int(BASIS_BOARD); state.horizon_ms = 0.0
        state.reason = int(reason); state.reason_detail = reason_text or publish_label
        state.status_label = status_label; state.publish_label = publish_label
        state.publish_confidence = publish_conf
        state.publishable = bool(status_label == "MEASURED")
        state.board_conf = float(conf["board_conf"]); state.rim_conf = float(conf["rim_conf"])
        state.algorithm = "E1G+OPT3"
        # --- depth radar shadow dual-status fields (live depth image + final row) ---
        depth_img = None
        try:
            depth_img = self.engine.frames.get(frame_index)[1]
        except Exception:
            depth_img = None
        rad = compute_depth_radar(depth_img, self.engine.K, row)
        state.visual_status = status_label
        state.depth_status = str(rad.get("depth_status", "INVALID"))
        state.consistency = str(rad.get("consistency", "UNKNOWN"))
        state.center_diff_mm = float("nan")
        state.depth_position = Point(x=0.0, y=0.0, z=0.0)
        if state.depth_status == "MEASURED" and rad.get("depth_center_cam") is not None:
            p_d_cam = np.asarray(rad["depth_center_cam"], np.float64).reshape(3)
            p_d_base = self.R_base_cam @ p_d_cam + self.t_base_cam
            state.depth_position = Point(x=float(p_d_base[0]), y=float(p_d_base[1]), z=float(p_d_base[2]))
            if rad.get("center_diff_mm") is not None:
                state.center_diff_mm = float(rad["center_diff_mm"])

        obs = HoopObservation()
        obs.header.stamp.sec = sec; obs.header.stamp.nanosec = nanosec
        obs.header.frame_id = self.camera_frame_id
        obs.frame_index = frame_index
        obs.processed = True; obs.rim_found = False
        obs.board_corners = flat
        obs.board_corner_status = [1, 1, 1, 1] if status_label == "MEASURED" else [0, 0, 0, 0]
        obs.board_reproj_rms = float(row.get("rms", 0.0) or 0.0)
        obs.support = float(row.get("support", 0.0) or 0.0)
        try:
            obs.depth_evidence = int(row.get("depth_evidence", 0))
        except Exception:
            obs.depth_evidence = 0
        obs.depth_dz = float(row.get("depth_dz", 0.0) or 0.0)
        obs.depth_valid_ratio = float(row.get("depth_valid_ratio", 0.0) or 0.0)
        obs.error_code = int(reason); obs.error_detail = state.reason_detail
        obs.board_conf = state.board_conf; obs.rim_conf = state.rim_conf
        obs.publish_label = publish_label

        dbg = PointStamped()
        dbg.header.stamp.sec = sec; dbg.header.stamp.nanosec = nanosec
        dbg.header.frame_id = self.frame_id; dbg.point = state.position

        self.pub_state.publish(state)
        self.pub_obs.publish(obs)
        self.pub_debug.publish(dbg)
        self.total_state += 1; self.total_obs += 1
        self.counts[status_label] = self.counts.get(status_label, 0) + 1
        if self.output_json:
            self.published.append({
                "frame_index": frame_index, "sec": sec, "nanosec": nanosec,
                "frame_id": self.frame_id, "camera_frame_id": self.camera_frame_id,
                "position": [float(p_base[0]), float(p_base[1]), float(p_base[2])],
                "status_label": status_label, "status": int(status),
                "publish_label": publish_label, "publish_confidence": publish_conf,
                "board_conf": state.board_conf, "rim_conf": state.rim_conf,
                "board_corners": flat, "support": obs.support, "rms": obs.board_reproj_rms,
                "depth_evidence": int(obs.depth_evidence), "depth_dz": float(obs.depth_dz),
                "depth_valid_ratio": float(obs.depth_valid_ratio),
                "reason_detail": state.reason_detail, "algorithm": state.algorithm,
                "visual_status": state.visual_status, "depth_status": state.depth_status,
                "depth_position": [float(state.depth_position.x), float(state.depth_position.y), float(state.depth_position.z)],
                "center_diff_mm": (None if not np.isfinite(state.center_diff_mm) else float(state.center_diff_mm)),
                "consistency": state.consistency, "depth_radar_feasibility": rad.get("feasibility"),
                "conf_p30": float(conf["p30"]), "conf_p50": float(conf["p50"]),
                "conf_guard": bool(conf["conf_guard"]), "conf_depth_ood": bool(conf["depth_ood"]),
            })
        if frame_index % 50 == 0:
            self.get_logger().info(
                f"ONLINE {self.segment} frame={frame_index:04d} stamp={sec}.{nanosec:09d} "
                f"status={status_label} pos=({p_base[0]:.3f},{p_base[1]:.3f},{p_base[2]:.3f}) "
                f"board_conf={state.board_conf:.3f} rim_conf={state.rim_conf:.3f}")

    def finish(self):
        with self._finish_lock:
            if self._finish_started:
                return
            self._finish_started = True
        self.stop_worker = True
        try:
            self.msg_q.put(None)
        except Exception:
            pass
        summary = self.engine.summary()
        if self.output_json:
            os.makedirs(os.path.dirname(os.path.abspath(self.output_json)), exist_ok=True)
            def _jdefault(o):
                try:
                    return o.tolist()
                except Exception:
                    try:
                        return float(o)
                    except Exception:
                        return str(o)
            tmp = self.output_json + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({
                    "mode": "online", "segment": self.segment, "bag": self.bag,
                    "algorithm": "E1G+OPT3 online", "expected_frames": self.expected_frames,
                    "summary": summary, "states": self.published,
                    "rows": self.engine.rows,
                }, fh, default=_jdefault)
            os.replace(tmp, self.output_json)
        self.get_logger().info(
            f"ONLINE_DONE segment={self.segment} frames={self.total_state} "
            f"obs={self.total_obs} status_counts={self.counts} events={[(e['frame'],e['source']) for e in summary['events_final']]} "
            f"rollbacks={[(r['event_frame'],r['deadline']) for r in summary['rollbacks']]}")
        self.done.set()

    def report_total(self):
        print(f"HOOP_LOCALIZER_ONLINE_TOTAL segment={self.segment} "
              f"HoopState={self.total_state} HoopObservation={self.total_obs} "
              f"status_counts={self.counts}", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = OnlineLocalizer()
    try:
        while rclpy.ok() and not node.done.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, Exception) as e:
        if e.__class__.__name__ != "ExternalShutdownException" and not isinstance(e, KeyboardInterrupt):
            print(f"ONLINE_LOCALIZER_ERROR {e!r}", flush=True)
    finally:
        node.finish()
        try:
            node.worker.join(timeout=5.0)
        except Exception:
            pass
        node.report_total()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
