"""E1G+OPT3 hoop localizer replay node for ROS 2 delivery.

This node replays the frozen E1G/OPT3 per-frame results (including the corrected
continuous confidence scores) as ROS 2 messages with deterministic source
timestamps. It does NOT modify the frozen E1G rules and does NOT claim to be a
30 fps online implementation.

Outputs:
  /hoop/estimate   (hoop_interfaces/HoopState)      in base_link
  /hoop/observation(hoop_interfaces/HoopObservation) in camera_color_optical_frame
  /hoop/debug_point(geometry_msgs/PointStamped)      in base_link
  static TF base_link -> camera_color_optical_frame
"""
import json
import math
import os
import sys

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PointStamped, TransformStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import StaticTransformBroadcaster

from hoop_interfaces.msg import HoopObservation, HoopState

STATUS_MEASURED = HoopState.STATUS_MEASURED
STATUS_INVALID = HoopState.STATUS_INVALID
BASIS_BOARD = HoopState.BASIS_BOARD
REASON_NONE = HoopState.REASON_NONE
REASON_NO_BOARD = HoopState.REASON_NO_BOARD
REASON_OCCLUDED = HoopState.REASON_OCCLUDED
REASON_DEGENERATE = HoopState.REASON_DEGENERATE
REASON_NO_PLANE = HoopState.REASON_NO_PLANE
REASON_PROCESS_ERROR = HoopState.REASON_PROCESS_ERROR

# Default camera-optical -> base_link extrinsic: identity (handheld camera =
# base_link).  base_link and camera_color_optical_frame coincide; position in
# HoopState is p_cam = R(rvec)@rim_offset + tvec directly.
# Default extrinsic: handheld rig, base_link is coincident with the color camera
# optical frame (identity rotation and translation).  Override with ROS
# parameters base_from_camera_quat_xyzw / base_from_camera_xyz for a different rig.
DEFAULT_QUAT_XYZW = [0.0, 0.0, 0.0, 1.0]
DEFAULT_XYZ = [0.0, 0.0, 0.0]


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], np.float64)


def rodrigues(rvec):
    r = np.asarray(rvec, np.float64).reshape(3)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]], np.float64)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def reason_code(text):
    s = str(text or "").upper()
    if not s or s == "NONE":
        return REASON_NONE
    if "OCCLUD" in s:
        return REASON_OCCLUDED
    if "PLANE" in s or "DEPTH" in s:
        return REASON_NO_PLANE
    if "DEGENERATE" in s or "PARTIAL" in s:
        return REASON_DEGENERATE
    if "SOLVE" in s or "VISUAL" in s or "BOARD" in s:
        return REASON_NO_BOARD
    return REASON_DEGENERATE


class Localizer(Node):
    def __init__(self):
        super().__init__("hoop_localizer")
        self.declare_parameter("segment", "A")
        self.declare_parameter("dataset_root", "")
        self.declare_parameter("topic_state", "/hoop/estimate")
        self.declare_parameter("topic_obs", "/hoop/observation")
        self.declare_parameter("topic_debug", "/hoop/debug_point")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("camera_frame_id", "camera_color_optical_frame")
        self.declare_parameter(
            "base_from_camera_xyz", DEFAULT_XYZ,
            ParameterDescriptor(description="Translation of camera optical frame in base_link [m]"))
        self.declare_parameter(
            "base_from_camera_quat_xyzw", DEFAULT_QUAT_XYZW,
            ParameterDescriptor(description="Rotation R_base_cam as quaternion xyzw"))
        self.declare_parameter(
            "rim_offset_m", [0.525, 0.150, 0.3505],
            ParameterDescriptor(description="Measured equivalent rim center offset in board frame [m]"))
        self.declare_parameter("board_W_m", 1.050)
        self.declare_parameter("board_H_m", 0.750)
        self.declare_parameter("publish_hz", 30.0)
        self.declare_parameter("auto_exit", True)

        self.segment = str(self.get_parameter("segment").value).strip().upper()
        self.root = str(self.get_parameter("dataset_root").value or "").strip()
        if not self.root:
            self.root = os.path.join(
                get_package_share_directory("hoop_localizer"), "datasets")
        self.dataset_dir = os.path.join(self.root, self.segment)
        if not os.path.isfile(os.path.join(self.dataset_dir, "results.json")) and \
                os.path.isfile(os.path.join(self.root, "results.json")):
            self.dataset_dir = self.root

        self.topic_state = self.get_parameter("topic_state").value
        self.topic_obs = self.get_parameter("topic_obs").value
        self.topic_debug = self.get_parameter("topic_debug").value
        self.frame_id = self.get_parameter("frame_id").value
        self.camera_frame_id = self.get_parameter("camera_frame_id").value
        self.t_base_cam = np.asarray(
            self.get_parameter("base_from_camera_xyz").value, np.float64).reshape(3)
        q = self.get_parameter("base_from_camera_quat_xyzw").value
        self.R_base_cam = quat_to_matrix(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        self.rim_d = np.asarray(self.get_parameter("rim_offset_m").value, np.float64).reshape(3)
        self.publish_hz = float(self.get_parameter("publish_hz").value)
        self.auto_exit = bool(self.get_parameter("auto_exit").value)

        self.results = json.load(open(os.path.join(self.dataset_dir, "results.json")))
        self.conf = json.load(open(os.path.join(self.dataset_dir, "confidence.json")))
        self.meta = json.load(open(os.path.join(self.dataset_dir, "meta.json")))
        dj_path = os.path.join(self.dataset_dir, "dataset.json")
        self.dataset_info = json.load(open(dj_path)) if os.path.isfile(dj_path) else {}
        self.depth_by_frame = {}
        dr_path = os.path.join(self.dataset_dir, "depth_radar.json")
        if os.path.isfile(dr_path):
            try:
                dr = json.load(open(dr_path))
                for item in dr.get("rows", []):
                    self.depth_by_frame[int(item.get("frame", len(self.depth_by_frame)))] = item
            except Exception as e:
                self.get_logger().warning(f"depth_radar.json load failed: {e}")
        self.rows = self.results.get("rows", [])
        self.stamps = self.meta.get("stamps", [])
        if len(self.rows) != len(self.stamps):
            raise RuntimeError(
                f"results rows ({len(self.rows)}) != meta stamps ({len(self.stamps)})")
        scores = self.conf.get("scores", [])
        self.conf_by_frame = {}
        for item in scores:
            self.conf_by_frame[int(item.get("frame", len(self.conf_by_frame)))] = item
        if len(self.conf_by_frame) != len(self.rows):
            # fall back to positional alignment if frame fields are absent
            self.conf_by_frame = {i: item for i, item in enumerate(scores)}
        self.algorithm = self.dataset_info.get("algorithm", self.results.get("meta", {}).get("variant", "E1G+OPT3"))
        self.index = 0
        self.done = False
        self.total_obs = 0
        self.total_state = 0
        self.counts = {}

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=50)
        self.pub_state = self.create_publisher(HoopState, self.topic_state, qos)
        self.pub_obs = self.create_publisher(HoopObservation, self.topic_obs, qos)
        self.pub_debug = self.create_publisher(PointStamped, self.topic_debug, qos)

        # Static TF makes base_link <-> camera_color_optical_frame explicit.
        self.tf_broadcaster = StaticTransformBroadcaster(self)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = self.frame_id
        tf.child_frame_id = self.camera_frame_id
        tf.transform.translation.x = float(self.t_base_cam[0])
        tf.transform.translation.y = float(self.t_base_cam[1])
        tf.transform.translation.z = float(self.t_base_cam[2])
        qv = self.get_parameter("base_from_camera_quat_xyzw").value
        n = math.sqrt(sum(float(v) * float(v) for v in qv))
        if n < 1e-15:
            n = 1.0
        tf.transform.rotation.x = float(qv[0]) / n
        tf.transform.rotation.y = float(qv[1]) / n
        tf.transform.rotation.z = float(qv[2]) / n
        tf.transform.rotation.w = float(qv[3]) / n
        self.tf_broadcaster.sendTransform(tf)

        self.get_logger().info(
            f"Loaded segment={self.segment} frames={len(self.rows)} "
            f"algorithm={self.algorithm} dataset={self.dataset_dir}; "
            f"state_frame={self.frame_id} camera_frame={self.camera_frame_id} "
            f"base_from_camera_quat_xyzw={qv} xyz={self.t_base_cam.tolist()}")
        period = 1.0 / self.publish_hz if self.publish_hz > 0 else 0.03
        self.timer = self.create_timer(period, self.on_timer)

    def publish_one(self):
        if self.index >= len(self.rows):
            self.finish()
            return
        idx = self.index
        row = self.rows[idx]
        stamp_info = self.stamps[idx]
        st = row.get("stamp")
        if isinstance(stamp_info, dict):
            sec, nanosec = int(stamp_info.get("sec", 0)), int(stamp_info.get("nanosec", 0))
        else:
            sec, nanosec = 0, 0
        conf = self.conf_by_frame.get(int(row.get("frame_index", idx)), {})
        decision = str(row.get("publish_decision", ""))
        if decision == "INVALID" or int(row.get("publish_status", 1)) != 1:
            status_label = "INVALID"
            status = STATUS_INVALID
        else:
            status_label = "MEASURED"
            status = STATUS_MEASURED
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

        state = HoopState()
        state.header.stamp.sec = sec
        state.header.stamp.nanosec = nanosec
        state.header.frame_id = self.frame_id
        state.frame_index = int(row.get("frame_index", idx))
        state.position = Point(x=float(p_base[0]), y=float(p_base[1]), z=float(p_base[2]))
        state.position_std = 0.0
        state.status = int(status)
        state.basis = int(BASIS_BOARD)
        state.horizon_ms = 0.0
        state.reason = int(reason)
        state.reason_detail = reason_text or publish_label
        state.status_label = status_label
        state.publish_label = publish_label
        state.publish_confidence = publish_conf
        state.board_conf = float(conf.get("board_conf", float("nan")))
        state.rim_conf = float(conf.get("rim_conf", float("nan")))
        state.algorithm = str(self.algorithm)
        state.publishable = bool(status_label == "MEASURED")
        # --- depth radar shadow dual-status fields ---
        rad = self.depth_by_frame.get(int(row.get("frame_index", idx)), {})
        state.visual_status = status_label
        dstatus = str(rad.get("depth_status", "UNKNOWN"))
        state.depth_status = dstatus
        state.center_diff_mm = float("nan")
        state.depth_position = Point(x=0.0, y=0.0, z=0.0)
        if dstatus == "MEASURED" and rad.get("depth_center_cam") is not None:
            p_d_cam = np.asarray(rad["depth_center_cam"], np.float64).reshape(3)
            p_d_base = self.R_base_cam @ p_d_cam + self.t_base_cam
            state.depth_position = Point(x=float(p_d_base[0]), y=float(p_d_base[1]), z=float(p_d_base[2]))
            if rad.get("center_diff_mm") is not None:
                state.center_diff_mm = float(rad["center_diff_mm"])
        state.consistency = str(rad.get("consistency", "UNKNOWN"))

        obs = HoopObservation()
        obs.header.stamp.sec = sec
        obs.header.stamp.nanosec = nanosec
        obs.header.frame_id = self.camera_frame_id
        obs.frame_index = state.frame_index
        obs.processed = True
        obs.rim_found = False
        obs.board_corners = flat
        obs.board_corner_status = [1, 1, 1, 1] if status_label == "MEASURED" else [0, 0, 0, 0]
        obs.board_reproj_rms = float(row.get("rms", 0.0) or 0.0)
        obs.support = float(row.get("support", 0.0) or 0.0)
        dv = row.get("depth_evidence", 0)
        try:
            dv = int(dv)
        except Exception:
            dv = 0
        obs.depth_evidence = dv
        obs.depth_dz = float(row.get("depth_dz", 0.0) or 0.0)
        obs.depth_valid_ratio = float(row.get("depth_valid_ratio", 0.0) or 0.0)
        obs.error_code = int(reason)
        obs.error_detail = state.reason_detail
        obs.board_conf = state.board_conf
        obs.rim_conf = state.rim_conf
        obs.publish_label = publish_label

        dbg = PointStamped()
        dbg.header.stamp.sec = sec
        dbg.header.stamp.nanosec = nanosec
        dbg.header.frame_id = self.frame_id
        dbg.point = state.position

        self.pub_state.publish(state)
        self.pub_obs.publish(obs)
        self.pub_debug.publish(dbg)
        self.total_state += 1
        self.total_obs += 1
        self.counts[status_label] = self.counts.get(status_label, 0) + 1
        if idx % 50 == 0:
            self.get_logger().info(
                f"{self.segment} frame={state.frame_index:04d} "
                f"stamp={sec}.{nanosec:09d} status={status_label} "
                f"pos=({p_base[0]:.3f},{p_base[1]:.3f},{p_base[2]:.3f}) "
                f"board_conf={state.board_conf:.3f} rim_conf={state.rim_conf:.3f}")
        self.index += 1
        if self.index >= len(self.rows):
            self.finish()

    def on_timer(self):
        self.publish_one()

    def finish(self):
        if self.done:
            return
        self.done = True
        try:
            self.timer.cancel()
        except Exception:
            pass
        self.get_logger().info(
            f"REPLAY_DONE segment={self.segment} frames={self.total_state} "
            f"obs={self.total_obs} status_counts={self.counts}")

    def report_total(self):
        print(f"HOOP_LOCALIZER_TOTAL segment={self.segment} "
              f"HoopState={self.total_state} HoopObservation={self.total_obs} "
              f"status_counts={self.counts}", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = Localizer()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        node.report_total()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
