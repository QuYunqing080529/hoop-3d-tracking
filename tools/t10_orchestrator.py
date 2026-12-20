#!/usr/bin/env python3
"""One-command T10: static TF + localizer + recorder + paced replay."""
import argparse
import os
import signal
import subprocess
import sys
import time

BASE = "/mnt/f/bigtask"
ROS = "/opt/ros/jazzy"
INST = BASE + "/ros2_ws/install"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="/mnt/c/Users/admin/Downloads/"
                    "Stream_20261204_234019_315/"
                    "Stream_20261204_234019_315/recording.mcap")
    ap.add_argument("--out-bag", default=BASE + "/work/T10/out_bag")
    ap.add_argument("--clicks", default=BASE + "/data/frames/234019_315/"
                    "clicks_D.json")
    ap.add_argument("--baginfo", default=BASE + "/data/baginfo/"
                    "Stream_20261204_234019_315.json")
    args = ap.parse_args()

    src = f"source {ROS}/setup.bash 2>/dev/null; source {INST}/setup.bash 2>/dev/null; "
    env = os.environ.copy()
    env["AMENT_PREFIX_PATH"] = f"{INST}:" + env.get("AMENT_PREFIX_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{INST}/hoop_interfaces/lib:" + \
        env.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = (f"{INST}/hoop_interfaces/lib/python3.12/site-packages:"
                         f"{INST}/hoop_localizer/lib/python3.12/site-packages:"
                         + env.get("PYTHONPATH", ""))

    static_exec = "/opt/ros/jazzy/lib/tf2_ros/static_transform_publisher"
    localizer_exec = (INST + "/hoop_localizer/lib/hoop_localizer/localizer")
    logdir = BASE + "/work/T10"
    os.makedirs(logdir, exist_ok=True)
    logs = {}
    procs = {}

    def open_log(name):
        f = open(f"{logdir}/{name}.log", "w")
        logs[name] = f
        return f

    # static base_link -> camera_link
    procs["static"] = subprocess.Popen(
        [static_exec, "--x", "0", "--y", "0", "--z", "0",
         "--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
         "--frame-id", "base_link", "--child-frame-id", "camera_link"],
        stdout=open_log("static"), stderr=subprocess.STDOUT, env=env)
    procs["localizer"] = subprocess.Popen(
        [localizer_exec, "--ros-args",
         "-p", "topic_image:=/camera/color/image/compressed",
         "-p", "topic_depth:=/camera/depth/image_rect",
         "-p", "topic_obs:=/hoop/observation",
         "-p", "topic_state:=/hoop/estimate",
         "-p", "topic_debug:=/hoop/debug_point",
         "-p", f"clicks_path:={args.clicks}",
         "-p", f"baginfo_path:={args.baginfo}",
         "-p", "board_W_m:=1.050", "-p", "board_H_m:=0.750",
         "-p", "rim_offset_m:=[0.525, 0.15, 0.375]",
         "-p", "support_threshold:=0.45"],
        stdout=open_log("localizer"), stderr=subprocess.STDOUT, env=env)
    if os.path.exists(args.out_bag):
        subprocess.run(["rm", "-rf", args.out_bag], check=False)
    procs["recorder"] = subprocess.Popen(
        ["ros2", "bag", "record", "-s", "mcap", "-o", args.out_bag,
         "/hoop/estimate", "/hoop/observation"],
        stdout=open_log("recorder"), stderr=subprocess.STDOUT, env=env)
    time.sleep(5.0)
    replay = subprocess.Popen(
        [sys.executable, BASE + "/tools/t10_replay.py",
         "--bag", args.bag, "--timeout", "120"],
        stdout=open_log("replay"), stderr=subprocess.STDOUT, env=env)
    try:
        rc = replay.wait(timeout=600)
        print(f"T10_REPLAY_EXIT={rc}", flush=True)
    except subprocess.TimeoutExpired:
        replay.kill()
        print("T10_REPLAY_TIMEOUT", flush=True)
    time.sleep(2.0)
    rec = procs["recorder"]
    rec.send_signal(signal.SIGINT)
    try:
        rec.wait(timeout=30)
    except subprocess.TimeoutExpired:
        rec.kill()
        rec.wait()
    for name in ["localizer", "static"]:
        p = procs.get(name)
        if p is not None and p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    for f in logs.values():
        f.close()
    if os.path.isdir(args.out_bag):
        print(f"T10_OUT_BAG={args.out_bag}", flush=True)
    else:
        print("T10_NO_OUT_BAG", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
