#!/usr/bin/env python3
"""T9b postprocess: figures, pose-change stats, contact sheet."""
import datetime
import json
import math
import os
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T9b"
BAG = ("/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/"
       "Stream_20261204_234019_315/recording.mcap")
TOPIC = "/camera/color/image/compressed"
EDGES = ["top", "right", "bottom", "left"]


def load_rows():
    d = json.load(open(OUT + "/track.json"))
    rows = {}
    for direction in ("forward", "backward"):
        for r in d[direction]["rows"]:
            rows[r["index"]] = r
    return d, rows


def support_plot(d, rows):
    fig, ax = plt.subplots(figsize=(12, 4))
    for direction, color in (("forward", "tab:blue"),
                             ("backward", "tab:orange")):
        xs = [r["index"] for r in d[direction]["rows"]]
        ys = [r["support"] for r in d[direction]["rows"]]
        ax.plot(xs, ys, "-o", ms=2, lw=1.5, color=color, label=direction)
    ax.axvspan(105, 129, color="tab:red", alpha=0.15,
               label="known occlusion 105–129")
    ax.axhline(0.40, color="0.3", ls="--", lw=1, label="loss threshold 0.40")
    ax.set_xlabel("0-based frame index")
    ax.set_ylabel("edge support")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + "/t9_support.png", dpi=150)
    plt.close(fig)


def edge_plot(d):
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = {"top": "tab:red", "right": "tab:green",
              "bottom": "tab:blue", "left": "tab:purple"}
    for e in EDGES:
        xs, ys = [], []
        for direction in ("forward", "backward"):
            for r in d[direction]["rows"]:
                if r.get("edges") and r["edges"].get(e):
                    xs.append(r["index"])
                    ys.append(r["edges"][e]["delta"])
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order], ".", ms=3,
                color=colors[e], label=e)
    ax.axvspan(105, 129, color="tab:red", alpha=0.15)
    ax.axhline(2.0, color="0.4", ls="--", lw=1)
    ax.axhline(-2.0, color="0.4", ls="--", lw=1)
    ax.set_xlabel("0-based frame index")
    ax.set_ylabel("per-edge delta_e (px)")
    ax.set_ylim(-2.5, 2.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT + "/t9_edge_offsets.png", dpi=150)
    plt.close(fig)


def rot_deg(rv1, rv2):
    R1, _ = cv2.Rodrigues(np.asarray(rv1).reshape(3, 1))
    R2, _ = cv2.Rodrigues(np.asarray(rv2).reshape(3, 1))
    tr = np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(tr))


def pose_stats(d):
    out = {}
    for direction in ("forward", "backward"):
        rows = [r for r in d[direction]["rows"]
                if r.get("ok") and r.get("pose")]
        changes = []
        for a, b in zip(rows, rows[1:]):
            if abs(b["index"] - a["index"]) != 1:
                continue
            t1 = np.asarray(a["pose"][1])
            t2 = np.asarray(b["pose"][1])
            dt = float(np.linalg.norm(t2 - t1) * 1000.0)
            dr = rot_deg(a["pose"][0], b["pose"][0])
            changes.append({"a": a["index"], "b": b["index"],
                            "dt_mm": dt, "dr_deg": dr})
        if changes:
            dts = np.array([c["dt_mm"] for c in changes])
            drs = np.array([c["dr_deg"] for c in changes])
            med_t = float(np.median(dts))
            med_r = float(np.median(drs))
            mad_t = float(np.median(np.abs(dts - med_t)))
            mad_r = float(np.median(np.abs(drs - med_r)))
            sudden = [c for c in changes
                      if c["dt_mm"] > max(med_t + 3 * mad_t, 20.0)
                      or c["dr_deg"] > max(med_r + 3 * mad_r, 2.0)]
            out[direction] = {
                "n": len(changes),
                "dt_mm_mean": float(dts.mean()), "dt_mm_median": med_t,
                "dt_mm_p95": float(np.percentile(dts, 95)),
                "dt_mm_max": float(dts.max()),
                "dr_deg_mean": float(drs.mean()), "dr_deg_median": med_r,
                "dr_deg_p95": float(np.percentile(drs, 95)),
                "dr_deg_max": float(drs.max()),
                "sudden": sudden,
            }
    return out


def read_frames(indices):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=BAG, storage_id="mcap"),
                rosbag2_py.ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr"))
    want = set(indices)
    out = {}
    n = 0
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic != TOPIC:
            continue
        if n in want:
            msg = deserialize_message(data, CompressedImage)
            arr = np.frombuffer(bytes(msg.data), np.uint8)
            out[n] = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        n += 1
        if len(out) == len(want):
            break
    return out


def contact_sheet(rows):
    indices = list(range(0, 194, 10))
    imgs = read_frames(indices)
    thumbs = []
    for idx in indices:
        img = imgs.get(idx)
        if img is None:
            continue
        r = rows.get(idx)
        im = img.copy()
        if r and r.get("ok") and r.get("corners"):
            c = np.asarray(r["corners"], np.float64)
            q = np.vstack([c, c[0]]).astype(np.int32)
            cv2.polylines(im, [q], True, (0, 255, 255), 2, cv2.LINE_AA)
            for p in c:
                cv2.circle(im, tuple(np.round(p).astype(int)), 4,
                           (0, 255, 255), -1)
            txt = f"{idx} ok s={r['support']:.2f}"
            color = (0, 255, 0)
        else:
            txt = f"{idx} no pose"
            color = (0, 0, 255)
        cv2.putText(im, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, 2, cv2.LINE_AA)
        thumbs.append(cv2.resize(im, (320, 240)))
    cols = 5
    rows_n = math.ceil(len(thumbs) / cols)
    sheet = np.zeros((rows_n * 240, cols * 320, 3), np.uint8)
    for i, im in enumerate(thumbs):
        y, x = divmod(i, cols)
        sheet[y * 240:(y + 1) * 240, x * 320:(x + 1) * 320] = im
    cv2.imwrite(OUT + "/t9_track_contact.png", sheet)
    return len(thumbs)


def main():
    d, rows = load_rows()
    support_plot(d, rows)
    edge_plot(d)
    stats = pose_stats(d)
    n_contact = contact_sheet(rows)
    if os.path.exists(BASE + "/work/T9/t9_searchmask.png"):
        shutil.copyfile(BASE + "/work/T9/t9_searchmask.png",
                        OUT + "/t9_searchmask.png")
    summary = {
        "forward_frames": len(d["forward"]["rows"]),
        "forward_loss_frame": d["forward"]["loss_frame"],
        "backward_frames": len(d["backward"]["rows"]),
        "backward_loss_frame": d["backward"]["loss_frame"],
        "contact_frames": n_contact,
        "pose_stats": stats,
        "support_min_forward": min(r["support"] for r in d["forward"]["rows"]),
        "support_min_backward": min(r["support"] for r in d["backward"]["rows"]),
        "support_mean_forward": float(np.mean([r["support"] for r in d["forward"]["rows"]])),
        "support_mean_backward": float(np.mean([r["support"] for r in d["backward"]["rows"]])),
    }
    with open(OUT + "/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
