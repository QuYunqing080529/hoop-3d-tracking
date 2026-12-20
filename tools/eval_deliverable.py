#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键评估交付结果（E1G 冻结 results）对人工逐帧参考标注的精度。

用法（在仓库根目录）:
    python3 tools/eval_deliverable.py
    python3 tools/eval_deliverable.py --json /tmp/eval_deliverable.json

读取:
    ros2_ws/src/hoop_localizer/datasets/<seg>/results.json   每帧冻结结果（corners / pose / publish_decision）
    ros2_ws/src/hoop_localizer/datasets/<seg>/baginfo.json   彩色内参 color.K
    ros2_ws/src/hoop_localizer/datasets/labels_human/<seg>_f*.json  人工逐帧参考标注（122 帧：A 6 / B 72 / C 44）

定义:
    corner_mean_px = 4 个角点 L2 误差的平均（预测 corners vs 参考标注 corners）
    hoop_mm        = 预测篮筐中心 与 参考篮筐中心 的 3D 距离 (mm)
                     参考篮筐中心：用参考标注 corners 做 PnP（cv2.SOLVEPNP_IPPE）→ pose → R(rvec)·D_RIM + tvec
                     预测篮筐中心：results.json 的 pose → R(rvec)·D_RIM + tvec
    pass5 / pass50 = 参考帧中 corner_mean_px ≤ 5 / hoop_mm ≤ 50 的帧数
    correct_publish5 = MEASURED 且 corner_mean_px ≤ 5；wrong_publish5 = MEASURED 且 corner_mean_px > 5
    false_reject5 = INVALID 且 corner_mean_px ≤ 5
    coverage = MEASURED / 总帧数（覆盖率，不是准确率）

结果应与 README / 作业说明文档中的 E1G 数字一致：
    A 6/6, 6/6, 0 错发 ; B 55/72, 64/72, 17 错发 ; C 41/44, 44/44, 3 错发
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    print("[ERROR] 需要 opencv-python (cv2)", file=sys.stderr)
    raise

W_BOARD, H_BOARD = 1.050, 0.750
D_RIM = np.array([0.525, 0.150, 0.3505], np.float64)
# 板系角点顺序：TL(0,H,0), TR(W,H,0), BR(W,0,0), BL(0,0,0)
OBJ = np.array([[0, H_BOARD, 0], [W_BOARD, H_BOARD, 0],
                [W_BOARD, 0, 0], [0, 0, 0]], np.float32)

EXPECTED = {
    "A": {"gold_n": 6,  "pass5": 6,  "pass50": 6,  "wrong_publish5": 0},
    "B": {"gold_n": 72, "pass5": 55, "pass50": 64, "wrong_publish5": 17},
    "C": {"gold_n": 44, "pass5": 41, "pass50": 44, "wrong_publish5": 3},
}


def pnp(corners, K):
    """同 tools/t9_tracker.py: solvePnPGeneric(IPPE)，取重投影 RMS 最小且 tz>0 的解。"""
    corners = np.asarray(corners, np.float64).astype(np.float32)
    ret, rvecs, tvecs, _ = cv2.solvePnPGeneric(OBJ, corners, K, np.zeros((5, 1)),
                                               flags=cv2.SOLVEPNP_IPPE)
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        t = np.asarray(tvec).reshape(3)
        if t[2] <= 0:
            continue
        proj, _ = cv2.projectPoints(OBJ, rvec, tvec, K, np.zeros((5, 1)))
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, np.asarray(rvec).reshape(3), t)
    if best is None:
        raise RuntimeError("PnP failed")
    return best


def hoop_center(pose):
    R, _ = cv2.Rodrigues(np.asarray(pose[0], np.float64).reshape(3, 1))
    return R @ D_RIM + np.asarray(pose[1], np.float64).reshape(3)


def eval_segment(seg, datasets, labels):
    rows = json.load(open(os.path.join(datasets, seg, "results.json"), encoding="utf-8"))["rows"]
    by = {int(r["frame_index"]): r for r in rows}
    baginfo = json.load(open(os.path.join(datasets, seg, "baginfo.json"), encoding="utf-8"))
    K = np.array(baginfo["color"]["K"], np.float64).reshape(3, 3)

    files = sorted(glob.glob(os.path.join(labels, f"{seg}_f*.json")))
    es = []
    for p in files:
        doc = json.load(open(p, encoding="utf-8"))
        f = int(doc["frame"])
        if f not in by:
            continue
        r = by[f]
        gc = np.asarray(doc["corners"], np.float64)
        pc = np.asarray(r["corners"], np.float64)
        corner_mean = float(np.mean(np.linalg.norm(pc - gc, axis=1)))
        _, grv, gtv = pnp(gc, K)
        pp = r.get("pose")
        if pp is None:
            hoop_mm = None
        else:
            hoop_mm = float(np.linalg.norm(hoop_center((pp[0], pp[1])) - hoop_center((grv, gtv))) * 1000.0)
        es.append({"frame": f, "corner_mean_px": corner_mean, "hoop_mm": hoop_mm,
                   "publish_decision": r.get("publish_decision")})

    cs = np.array([x["corner_mean_px"] for x in es]) if es else np.array([0.0])
    hs = np.array([x["hoop_mm"] for x in es if x["hoop_mm"] is not None]) if es else np.array([0.0])
    meas = [x for x in es if x["publish_decision"] == "MEASURED"]
    inval = [x for x in es if x["publish_decision"] != "MEASURED"]
    pass5 = int(sum(1 for x in es if x["corner_mean_px"] <= 5))
    pass50 = int(sum(1 for x in es if x["hoop_mm"] is not None and x["hoop_mm"] <= 50))
    out = {
        "seg": seg, "n_frames": len(rows), "gold_n": len(es),
        "measured": int(sum(1 for r in rows if r.get("publish_decision") == "MEASURED")),
        "invalid": int(sum(1 for r in rows if r.get("publish_decision") != "MEASURED")),
        "coverage": float(sum(1 for r in rows if r.get("publish_decision") == "MEASURED")) / max(1, len(rows)),
        "corner_mean": float(np.mean(cs)), "corner_median": float(np.median(cs)),
        "corner_p90": float(np.percentile(cs, 90)),
        "hoop_median": float(np.median(hs)), "hoop_p90": float(np.percentile(hs, 90)),
        "pass5": pass5, "pass50": pass50,
        "pass5_measured": int(sum(1 for x in meas if x["corner_mean_px"] <= 5)),
        "pass50_measured": int(sum(1 for x in meas if x["hoop_mm"] is not None and x["hoop_mm"] <= 50)),
        "correct_publish5": int(sum(1 for x in meas if x["corner_mean_px"] <= 5)),
        "wrong_publish5": int(sum(1 for x in meas if x["corner_mean_px"] > 5)),
        "false_reject5": int(sum(1 for x in inval if x["corner_mean_px"] <= 5)),
        "correct_publish50": int(sum(1 for x in meas if x["hoop_mm"] is not None and x["hoop_mm"] <= 50)),
        "wrong_publish50": int(sum(1 for x in meas if x["hoop_mm"] is not None and x["hoop_mm"] > 50)),
        "false_reject50": int(sum(1 for x in inval if x["hoop_mm"] is not None and x["hoop_mm"] <= 50)),
    }
    # 连续跳变（相邻帧四角平均位移）
    jumps = [float(np.mean(np.linalg.norm(np.asarray(b["corners"], float) - np.asarray(a["corners"], float), axis=1)))
             for a, b in zip(rows[:-1], rows[1:])]
    out["jump_median"] = float(np.median(jumps)) if jumps else 0.0
    out["jump_p90"] = float(np.percentile(jumps, 90)) if jumps else 0.0
    out["jump_max"] = float(np.max(jumps)) if jumps else 0.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ds = os.path.join(root, "ros2_ws", "src", "hoop_localizer", "datasets")
    ap.add_argument("--datasets", default=ds, help="datasets 目录（默认 ros2_ws/src/hoop_localizer/datasets）")
    ap.add_argument("--labels", default=None, help="人工参考标注目录（默认 <datasets>/labels_human）")
    ap.add_argument("--json", default=None, help="可选：把结果写成 JSON")
    ap.add_argument("--no-check", action="store_true", help="不校验 EXPECTED 基线数字")
    a = ap.parse_args()
    labels = a.labels or os.path.join(a.datasets, "labels_human")

    res = {}
    for seg in ["A", "B", "C"]:
        res[seg] = eval_segment(seg, a.datasets, labels)

    print("段  帧数  MEASURED/INVALID 覆盖    参考帧  ≤5px      ≤50mm     错发     误拒")
    for seg, x in res.items():
        print(f"{seg}  {x['n_frames']:4d}  {x['measured']:7d}/{x['invalid']:<4d}  {x['coverage']*100:5.1f}%  "
              f"{x['gold_n']:4d}  {x['pass5']:2d}/{x['gold_n']:<3d}  {x['pass50']:2d}/{x['gold_n']:<3d}  "
              f"{x['wrong_publish5']:2d}/{x['gold_n']:<3d}  {x['false_reject5']:2d}/{x['gold_n']:<3d}")
    print()
    for seg, x in res.items():
        print(f"{seg}: median/P90 corner = {x['corner_median']:.2f}/{x['corner_p90']:.2f} px ; "
              f"hoop median/P90 = {x['hoop_median']:.1f}/{x['hoop_p90']:.1f} mm ; "
              f"jump median/P90/max = {x['jump_median']:.2f}/{x['jump_p90']:.2f}/{x['jump_max']:.2f} px")

    ok = True
    if not a.no_check:
        for seg, exp in EXPECTED.items():
            for k, v in exp.items():
                if int(res[seg][k]) != int(v):
                    print(f"[CHECK-FAIL] {seg}.{k}: got {res[seg][k]}, expected {v}")
                    ok = False
        print("\nBASELINE CHECK:", "PASS (A 6/6, 6/6, 0 | B 55/72, 64/72, 17 | C 41/44, 44/44, 3)" if ok else "FAIL")
    if a.json:
        json.dump({"result": res, "baseline_check_ok": ok}, open(a.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
