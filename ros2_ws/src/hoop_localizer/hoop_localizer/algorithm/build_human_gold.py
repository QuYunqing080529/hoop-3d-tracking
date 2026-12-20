#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""Convert old 8-point human clicks into 4-corner gold labels + dataset index.

Inputs (read-only):
  /mnt/f/bigtask/data/frames/{234019_315,233804_453,233735_531}/clicks_*.json
  /mnt/f/bigtask/work/G4_E2{a,b,c}/clicks_blind_*.json
  /mnt/f/bigtask/work/G1_demo/b_full_C1.json
  /mnt/f/bigtask_ml/data/sample_list.json

Outputs:
  /mnt/f/bigtask_ml/data/labels_human/<id>.json        (39 gold frames)
  /mnt/f/bigtask_ml/data/dataset_index.json            (128 frames)
  /mnt/f/bigtask_ml/reports/ML2c_human_gold.md
"""
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

ROOT = "/mnt/f/bigtask_ml"
OLD = "/mnt/f/bigtask"
CLICK_DIRS = {
    "A": [os.path.join(OLD, "data/frames/234019_315")],
    "C": [os.path.join(OLD, "data/frames/233804_453")],
    "B": [
        os.path.join(OLD, "data/frames/233735_531"),
        os.path.join(OLD, "work/G4_E2a"),
        os.path.join(OLD, "work/G4_E2b"),
        os.path.join(OLD, "work/G4_E2c"),
    ],
}
B_C1 = os.path.join(OLD, "work/G1_demo/b_full_C1.json")
SAMPLE_LIST = os.path.join(ROOT, "data/sample_list.json")
LABELS_HUMAN = os.path.join(ROOT, "data/labels_human")
DATASET_INDEX = os.path.join(ROOT, "data/dataset_index.json")
REPORT = os.path.join(ROOT, "reports/ML2c_human_gold.md")
EXTRACT_LOG = os.path.join(ROOT, "logs/extract_human_frames.json")

# Canonical click file for frames with multiple independent click sets.
# Single-click frames use their only file.  Remaining files stay as
# repeatability variants recorded in the report.
PRIMARY = {
    "A_f0096": "data/frames/234019_315/clicks_A.json",
    "B_f0000": "data/frames/233735_531/clicks_E.json",
    "B_f0079": "data/frames/233735_531/clicks_f79.json",
    "B_f0228": "data/frames/233735_531/clicks_f228.json",
    "B_f0229": "data/frames/233735_531/clicks_f229.json",
}


def line_through(p0, p1):
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    length = (dx * dx + dy * dy) ** 0.5
    a, b = -dy / length, dx / length
    return a, b, -(a * x0 + b * y0)


def intersect(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    return np.array([(b1 * c2 - b2 * c1) / det,
                     (c1 * a2 - c2 * a1) / det], np.float64)


def human_corners(points):
    p = np.asarray(points, np.float64)
    lines = [line_through(p[0], p[1]), line_through(p[2], p[3]),
             line_through(p[4], p[5]), line_through(p[6], p[7])]
    # Same order as tools/t9_tracker.py::human_corners: TL, TR, BR, BL
    return np.array([
        intersect(lines[0], lines[3]),
        intersect(lines[0], lines[1]),
        intersect(lines[2], lines[1]),
        intersect(lines[2], lines[3]),
    ], np.float64)


def category_of(seg, r):
    """Same rule as scripts/make_sample_list.py::category_of."""
    reason = r["state_reason"]
    sup = float(r["support"])
    if reason == 6:
        return "occluded"
    if reason == 9:
        return "degenerate"
    if seg == "B" and 79 <= r["frame_index"] <= 228 and r["status"] == 1:
        return "inner_mislock"
    if reason == 4 and seg == "B" and sup < 0.4:
        return "low_support"
    if reason == 4:
        return "no_board"
    if sup < 0.4:
        return "low_support"
    return "normal"


def load_clicks():
    grouped = defaultdict(list)
    expected_order = ["top", "top", "right", "right",
                      "bottom", "bottom", "left", "left"]
    for seg, dirs in CLICK_DIRS.items():
        for d in dirs:
            for path in sorted(glob.glob(os.path.join(d, "clicks_*.json"))):
                doc = json.load(open(path))
                rel = os.path.relpath(path, OLD)
                idx = int(doc["frame"].lstrip("f"))
                assert doc["order"] == expected_order, path
                assert len(doc["points"]) == 8, path
                assert float(doc.get("scale", 1.0)) == 1.0, path
                assert doc.get("reference") == "outer+sleeve", path
                corners = human_corners(doc["points"])
                grouped[f"{seg}_f{idx:04d}"].append({
                    "origin": rel,
                    "path": path,
                    "frame_index": idx,
                    "seg": seg,
                    "corners": corners,
                    "status": doc.get("status"),
                    "tag": doc.get("tag"),
                    "occluded_edges": doc.get("occluded_edges"),
                })
    assert len(grouped) == 39, f"expected 39 unique human frames, got {len(grouped)}"
    return grouped


def r2(arr):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in arr]


def main():
    os.makedirs(LABELS_HUMAN, exist_ok=True)
    grouped = load_clicks()
    b_rows = json.load(open(B_C1))["rows"]
    sample_doc = json.load(open(SAMPLE_LIST))
    sample_unique = [s for s in sample_doc["samples"] if not s["is_duplicate"]]
    sample_by_id = {s["id"]: s for s in sample_unique}
    sample_ids = set(sample_by_id)

    # Canonical click per human frame + gold labels.
    canonical = {}
    repeatability = []
    for hid in sorted(grouped, key=lambda k: (
            {"A": 0, "B": 1, "C": 2}[k[0]], int(k.split("_f")[1]))):
        variants = sorted(grouped[hid], key=lambda v: v["origin"])
        if hid in PRIMARY:
            picks = [v for v in variants if v["origin"] == PRIMARY[hid]]
            assert len(picks) == 1, f"bad PRIMARY for {hid}"
            canon = picks[0]
        else:
            assert len(variants) == 1, f"{hid}: {len(variants)} clicks, no PRIMARY"
            canon = variants[0]
        canonical[hid] = canon
        seg = canon["seg"]
        frame = canon["frame_index"]
        doc = {
            "seg": seg,
            "frame": frame,
            "corners": r2(canon["corners"]),
            "source": "human_old",
            "origin": canon["origin"],
        }
        with open(os.path.join(LABELS_HUMAN, hid + ".json"), "w") as fp:
            json.dump(doc, fp, indent=2, ensure_ascii=False)
        if len(variants) > 1:
            pairs = []
            for i in range(len(variants)):
                for j in range(i + 1, len(variants)):
                    dist = np.linalg.norm(
                        variants[i]["corners"] - variants[j]["corners"], axis=1)
                    pairs.append({
                        "a": variants[i]["origin"],
                        "b": variants[j]["origin"],
                        "mean": float(dist.mean()),
                        "max": float(dist.max()),
                        "per_corner": dist.tolist(),
                    })
            repeatability.append({
                "id": hid,
                "variants": variants,
                "pairs": pairs,
            })

    # Dataset index: 100 unique sample frames + 28 out-of-sample human frames.
    frames = []
    for s in sample_unique:
        hid = s["id"]
        has_h = hid in canonical
        frames.append({
            "id": hid,
            "seg": s["seg"],
            "frame_index": int(s["frame_index"]),
            "category": s["category"],
            "has_human": has_h,
            "human_src": canonical[hid]["origin"] if has_h else None,
            "in_sample": True,
        })
    out_human = [
        hid for hid in canonical
        if hid not in sample_ids
    ]
    assert len(out_human) == 28, f"expected 28 out-of-sample human, got {len(out_human)}"
    for hid in sorted(out_human, key=lambda k: (
            {"A": 0, "B": 1, "C": 2}[k[0]], int(k.split("_f")[1]))):
        c = canonical[hid]
        seg = c["seg"]
        frame = c["frame_index"]
        assert seg == "B", f"unexpected out-of-sample seg {seg}"
        r = b_rows[frame]
        frames.append({
            "id": hid,
            "seg": seg,
            "frame_index": frame,
            "category": category_of(seg, r),
            "has_human": True,
            "human_src": c["origin"],
            "in_sample": False,
        })
    order = {"A": 0, "B": 1, "C": 2}
    frames.sort(key=lambda x: (order[x["seg"]], x["frame_index"]))
    assert len(frames) == 128
    assert len({x["id"] for x in frames}) == 128
    missing_png = [
        x["id"] for x in frames
        if not os.path.isfile(os.path.join(ROOT, "data/frames", x["id"] + ".png"))
    ]
    if missing_png:
        raise SystemExit(f"missing PNG for dataset frames: {missing_png}")

    human_by_cat = Counter(f"{x['seg']}:{x['category']}"
                           for x in frames if x["has_human"])
    sample_by_cat = Counter(f"{x['seg']}:{x['category']}" for x in frames
                            if x["in_sample"])
    sample_human_by_cat = Counter(f"{x['seg']}:{x['category']}" for x in frames
                                  if x["in_sample"] and x["has_human"])
    out_by_cat = Counter(f"{x['seg']}:{x['category']}" for x in frames
                         if not x["in_sample"])
    index_doc = {
        "meta": {
            "workspace": ROOT,
            "total_frames": len(frames),
            "sample_unique_frames": len(sample_unique),
            "out_of_sample_human_frames": len(out_human),
            "human_gold_frames": len(canonical),
            "sample_human_frames": sum(1 for x in frames
                                       if x["in_sample"] and x["has_human"]),
            "sample_pending_human_frames": sum(1 for x in frames
                                               if x["in_sample"] and not x["has_human"]),
            "human_by_seg_category": dict(sorted(human_by_cat.items())),
            "sample_by_seg_category": dict(sorted(sample_by_cat.items())),
            "sample_human_by_seg_category": dict(sorted(sample_human_by_cat.items())),
            "out_of_sample_by_seg_category": dict(sorted(out_by_cat.items())),
            "category_rule": "same as scripts/make_sample_list.py::category_of using b_full_C1.json",
            "labels_human_schema": {
                "seg": "A/B/C", "frame": "0-based frame_index",
                "corners": "[[x,y]*4] TL,TR,BR,BL",
                "source": "human_old", "origin": "click JSON path relative to /mnt/f/bigtask",
            },
        },
        "frames": frames,
    }
    with open(DATASET_INDEX, "w") as fp:
        json.dump(index_doc, fp, indent=2, ensure_ascii=False)

    # ---------------- report ----------------
    L = []
    L.append("# ML-2c：真人点击金标重建 + agent 标签归档")
    L.append("")
    L.append("## 1. 归档 agent 标签")
    L.append("")
    L.append("- `data/labels/` → `data/labels_agent/`（110 条 agent 目视标签，非真值）")
    L.append("- 新建空目录 `data/labels/`，留给后续人工标注")
    L.append("")
    L.append("## 2. 39 帧真人金标（`data/labels_human/`）")
    L.append("")
    L.append("8 点 click → 4 条边线（top=0-1, right=2-3, bottom=4-5, left=6-7）"
             "→ 直线交点 → TL/TR/BR/BL，公式与 `t9_tracker.human_corners` 一致。"
             "每份 label 的 `origin` 为相对 `/mnt/f/bigtask` 的 click 文件路径。")
    L.append("")
    L.append("| 段 | 类别 | 帧数 |")
    L.append("|---|---|---:|")
    for seg in ("A", "B", "C"):
        for cat, n in sorted(human_by_cat.items()):
            if cat.startswith(seg + ":"):
                L.append(f"| {seg} | {cat.split(':', 1)[1]} | {n} |")
    L.append(f"| **合计** | | **{len(canonical)}** |")
    L.append("")
    L.append("帧清单：")
    L.append("")
    for seg in ("A", "B", "C"):
        ids = [x["id"] for x in frames if x["has_human"] and x["seg"] == seg]
        L.append(f"- **{seg}（{len(ids)}）**：" + ", ".join(ids))
    L.append("")
    L.append("## 3. 抽样内/外覆盖")
    L.append("")
    L.append("100 个抽样 unique 帧中 **11 帧**已有真人金标，**89 帧**待人工标注。")
    L.append("")
    L.append("| 段:类别 | 抽样 unique | 已有金标 | 待标 |")
    L.append("|---|---:|---:|---:|")
    for k in sorted(sample_by_cat, key=lambda k: ({"A": 0, "B": 1, "C": 2}[k[0]], k)):
        tot = sample_by_cat[k]
        h = sample_human_by_cat.get(k, 0)
        L.append(f"| {k} | {tot} | {h} | {tot - h} |")
    L.append(f"| **合计** | **{len(sample_unique)}** | "
             f"**{sum(sample_human_by_cat.values())}** | "
             f"**{len(sample_unique) - sum(sample_human_by_cat.values())}** |")
    L.append("")
    L.append("抽样内 11 帧真人金标：A_f0000, A_f0096, B_f0000, B_f0079, B_f0133, "
             "B_f0150, B_f0225, B_f0228, B_f0229, C_f0000, C_f0140。")
    L.append("")
    L.append(f"抽样外并入 **{len(out_human)} 帧**（全部 B 段，均有人工点击）：")
    L.append("")
    L.append("| 段:类别 | 帧数 | 帧 |")
    L.append("|---|---:|---|")
    for k in sorted(out_by_cat, key=lambda k: ({"A": 0, "B": 1, "C": 2}[k[0]], k)):
        ids = [x["id"] for x in frames if not x["in_sample"] and
               f"{x['seg']}:{x['category']}" == k]
        L.append(f"| {k} | {len(ids)} | " + ", ".join(ids) + " |")
    L.append("")
    L.append("`data/dataset_index.json` 共 128 帧：100 抽样 unique + 28 抽样外旧真人帧；"
             "字段 `id, seg, frame_index, category, has_human, human_src, in_sample`。")
    L.append("")
    L.append("## 4. 重复性（同一帧 ≥2 份独立点击）")
    L.append("")
    L.append("共 5 帧有多份点击，合计 14 份 click 文件 / 13 个两两配对。"
             "金标主文件取原始 click；其余作为重复性变体保留在本表。")
    L.append("")
    for rec in repeatability:
        L.append(f"### {rec['id']}（{len(rec['variants'])} 份点击）")
        L.append("")
        L.append("| click 文件 | 状态 | TL | TR | BR | BL |")
        L.append("|---|---|---|---|---|---|")
        for v in rec["variants"]:
            c = r2(v["corners"])
            cs = " | ".join(f"({x:.2f}, {y:.2f})" for x, y in c)
            st = v["status"] if v["status"] is not None else "-"
            L.append(f"| `{v['origin']}` | {st} | {cs} |")
        L.append("")
        L.append("| 两两对比 | mean px | max px | 四角距离 (TL/TR/BR/BL) |")
        L.append("|---|---:|---:|---|")
        for pr in rec["pairs"]:
            per = "/".join(f"{d:.2f}" for d in pr["per_corner"])
            L.append(f"| `{os.path.basename(pr['a'])}` vs "
                     f"`{os.path.basename(pr['b'])}` | {pr['mean']:.2f} | "
                     f"{pr['max']:.2f} | {per} |")
        L.append("")
    all_mean = [p["mean"] for r in repeatability for p in r["pairs"]]
    all_max = [p["max"] for r in repeatability for p in r["pairs"]]
    L.append("汇总：13 对点击的平均 mean = "
             f"{np.mean(all_mean):.2f} px（最大 mean {max(all_mean):.2f} px），"
             f"平均 max = {np.mean(all_max):.2f} px（最大 max {max(all_max):.2f} px）。")
    L.append("")
    L.append("主文件选择规则：单份点击直接使用；多份点击时选原始点击 —— "
             "A_f0096→`clicks_A.json`，B_f0000→`clicks_E.json`，"
             "B_f0079→`clicks_f79.json`，B_f0228→`clicks_f228.json`，"
             "B_f0229→`clicks_f229.json`；blind 重复点击仅用于本重复性表。")
    L.append("")
    L.append("## 5. 新抽帧")
    L.append("")
    extract_log = json.load(open(EXTRACT_LOG)) if os.path.isfile(EXTRACT_LOG) else None
    if extract_log:
        new_ids = [f"B_f{x['frame_index']:04d}" for x in extract_log["newly_extracted"]]
        L.append(f"从 B MCAP 新抽 **{len(new_ids)} 帧**到 `data/frames/`："
                 + ", ".join(new_ids) + "。")
        L.append("")
        L.append(f"- B MCAP 图像消息总数：{extract_log['total_image_messages']}；"
                 f"抽帧 header stamp 与 `b_full_C1.json` 全部一致："
                 f"{extract_log['all_stamps_match']}")
        L.append("- 说明：任务说明中列为“已有 png”的 11 帧（f0108 f0109 f0118 f0119 "
                 "f0151 f0152 f0154 f0155 f0195 f0196 f0294）在开始时实际不在 "
                 "`data/frames/`；已与另外 17 帧一并从 MCAP 抽出，共 28 帧。")
        L.append("- B_f0133 已有 PNG 且属于 100 抽样（也是 39 帧真人金标之一），"
                 "不在本次 28 帧抽样外清单内、未重抽。")
    else:
        L.append("未找到抽帧日志。")
    L.append("")
    L.append("## 6. 校验")
    L.append("")
    L.append(f"- `data/labels_human/`：{len(canonical)} 个 JSON，字段 "
             "`seg, frame, corners, source, origin`，`source=human_old`")
    L.append(f"- `data/dataset_index.json`：{len(frames)} 帧，PNG 全部存在")
    L.append("- 未修改 `/mnt/f/bigtask`、`sample_list.json`、已有 100 张抽样 PNG")
    L.append("")
    with open(REPORT, "w") as fp:
        fp.write("\n".join(L) + "\n")

    print(f"labels_human={len(canonical)} dataset_frames={len(frames)} "
          f"repeatability_frames={len(repeatability)}")
    print("sample human=", sum(1 for x in frames if x["in_sample"] and x["has_human"]),
          "pending=", sum(1 for x in frames if x["in_sample"] and not x["has_human"]))
    print("out-of-sample human=", len(out_human))
    print("human cats:", dict(sorted(human_by_cat.items())))
    print("out cats:", dict(sorted(out_by_cat.items())))


if __name__ == "__main__":
    main()
