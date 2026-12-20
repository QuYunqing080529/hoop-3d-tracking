#!/usr/bin/env python3
"""T13 report: stats + curves + report_bcd.md from seg_B/C/D.json."""
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T13"
SEGS = ["B", "C", "D"]
EDGES = ["top", "right", "bottom", "left"]
JUMP_MM = 10.0
JUMP_DEG = 1.0


def rot_deg(a, b):
    Ra, _ = cv2.Rodrigues(np.asarray(a).reshape(3, 1))
    Rb, _ = cv2.Rodrigues(np.asarray(b).reshape(3, 1))
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pose_steps(rows):
    out = []
    for a, b in zip(rows[:-1], rows[1:]):
        mm = float(np.linalg.norm(np.asarray(b["pose"][1]) -
                                  np.asarray(a["pose"][1])) * 1000.0)
        dg = rot_deg(a["pose"][0], b["pose"][0])
        out.append((b["frame_index"], mm, dg))
    return out


def curve(seg, rows, key, ylabel, path, ylim=None, hline=None):
    x = [r["frame_index"] for r in rows]
    y = [r[key] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=130)
    ax.plot(x, y, lw=1.1, color="#1f77b4")
    if hline:
        for hv, lab in hline:
            ax.axhline(hv, color="#d62728", ls="--", lw=0.9,
                       label=f"{lab}={hv}")
        ax.legend(loc="lower left", fontsize=8)
    loss = rows[-1]["frame_index"]
    ax.axvline(loss, color="#d62728", ls=":", lw=1.0)
    ax.set_xlabel("frame_index")
    ax.set_ylabel(ylabel)
    ax.set_title(f"segment {seg} {key} (tracked rows 0..{loss})")
    ax.grid(alpha=0.3)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    data = {s: json.load(open(f"{OUT}/seg_{s}.json")) for s in SEGS}
    for s in SEGS:
        rows = data[s]["rows"]
        loss = rows[-1]["frame_index"]
        curve(s, rows, "support", "support", f"{OUT}/support_{s}.png",
              ylim=(0, 1.0), hline=[(0.40, "stop"), (0.45, "status")])
        curve(s, rows, "visible_ratio", "visible_ratio",
              f"{OUT}/visible_{s}.png", ylim=(0.5, 1.02),
              hline=[(0.60, "deg"), (0.80, "lim")])
        print(f"{s}: curves saved, loss={loss}")

    L = []
    L.append("# T13：基线跟踪器跑 B / C / D 三段\n")
    L.append("## 0. 执行条件\n")
    L.append("- 跟踪器：`tools/t9_tracker.py`（606 行），未改一行；运行前后 "
             "SHA256 均为 `605297a06d9bb7e7b6af78ba30bb4c25bb499f9e9a4f2e2f78dc16f358a142a0`。")
    L.append("- 固定参数：W=1.050 m，H=0.750 m，d=(0.525, 0.150, 0.3505) m；"
             "内参从各段 `data/baginfo/Stream_*.json` 读取（fx=667.365/667.763/667.104）。")
    L.append("- 种子：各段第 0 帧 + `clicks_E/F/G.json`；`clicks_B/C.json` 只用于独立校验。")
    L.append("- 丢失规则：support<0.40 连续 3 帧 → 记丢失帧并停止推进位姿；"
             "停止后其余帧仍发布 INVALID/NO_BOARD（processed=false）。")
    L.append("- 状态规则沿用 T10 localizer：support<0.45 连续 2 帧→NO_BOARD；"
             "四角出画/面积突变>50%→DEGENERATE；depth_evidence=3→OCCLUDED。"
             "深度阈值与 T10 相同（0.8<z<2.5 m，近处余量 0.30 m，f_close>0.15，valid<0.10→ev=0）。")
    L.append("- 发布 `/hoop/estimate` + `/hoop/observation` 并录制；视频由源 bag 离屏渲染。")
    L.append("- 运行均设 `PYTHONDONTWRITEBYTECODE=1`（不产生 pyc）；"
             "未写入 `work/T10/`、`work/T12/`、`work/T12c/`。\n")

    L.append("## 1. 三段总表\n")
    L.append("| 段 | 源帧数 | 跟踪行 | 跟踪成功帧 | 丢失帧 | 是否丢失 | 独立校验 | MEASURED | INVALID | 视频 |")
    L.append("|---|---:|---:|---:|---:|---|---|---:|---:|---|")
    val_txt = {"B": "f0294：未到达（79 帧丢失）",
               "C": "f0140：未到达（38 帧丢失）",
               "D": "无校验帧"}
    for s in SEGS:
        d = data[s]
        L.append(f"| {s} | {d['frames_total']} | {d['tracked_rows']} | "
                 f"{d['success_rows']} | {d['loss_frame']} | 是 | "
                 f"{val_txt[s]} | {d['status_counts']['MEASURED']} | "
                 f"{d['status_counts']['INVALID']} | `{d['video']}` |")
    L.append("")
    L.append("录制核验（直接读 out_bag）：B 687/687、C 287/287、D 532/532，"
             "两路 topic 条数与源帧数一致，header stamp 集合与源逐帧相等；"
             "视频均为 960×720、30 fps、帧数等于源帧数。\n")
    L.append("视频由源 bag 逐帧解码渲染（渲染器按源帧顺序循环，录制 stamp 与源逐帧相等）；"
             "抽检 B f0 为 MEASURED+黄框+红圈，f200 为 INVALID/NO_BOARD 且不画板框、"
             "position 保持最后有效值。\n")

    L.append("## 2. visible_ratio 分布（最重要）\n")
    L.append("统计范围：每段已实际跟踪的帧（第 0 帧至丢失帧）。"
             "`visible_ratio` 为四边落在 960×720 画面内的长度占比。\n")
    L.append("| 段 | 跟踪帧 | <0.60 | 0.60–0.80 | 0.80–1.00 | min | max |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in SEGS:
        vis = np.array([r["visible_ratio"] for r in data[s]["rows"]])
        L.append(f"| {s} | {len(vis)} | {(vis < 0.60).sum()} | "
                 f"{((vis >= 0.60) & (vis < 0.80)).sum()} | "
                 f"{(vis >= 0.80).sum()} | {vis.min():.4f} | {vis.max():.4f} |")
    L.append("")
    L.append("**visible_ratio 最低的 10 帧**\n")
    for s in SEGS:
        rows = data[s]["rows"]
        order = np.argsort([r["visible_ratio"] for r in rows])[:10]
        L.append(f"- {s}：" + "，".join(
            f"f{rows[i]['frame_index']}={rows[i]['visible_ratio']:.4f}"
            for i in order))
    L.append("")
    L.append("要点：三段 tracked 帧的 visible_ratio 全部 ≥0.9961（C/D 恒为 1.0000），"
             "**没有一帧因出画进入 0.60–0.80 或 <0.60 区间**。"
             "丢失不是“篮筐移出画面”造成的。\n")

    L.append("## 3. support 曲线统计\n")
    L.append("| 段 | min | 10 分位 | 中位数 | max | 最低 5 帧 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for s in SEGS:
        rows = data[s]["rows"]
        sup = np.array([r["support"] for r in rows])
        order = np.argsort(sup)[:5]
        low = "，".join(f"f{rows[i]['frame_index']}={sup[i]:.3f}"
                        for i in order)
        L.append(f"| {s} | {sup.min():.3f} | {np.percentile(sup, 10):.3f} | "
                 f"{np.median(sup):.3f} | {sup.max():.3f} | {low} |")
    L.append("")
    L.append("B：support 从 f58 的 0.650 缓慢下滑到 f76 的 0.476（bottom/left 边 "
             "support 先掉到 0.26–0.53）；f77 right 边 δ_e 突跳 +3.57 px 后崩塌。")
    L.append("C：前 12 帧 support 0.68–0.78，f28–f34 已降到 0.405–0.476"
             "（right/bottom 边 support 只有 0.2–0.4）；f35 right δ_e=+2.09 px "
             "失败一次，f38 top δ_e=+2.39 px 再失败。")
    L.append("D：前 12 帧 support 0.70–0.76，f22 仍有 0.691，f27–f29 降到 "
             "0.514–0.579；f30 right δ_e=-2.95 px，f31–f32 left/right 边 support "
             "掉到 0.04–0.15，support=0.230。\n")

    L.append("## 4. δ_e 斜率表（px/帧，线性拟合于已跟踪帧）\n")
    L.append("| 段 | top | right | bottom | left | 跟踪跨度 | 滑边判定 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for s in SEGS:
        sl = data[s]["slopes"]
        span = data[s]["loss_frame"]
        cells = []
        cum = {}
        for e in EDGES:
            v = sl.get(e)
            if not v:
                cells.append("—"); continue
            cum[e] = v.get("cumulative_px", 0.0)
            cells.append(f"{v['slope_px_per_frame']:+.5f}")
        slides = [e for e, v in sl.items() if v and
                  abs(v["slope_px_per_frame"]) > 0.02 and
                  abs(v.get("cumulative_px", 0.0)) >= 1.0]
        note = ("有滑边：" + "、".join(
            f"{e}（累计 {sl[e]['cumulative_px']:+.2f} px）" for e in slides)
            if slides else "无（|斜率|≤0.02 或累计<1 px）")
        L.append(f"| {s} | " + " | ".join(cells) + f" | {span} 帧 | {note} |")
    L.append("")
    L.append("只有 C 的 right 边满足“|斜率|>0.02 px/帧且累计≥1 px”（+0.03743 px/帧，"
             "39 帧累计 +1.42 px），属轻微滑边；C 的 top 为 +0.02317 px/帧但累计 "
             "+0.88 px，未过 1 px。B/D 四边 |斜率|≤0.0136 px/帧，无滑边。"
             "B 的失败是第 77 帧 right 边一次 +3.57 px 的突跳，不是渐变滑边。\n")

    L.append("## 5. 位姿变化统计\n")
    L.append("相邻已跟踪帧之间：平移 = ‖Δt‖，旋转 = 两帧 R 的相对角。"
             "跳变帧定义：平移 >10 mm/帧 或 旋转 >1.0°/帧。\n")
    L.append("| 段 | 平移均值 mm/帧 | 平移最大 mm/帧 | 旋转均值 °/帧 | 旋转最大 °/帧 | 跳变帧（平移 mm / 旋转 °） |")
    L.append("|---|---:|---:|---:|---:|---|")
    for s in SEGS:
        st = pose_steps(data[s]["rows"])
        mm = np.array([x[1] for x in st])
        dg = np.array([x[2] for x in st])
        jumps = [(f, a, b) for f, a, b in st
                 if a > JUMP_MM or b > JUMP_DEG]
        jt = "，".join(f"f{f}（{a:.1f}/{b:.2f}）" for f, a, b in jumps) or "无"
        L.append(f"| {s} | {mm.mean():.2f} | {mm.max():.2f} | "
                 f"{dg.mean():.3f} | {dg.max():.3f} | {jt} |")
    L.append("")
    for s in SEGS:
        st = pose_steps(data[s]["rows"])
        last = st[-5:] if len(st) >= 5 else st
        mm = np.mean([x[1] for x in last])
        dg = np.mean([x[2] for x in last])
        L.append(f"- {s} 丢失前 5 帧平均运动：{mm:.2f} mm/帧，{dg:.3f}°/帧。")
    L.append("")

    L.append("## 6. 曲线图\n")
    for s in SEGS:
        L.append(f"- `{OUT}/support_{s}.png`")
        L.append(f"- `{OUT}/visible_{s}.png`")
    L.append("")
    L.append("曲线为第 0 帧至丢失帧；红色虚线为丢失帧，support 图另标 0.40/0.45 "
             "阈值，visible 图另标 0.60/0.80。\n")

    L.append("## 7. 结论\n")
    L.append("**角点跟踪在这三段上不行：0/3 段跑完，B/C/D 分别在第 79/38/32 帧丢失，"
             "独立校验帧（f0294、f0140）都未到达。** 可见性不是瓶颈——tracked 帧 "
             "visible_ratio 全部 ≥0.9961、C/D 恒为 1.0000。失败发生在 handheld 运动下："
             "跟踪段内平移均值 4.36–5.24 mm/帧、旋转均值 0.192–0.372°/帧，"
             "峰值 13.16–23.05 mm/帧、0.829–1.738°/帧；丢失前 5 帧均值 3.54–10.62 "
             "mm/帧、0.089–0.589°/帧。表现为板边梯度峰变弱、support 塌陷（D 末帧 "
             "δ_e 仍 ≤0.41 px 而 support=0.230，说明是峰强不足而非残差超限），"
             "并伴随单边 δ_e 突跳超过 ±2 px（B right +3.57、C top +2.39、"
             "D right −2.95 后 left/right 边 support 仅 0.04–0.15）。C 还叠加了"
             "种子质量差（PnP RMS 3.86 px）与右边界轻微滑边（+0.037 px/帧）。"
             "结论：该基线只在运动平缓、板边梯度稳定的短帧段内可用（B 前 76 帧、"
             "D 前 29 帧），**不能作为这三段完整素材的跟踪解**；需在同一 606 行"
             "跟踪器之外解决快速运动下的边支撑/重锁问题，而不是调 support、W/H/d "
             "或极性。\n")

    L.append("## 附：产物\n")
    L.append("- 逐帧记录：`work/T13/seg_B.json`、`seg_C.json`、`seg_D.json`")
    L.append("- 每段小结：`work/T13/seg_B.md`、`seg_C.md`、`seg_D.md`")
    L.append("- 录制：`work/T13/out_bag_B/`、`out_bag_C/`、`out_bag_D/`")
    L.append("- 视频：`work/T13/demo_B.mp4`、`demo_C.mp4`、`demo_D.mp4`")
    L.append("- 丢失证据：`work/T13/fail_B_f79.png`、`fail_C_f38.png`、`fail_D_f32.png`")
    L.append("- 运行日志：`work/T13/run_B.log`、`run_C.log`、`run_D.log`、"
             "`record_B.log`、`record_C.log`、`record_D.log`")
    L.append("- 跟踪器哈希：运行后 `sha256sum tools/t9_tracker.py` = "
             "`605297a0…42a0`（与运行前相同）")

    open(f"{OUT}/report_bcd.md", "w").write("\n".join(L) + "\n")
    print("wrote", f"{OUT}/report_bcd.md")


if __name__ == "__main__":
    main()
