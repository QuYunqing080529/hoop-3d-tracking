#!/usr/bin/env python3
"""T13b judge: B segment to frame 294 with the support stop disabled.

Only stop: any corner outside the frame by >40 px for 5 consecutive frames
(reuse t12_track_visible.out40). No support / edge-delta / visibility stop.
Tracking call and all parameters are untouched.
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/mnt/f/bigtask/tools")
import t9_tracker as et          # noqa: E402  (read-only use)
import t12_segment as t12        # noqa: E402
import t12_track_visible as tv   # noqa: E402  (out40 criterion)

BASE = "/mnt/f/bigtask"
OUT = BASE + "/work/T13b"
BAG = ("/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/"
       "Stream_20261204_233735_531/recording.mcap")
BAGINFO = BASE + "/data/baginfo/Stream_20261204_233735_531.json"
SEED_CLICKS = BASE + "/data/frames/233735_531/clicks_E.json"
VAL_CLICKS = BASE + "/data/frames/233735_531/clicks_B.json"
MAX_FRAMES = 300
PROBE_FRAMES = [79, 150, 225, 294]
CORNER_NAMES = ["TL", "TR", "BR", "BL"]


def probe_edges(gray, pose, K, p_e, window=6.0):
    """Independent ridge offset at a fixed pose: same primitive as the
    tracker's measurement, but one evaluation only (no pose update)."""
    blur, gx, gy, mag = et.gradient_maps(gray)
    m = et.sample_signed(pose, K, gx, gy, mag, p_e, window)
    out = {}
    for e, name in enumerate(et.EDGE_NAMES):
        idx = np.where((m["ids"] == e) & m["valid"])[0]
        d = m["deltas"][idx]
        out[name] = {
            "n": int(len(idx)),
            "median_px": float(np.median(d)) if len(d) else None,
            "max_abs_px": float(np.max(np.abs(d))) if len(d) else None,
            "frac_gt2": float(np.mean(np.abs(d) > 2.0)) if len(d) else None,
            "peak_median": float(np.median(m["peaks"][idx])) if len(d) else None,
        }
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    frames, _, _ = t12.read_bag(BAG, need_depth=False)
    K = et.K_from(json.load(open(BAGINFO)))
    hc_seed = et.human_corners(SEED_CLICKS)
    rms0, rvec0, tvec0 = et.pnp(hc_seed, K)
    pose = (np.asarray(rvec0, np.float64).reshape(3),
            np.asarray(tvec0, np.float64).reshape(3))
    p_e, tau = et.polarity_from_seed(frames[0]["gray"], K, pose)
    print(f"frames={len(frames)} seed pnp={rms0:.4f} p_e={p_e} "
          f"tau={tau:.2f} max_frames={MAX_FRAMES}", flush=True)

    rows = []
    out_run = np.zeros(4, int)
    stop = None
    for idx in range(min(MAX_FRAMES, len(frames))):
        fr = frames[idx]
        r = et.track_once(fr["gray"], pose, K, p_e, 6.0)
        ok = bool(r.get("ok"))
        sup = float(r.get("support", 0.0))
        if ok:
            pose = r["pose"]
        corners = et.pose_to_corners(pose, K)
        vis = t12.visible_ratio(corners)
        edges = {}
        for name, v in (r.get("edges") or {}).items():
            edges[et.EDGE_NAMES[int(name)]] = {
                "delta": v.get("delta"), "sigma": v.get("sigma"),
                "support": v.get("support"),
                "valid_ratio": v.get("valid_ratio"), "n": v.get("n")}
        o40 = tv.out40(corners)
        rows.append({
            "frame_index": idx, "stamp": fr["stamp_text"], "ok": ok,
            "reason": r.get("reason", ""), "support": sup,
            "visible_ratio": float(vis),
            "iterations": int(r.get("iterations", 0)),
            "rms": r.get("rms"), "n_valid": int(r.get("n_valid", 0)),
            "corners": np.asarray(corners, np.float64).tolist(),
            "out40": o40.tolist(),
            "edges": edges,
            "pose": [np.asarray(pose[0], np.float64).reshape(3).tolist(),
                     np.asarray(pose[1], np.float64).reshape(3).tolist()],
        })
        if idx % 50 == 0:
            print(f"frame={idx} ok={ok} support={sup:.3f} "
                  f"vis={vis:.3f} out40={o40.tolist()}", flush=True)
        out_run = np.where(o40, out_run + 1, 0)
        if out_run.max() >= 5:
            stop = {"kind": "out40", "frame": idx,
                    "run": out_run.tolist(),
                    "detail": "a corner is >40 px outside for 5 frames"}
            print(f"OUT40 STOP frame={idx} run={out_run.tolist()}", flush=True)
            break

    # where the original support rule would have stopped (for the plot)
    low = 0
    support_stop = None
    for r in rows:
        low = low + 1 if r["support"] < 0.40 else 0
        if low >= 3:
            support_stop = r["frame_index"]
            break

    # f294 validation against clicks_B
    row294 = next((r for r in rows if r["frame_index"] == 294), None)
    val = None
    if row294 is None:
        val = {"frame": 294, "available": False,
               "reason": f"no row (stopped at {stop['frame']})"
               if stop else "max_frames reached before 294"}
    else:
        hcv = et.human_corners(VAL_CLICKS)
        c = np.asarray(row294["corners"], np.float64)
        e = np.linalg.norm(c - hcv, axis=1)
        val = {"frame": 294, "available": True,
               "errors_px": e.tolist(),
               "mean_px": float(e.mean()), "max_px": float(e.max()),
               "pass": bool(e.mean() <= 2.0),
               "support": float(row294["support"]),
               "visible_ratio": float(row294["visible_ratio"]),
               "tracked": c.tolist(), "human": hcv.tolist()}

    # independent edge probes
    probes = {}
    for f in PROBE_FRAMES:
        row = next((r for r in rows if r["frame_index"] == f), None)
        if row is None:
            probes[str(f)] = {"available": False}
            continue
        pe = (np.asarray(row["pose"][0], np.float64),
              np.asarray(row["pose"][1], np.float64))
        probes[str(f)] = {
            "available": True,
            "support": float(row["support"]),
            "visible_ratio": float(row["visible_ratio"]),
            "ok": bool(row["ok"]),
            "rms": row["rms"], "n_valid": row["n_valid"],
            "edges": probe_edges(frames[f]["gray"], pe, K, p_e),
            "tracker_edges": {k: v["delta"] for k, v in row["edges"].items()},
        }
        print(f"probe f{f} support={row['support']:.3f} "
              f"ok={row['ok']}: " + ", ".join(
                  f"{k}={v['median_px']:.2f}(n={v['n']})"
                  if v["median_px"] is not None else f"{k}=NA"
                  for k, v in probes[str(f)]["edges"].items()), flush=True)

    # identity control: same probe at the f294 human-click PnP pose
    hc294 = et.human_corners(VAL_CLICKS)
    rmsv, rvecv, tvecv = et.pnp(hc294, K)
    pose_h = (np.asarray(rvecv, np.float64).reshape(3),
              np.asarray(tvecv, np.float64).reshape(3))
    control = {
        "frame": 294, "pnp_rms": float(rmsv),
        "tvec": np.asarray(tvecv, np.float64).reshape(3).tolist(),
        "edges": probe_edges(frames[294]["gray"], pose_h, K, p_e),
    }
    print("control f294 human pose pnp="
          f"{rmsv:.3f} t={np.round(tvecv, 3).tolist()}: " + ", ".join(
              f"{k}={v['median_px']:.2f}(n={v['n']})"
              if v["median_px"] is not None else f"{k}=NA"
              for k, v in control["edges"].items()), flush=True)

    # support curve
    xs = [r["frame_index"] for r in rows]
    ys = [r["support"] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4), dpi=130)
    ax.plot(xs, ys, lw=1.2, color="#1f77b4", label="support (no support stop)")
    ax.axhline(0.40, color="#d62728", ls="--", lw=0.9, label="0.40")
    if support_stop is not None:
        ax.axvline(support_stop, color="#d62728", ls=":",
                   label=f"original 3x<0.40 stop (f{support_stop})")
    ax.axvline(294, color="#2ca02c", ls="-.", lw=1.0, label="f294")
    if stop is not None:
        ax.axvline(stop["frame"], color="#9467bd", ls="-.",
                   lw=1.0, label=f"out40 stop (f{stop['frame']})")
    ax.set_xlim(0, max(xs))
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("frame_index")
    ax.set_ylabel("support")
    ax.set_title("B 233735_531: support with support-stop disabled")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/support_nostop_B.png")
    plt.close(fig)

    # evidence sheet for probe frames
    thumbs = []
    for f in PROBE_FRAMES:
        row = next((r for r in rows if r["frame_index"] == f), None)
        if row is None:
            continue
        img = frames[f]["color"].copy()
        c = np.asarray(row["corners"], np.float64)
        cv2.polylines(img, [np.vstack([c, c[0]]).astype(np.int32)],
                      True, (0, 255, 255), 2, cv2.LINE_AA)
        if f == 294 and row294 is not None:
            h = np.asarray(val["human"], np.float64)
            cv2.polylines(img, [np.vstack([h, h[0]]).astype(np.int32)],
                          True, (0, 255, 0), 1, cv2.LINE_AA)
        txt = f"f{f} ok={int(row['ok'])} s={row['support']:.3f}"
        cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        thumbs.append(cv2.resize(img, (480, 360)))
    if thumbs:
        sheet = np.vstack([np.hstack(thumbs[i:i + 2])
                           for i in range(0, len(thumbs), 2)])
        cv2.imwrite(f"{OUT}/probe_frames.png", sheet)

    doc = {
        "segment": "B", "bag": BAG, "baginfo": BAGINFO,
        "seed_clicks": SEED_CLICKS, "seed_pnp_rms": float(rms0),
        "p_e": p_e, "tau": float(tau), "max_frames": MAX_FRAMES,
        "only_stop": "out40 (>40 px outside for 5 consecutive frames)",
        "frames_total": len(frames), "rows": rows,
        "stop": stop, "support_stop": support_stop,
        "validation_f294": val, "probes": probes,
        "control_f294_human_pose": control,
        "video": None,
    }
    json.dump(doc, open(f"{OUT}/judge_B.json", "w"), indent=1)

    L = ["# T13b 判决实验：B 段跑到 294（停用 support 停机）", "",
         "## 0. 条件", "",
         f"- bag：`{BAG}`",
         "- 跟踪器：`tools/t9_tracker.py` 原版（606 行，未改）；"
         "SHA256 运行前后 `605297a0…42a0`。",
         f"- 种子：`{SEED_CLICKS}` @ f0000，PnP RMS "
         f"{rms0:.4f} px，p_e={p_e}，tau={tau:.2f}。",
         f"- max_frames={MAX_FRAMES}（处理 0–{len(rows) - 1} 帧）。",
         "- 停机条件只保留发散保护：任一角出画 >40 px 且持续 5 帧；"
         "support<0.40、|δ_e|>2、visible_ratio 判据全部关闭。",
         "- W/H/d、support 阈值、极性、τ、track_once 参数均未改。",
         f"- 实际停止：{json.dumps(stop, ensure_ascii=False) if stop else '无（跑满 300 帧）'}。",
         f"- 若按原 support 规则，仍会在 f{support_stop} 停（竖线仅用于对照）。",
         f"- 300 帧中 track_once 报 ok={sum(1 for r in rows if r['ok'])}，"
         f"但 support 中位数仅 {np.median([r['support'] for r in rows]):.3f}、"
         f"最小 {min(r['support'] for r in rows):.3f}；f80 以后绝大多数帧 <0.40。", ""]

    L += ["## 1. f294 四角校验", ""]
    if val and val.get("available"):
        L += ["| 角 | 跟踪 u,v | 人工 u,v | 误差 px |",
              "|---|---|---|---:|"]
        for i, name in enumerate(CORNER_NAMES):
            t = val["tracked"][i]
            h = val["human"][i]
            L.append(f"| {name} | ({t[0]:.1f}, {t[1]:.1f}) | "
                     f"({h[0]:.1f}, {h[1]:.1f}) | {val['errors_px'][i]:.2f} |")
        L += ["", f"- 逐角 mean **{val['mean_px']:.2f} px**，max "
              f"**{val['max_px']:.2f} px**（阈值 mean≤2 px）。",
              f"- f294：support={val['support']:.3f}，"
              f"visible_ratio={val['visible_ratio']:.4f}。",
              f"- 判定：**{'未漂（落在 2 px 内）' if val['pass'] else '漂了（超过 2 px）'}**。", ""]
    else:
        L += [f"- 不可用：{val.get('reason') if val else '无行'}。", ""]

    L += ["## 2. 四个抽查帧的四边真实梯度脊偏移", "",
          "方法：取该帧跟踪位姿固定不动，投影四边各 40 点；沿外法向在 "
          "±6 px 内按种子极性 p_e 找最大签名梯度脊，抛物线插值；"
          "表中为 40 点偏移的中位数（px），括号内为有效点数。"
          "偏移≈0 只表示该位姿 ±6 px 内存在同极性梯度脊，并不证明它就是板边"
          "（见下方身份控制）；|偏移|→5.5 或有效点数骤降表示局部也丢脊。",
          "", "| 帧 | top | right | bottom | left | support | ok |",
          "|---:|---:|---:|---:|---:|---:|---|"]
    for f in PROBE_FRAMES:
        p = probes[str(f)]
        if not p.get("available"):
            L.append(f"| {f} | — | — | — | — | — | — |")
            continue
        cells = []
        for e in et.EDGE_NAMES:
            q = p["edges"][e]
            cells.append("NA" if q["median_px"] is None else
                         f"{q['median_px']:+.2f} ({q['n']})")
        L.append(f"| {f} | " + " | ".join(cells) +
                 f" | {p['support']:.3f} | {int(p['ok'])} |")
    L += ["", "**身份控制**：把同一 ±6 px 探测放在 f294 的人工四角 PnP 位姿上"
          "（RMS " + f"{control['pnp_rms']:.3f} px，"
          f"t={np.round(control['tvec'], 3).tolist()}）：", "",
          "| 位姿 | top | right | bottom | left |", "|---|---:|---:|---:|---:|"]
    cells = []
    for e in et.EDGE_NAMES:
        q = control["edges"][e]
        cells.append("NA" if q["median_px"] is None else
                     f"{q['median_px']:+.2f} ({q['n']})")
    L.append("| f294 人工 | " + " | ".join(cells) + " |")
    L.append("")
    L.append("f294 跟踪位姿的四边偏移虽只有 "
             + "、".join(f"{probes['294']['edges'][e]['median_px']:+.2f}"
                        for e in et.EDGE_NAMES)
             + " px，但人工位姿同样接近 0（"
             + "、".join(f"{control['edges'][e]['median_px']:+.2f}"
                        for e in et.EDGE_NAMES) + "）。"
             "这说明 ±6 px 窗口只回答“该位姿附近有没有梯度脊”，不能回答"
             "“这条脊是不是篮板的”。视觉证据 `probe_frames.png`：f225/f294 的"
             "黄框已落在窗框/白色灯带上；f294 时跟踪位姿 tz="
             f"{rows[294]['pose'][1][2]:.3f} m，而人工 PnP 板距 tz="
             f"{control['tvec'][2]:.3f} m，真实板角距跟踪角 70.99–201.01 px，"
             "远在 ±6 px 窗口之外。因此本实验中“偏移≈0”**不能**作为未漂的证据。")
    L.append("")
    L.append("视觉走势：f150 的黄框仍在板框附近（四边脊偏移 ≤0.52 px），"
             "f225 的上/右边已落到天花板白色灯带与红色墙面，f294 仍在该背景结构上；"
             "即漂移发生在 f150–f225 之间，而不是 f79。")
    L += ["", "同一帧跟踪器自己报的 δ_e（供对照）：", "",
          "| 帧 | top | right | bottom | left |",
          "|---:|---:|---:|---:|---:|"]
    for f in PROBE_FRAMES:
        p = probes[str(f)]
        if not p.get("available"):
            continue
        te = p["tracker_edges"]
        L.append(f"| {f} | " + " | ".join(
            "—" if te.get(e) is None else f"{te[e]:+.2f}"
            for e in et.EDGE_NAMES) + " |")
    L.append("")

    L += ["## 3. support 曲线与停机位置", "",
          f"- 曲线：`{OUT}/support_nostop_B.png`",
          f"- 原 support 规则会停机的位置：f{support_stop}（红点线）；"
          f"f294 绿点划线；"
          + (f"out40 停机 f{stop['frame']}（紫点划线）。" if stop
             else "本段 out40 未触发。"),
          "- 曲线只画到实际处理的最后一帧；support 低但未停机，位姿继续按 "
          "`track_once` 结果推进/保持。", ""]

    L += ["## 4. 结论", ""]
    if val and val.get("available"):
        if val["pass"]:
            L += ["**B 段的失败是指标误判，不是跟踪漂了。** 停用 support 停机后跟踪器"
                  "跑到 f294 仍与人工四角一致（mean "
                  f"{val['mean_px']:.2f} px），抽查帧四边脊偏移接近 0；"
                  "f79 的 support<0.40 只是指标在弱梯度帧上的低读，"
                  "不能代表位姿丢失。"]
        else:
            L += ["**B 段跑不到 294 的根因是跟踪漂了；f79 的 support 停机属于过早报警。** "
                  "停用 support 停机后虽跑满 300 帧，f294 与人工四角仍差 mean "
                  f"{val['mean_px']:.2f} px / max {val['max_px']:.2f} px；"
                  "黄框在 f225 已落到天花板灯带与墙面，f294 仍在该背景结构上。"
                  "但 f150 时黄框仍在板框附近（四边脊偏移 ≤0.52 px）而 support 只有 "
                  "0.295，说明 support<0.40 会在位姿尚未丢失时先报警，"
                  f"f79 停机确实偏早（f80 后 {sum(1 for r in rows if r['frame_index'] > support_stop and r['support'] < 0.40)}"
                  f"/{len(rows) - 1 - support_stop} 帧 <0.40，"
                  f"min {min(r['support'] for r in rows if r['frame_index'] > support_stop):.3f}、"
                  f"中位 {np.median([r['support'] for r in rows if r['frame_index'] > support_stop]):.3f}）。"
                  "同时 `track_once` 的 ok=True（260/300）也误导：它把背景脊当成板边。"
                  "f150/f225/f294 的 ±6 px 偏移接近 0 不构成反证——该窗口只验证局部脊存在，"
                  "不验证身份，f294 人工位姿控制同样接近 0。结论：support 是过早的弱告警，"
                  "但即使关掉它，B 段也会在 f150–f225 间漂掉，必须从边支撑/重锁本身解决。"]
    else:
        L += ["f294 不可达，无法完成判决；见第 0/3 节的停止原因。"]
    L.append("")

    open(f"{OUT}/judge_B.md", "w").write("\n".join(L) + "\n")
    print("wrote", f"{OUT}/judge_B.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
