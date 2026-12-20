# 数据获取、人工参考标注与一键评估

本页说明如何拿到全部原始数据，并用一条命令复现 README / 作业说明文档中的精度结论。

## 1. 原始 MCAP（GitHub Release `v1.0.0` 附件）

原始数据已公开在 GitHub Release 的 Assets 里（同一 Release 还带演示录屏 `demo_deliverable.mp4`）：

**Release 页**：https://github.com/QuYunqing080529/hoop-3d-tracking/releases/tag/v1.0.0

| 段 | 工况 | 帧数 | Release 附件 | 大小 (bytes) | SHA256 |
|---|---|---:|---|---:|---|
| A `234019_315` | 遮挡 | 194 | `A_234019_315_recording.mcap` | 129211599 | `742d4d9f5bf36d0b5d5a1e03201d244bf8c95d7a5796c8b73f14d2a39f0ef488` |
| B `233735_531` | 强反光 | 687 | `B_233735_531_recording.mcap` | 425275019 | `60c078d04556364adf7ee547f88e6301b4b154234d79adbe2378f83d373f88a4` |
| C `233804_453` | 强反光 + 轻微抖动 | 287 | `C_233804_453_recording.mcap` | 171446283 | `bc5c4cfaa5564126462f3f64a188aad6a3102b1e69a12a3598edcb66e047ed4b` |
| S `20261213_134311` | 无困难工况 | 312 | `S_20261213_134311_recording.mcap` | 191347751 | `869b7e0bf070cccf35e9518e604100d91b2e07926c9ececb934527c485a4e09a` |

直链（把文件名换成上表任意一个即可）：

- https://github.com/QuYunqing080529/hoop-3d-tracking/releases/download/v1.0.0/A_234019_315_recording.mcap
- https://github.com/QuYunqing080529/hoop-3d-tracking/releases/download/v1.0.0/C_233804_453_recording.mcap
- https://github.com/QuYunqing080529/hoop-3d-tracking/releases/download/v1.0.0/B_233735_531_recording.mcap
- https://github.com/QuYunqing080529/hoop-3d-tracking/releases/download/v1.0.0/S_20261213_134311_recording.mcap

校验 (下载后)：把 4 个 MCAP 放到仓库根目录，再执行（同一条命令也校验 labels 的哈希）：

```bash
sha256sum -c docs/DATA_SHA256SUMS.txt
# 或单独校验： sha256sum A_234019_315_recording.mcap  （与上表 SHA256 比对）
```

MCAP 是 ROS 2 bag（mcap、cdr），话题：`/camera/color/image/compressed`、`/camera/depth/image_rect`
（及相机内参 `/camera/color/camera_info`）。分段帧数 / 首帧种子（`clicks.json`，在
`ros2_ws/src/hoop_localizer/datasets/<seg>/clicks.json`，已随仓库）见 README §3。

## 2. 人工逐帧参考标注（122 帧）

- 位置：`ros2_ws/src/hoop_localizer/datasets/labels_human/<seg>_f<frame>.json`
- 数量：A 6 帧、B 72 帧、C 44 帧，共 **122** 帧（文件名如 `A_f0096.json`、`B_f0100.json`）。
- 字段：`seg`、`frame`、`corners`（4×2 像素，顺序 TL、TR、BR、BL）、`source`、`origin`（部分含 `visibility`）。
- 用途：**只用于事后精度评估**；不进入运行时参考库 / global 候选池（见 `docs/SYSTEM_BOUNDARY.md`）。
- 每个文件的 SHA256 在 `docs/DATA_SHA256SUMS.txt`。

## 3. 一键评估

在仓库根目录：

```bash
python3 tools/eval_deliverable.py
# 或： python3 tools/eval_deliverable.py --json /tmp/eval_deliverable.json
```

依赖：Python 3 + `numpy` + `opencv-python` (cv2)。脚本读取 `datasets/<seg>/results.json`（冻结的 E1G 结果）、
`datasets/<seg>/baginfo.json`（彩色内参 color.K）和 `datasets/labels_human/`，不需要原始 MCAP。

定义：

- `corner_mean_px` = 4 个角点 L2 误差的平均（预测 corners vs 参考标注 corners）；
- `hoop_mm` = 预测篮筐中心 与 参考篮筐中心 的 3D 距离 (mm)。参考中心 = 参考标注 corners 做 PnP
  （`cv2.SOLVEPNP_IPPE`）→ pose → `R(rvec)·D_RIM + tvec`，与预测同法；`D_RIM=(0.525,0.150,0.3505)`；
- `pass5` / `pass50` = 参考帧中 `corner_mean_px ≤ 5` / `hoop_mm ≤ 50` 的帧数；
- `wrong_publish5` = `publish_decision == MEASURED` 且 `corner_mean_px > 5` 的帧数；
  `correct_publish5` = MEASURED 且 ≤5；`false_reject5` = INVALID 且 ≤5；
- `coverage` = MEASURED / 总帧数（**覆盖率，不是准确率**）。

期望输出（即 E1G 冻结基线的数字）：

```
段  帧数  MEASURED/INVALID 覆盖    参考帧  ≤5px      ≤50mm     错发     误拒
A   194      193/1      99.5%     6   6/6     6/6     0/6     1/6
B   687      685/2      99.7%    72  55/72   64/72   17/72    1/72
C   287      268/19     93.4%    44  41/44   44/44    3/44     2/44

A: median/P90 corner = 1.49/1.85 px ; hoop median/P90 = 4.4/9.7 mm ; jump median/P90/max = 0.83/1.64/3.93 px
B: median/P90 corner = 2.75/8.46 px ; hoop median/P90 = 15.9/50.2 mm ; jump median/P90/max = 2.25/4.80/22.33 px
C: median/P90 corner = 2.20/4.23 px ; hoop median/P90 = 9.9/25.3 mm ; jump median/P90/max = 4.10/9.03/22.42 px

BASELINE CHECK: PASS (A 6/6, 6/6, 0 | B 55/72, 64/72, 17 | C 41/44, 44/44, 3)
```

（`RESULTS` 的 `publish_decision` 是冻结 E1G 的发布判定；S 段没有人工参考标注，故不在评估表中。）

## 4. 回放与在线运行

见 README §1 / §2：`ros2 launch hoop_localizer online.launch.py segment:=A bag:=<下载的 MCAP>`（从图像逐帧运行
E1G+OPT3），或 `replay.launch.py segment:=A`（读取 datasets 的冻结结果，快速回放）。
