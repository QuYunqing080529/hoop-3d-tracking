# 运动视角下的篮筐三维追踪 — ROS 2 交付说明

本仓库实现：从单目/彩色 + 深度序列中跟踪篮板外框、解算篮筐中心在 **base_link**
下的三维位置，并以带时间戳和状态的消息输出；本交付基于冻结的 **E1G + OPT3**
结果回放，提供可复现的 ROS 2 节点、launch、数据/结果与实验报告。

> 交付视频：`work/G1_deliver/demo_deliverable.mp4`（最终 rt4 版，无片头/字卡，
> A/B/C/封存 20261213 四段，1824 帧 / 60.8 s @30fps 960×720）。
> 仓库根目录：`/mnt/f/bigtask`；打包交付副本：`work/G1_deliver/`。
> 本工作区当前未配置远端 git URL；将本目录推送到远程即可得到代码仓库链接。

## 1. 一键启动：online 与 frozen-replay

```bash
source /opt/ros/jazzy/setup.bash
cd /mnt/f/bigtask/ros2_ws
colcon build --packages-select hoop_interfaces hoop_localizer
source install/setup.bash

# 模式 A（推荐）：online —— 订阅 bag 的 /camera/color/image/compressed 与
# /camera/depth/image_rect，逐帧真正运行 E1G+OPT3 pipeline
ros2 launch hoop_localizer online.launch.py \
  segment:=A \
  bag:=/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/Stream_20261204_234019_315/recording.mcap
# segment 可选 A/B/C/S；A/B/C/S 的 MCAP 路径见第 3 节
# 默认 rate:=0.12（rosbag2 播放倍率，保证低于在线处理速度）；start_delay:=6.0

# 模式 B：frozen-replay —— 读取 datasets/<seg>/results.json 与 confidence.json 快速回放
ros2 launch hoop_localizer replay.launch.py segment:=A
ros2 launch hoop_localizer replay.launch.py segment:=B
ros2 launch hoop_localizer replay.launch.py segment:=C
ros2 launch hoop_localizer replay.launch.py segment:=S

# 查看输出 / 录制
ros2 topic echo /hoop/estimate --once
ros2 bag record -s mcap -o /tmp/hoop_out_bag /hoop/estimate /hoop/observation
```

- `online.launch.py` 参数：`segment`（A/B/C/S，默认 A）、`bag`（MCAP 路径）、
  `rate`（bag 播放倍率，默认 0.12）、`start_delay`（等待节点加载参考数据，默认 6 s）、
  `color_topic`（默认 `/camera/color/image/compressed`）、
  `depth_topic`（默认 `/camera/depth/image_rect`）、`frame_id`（默认 `base_link`）、
  `output_json`（可选，记录发布结果用于核验）。
- online 节点不读取 `results.json`；它只使用 `clicks.json`（f0 seed）、
  `baginfo.json`（K）、`datasets/reference/`（manual_verified 关键帧特征 + B/C
  global 候选池）和 confidence 模型参数（`datasets/reference/confidence_model.json`）。
  E1G 使用 N=30 确认窗，因此 online 节点保存最近帧并延迟 30 帧输出**最终**轨迹
  （回滚重放后的结果）以保证与冻结 E1G 逐帧一致；这是 N30 语义的延迟，不是预生成结果。
- `replay.launch.py` 参数：`segment`、`publish_hz`（默认 30.0）、`auto_exit`（默认 true）、
  `frame_id`、`topic_state`、`topic_obs`。它只读随包冻结结果，不读取图像/运行 tracker。
- 节点默认把观测发布到 `/hoop/estimate`、`/hoop/observation`、`/hoop/debug_point`，
  并广播 `/tf_static`；online 与 replay 话题/字段完全一致。

### 话题与字段

| 话题 | 类型 | 内容 |
|---|---|---|
| `/hoop/estimate` | `hoop_interfaces/HoopState` | `header.stamp`(源图像时间戳)、`header.frame_id=base_link`、`frame_index`、`position`(m)、`status`(1=MEASURED/3=INVALID)、`status_label`("MEASURED"/"INVALID")、`publish_label`、`publish_confidence`、`board_conf`、`rim_conf`、`algorithm`、`reason_detail`、`visual_status`、`depth_status`、`depth_position`、`center_diff_mm`、`consistency` |
| `/hoop/observation` | `hoop_interfaces/HoopObservation` | `header.frame_id=camera_color_optical_frame`、`frame_index`、4 角像素 `board_corners`、`support`、`rms`、深度字段、`board_conf`、`rim_conf`、`publish_label` |
| `/hoop/debug_point` | `geometry_msgs/PointStamped` | base_link 下篮筐中心（与 HoopState 相同） |
| `/tf_static` | TF | 静态 `base_link -> camera_color_optical_frame`（默认外参见下节） |

**状态语义**：`MEASURED` 表示该帧通过冻结发布判定；`INVALID` 表示视觉/深度/几何
判定失效（如 `INVALID:OCCLUDED_GLOBAL`、`INVALID:VISUAL_SOLVE_FAIL`）。
`position` 对 INVALID 帧仍由该帧 pose 计算以便查看/记录，消费者**必须**按
`status`/`status_label` 丢弃或降级 INVALID 位置。
**深度雷达双状态（G1-depthcheck 影子字段）**：`visual_status` 同 `status_label`；
`depth_status` 为深度 rim 圆拟合/深度质量控制得到的 `MEASURED`/`INVALID`/`UNKNOWN`；
`depth_position` 为深度中心（base_link，仅 depth_status=MEASURED 有意义）；
`center_diff_mm` 为深度中心与视觉中心差异；`consistency` 为 `OK`/`FAIL`/`UNKNOWN`
（仅两者均 MEASURED 时比较阈值，影子规则；当前 150mm 阈值无跨工况可用性，不参与
E1G 或发布门控，只记录/显示）。

## 2. frame_id 与相机系关系

- 行结果中的 `pose` 为板系到相机系的 PnP 位姿 `(rvec,tvec)`；相机系为
  **camera optical frame**（x 右、y 下、z 前，单位 m）。
- 篮筐中心相机坐标：`p_cam = R(rvec) @ D_RIM + tvec`，
  `D_RIM = (0.525, 0.150, 0.3505) m`（板系：BL 为原点、X 右、Y 上、Z 从板面向外）。
- **默认输出 `base_link` 外参（唯一默认，identity）**：
  - `base_from_camera_quat_xyzw = [0, 0, 0, 1]`
  - `base_from_camera_xyz = [0, 0, 0]`
  - 对应 `R_base_cam = I`，即 **`base_link` 与 `camera_color_optical_frame` 重合**
    （手持/相机即机器人中心的交付假设）；`/tf_static` 同样广播 identity。
  - `p_base = R_base_cam @ p_cam + t_base_cam = p_cam`；
    `HoopState.position` 与 `debug_point` 直接使用相机光学系下的篮筐中心坐标
    `p_cam = R(rvec) @ D_RIM + tvec`；`HoopObservation` 的像素/相机字段使用
    `camera_color_optical_frame`。
  - 仍保留参数入口 `base_from_camera_quat_xyzw`、`base_from_camera_xyz`；
    若部署到实车，请通过这两个参数或外部 TF 提供车辆 `base_link` 的真实标定外参。
- 节点同时在 `/tf_static` 广播 `base_link -> camera_color_optical_frame` 的同一外参
  （默认 identity）。

## 3. 数据获取与缓存

原始 MCAP 位于 Windows 下载目录（只读）：

| 段 | 工况（用户给定） | 帧数 | MCAP | 种子 |
|---|---|---:|---|---|
| A `234019_315` | 遮挡 | 194 | `/mnt/c/Users/admin/Downloads/Stream_20261204_234019_315/Stream_20261204_234019_315/recording.mcap` | `data/frames/234019_315/clicks_D.json` |
| B `233735_531` | 强反光 | 687 | `/mnt/c/Users/admin/Downloads/Stream_20261204_233735_531/Stream_20261204_233735_531/recording.mcap` | `data/frames/233735_531/clicks_E.json` |
| C `233804_453` | 强反光 + 轻微抖动 | 287 | `/mnt/c/Users/admin/Downloads/Stream_20261204_233804_453/Stream_20261204_233804_453/recording.mcap` | `data/frames/233804_453/clicks_F.json` |
| S `20261213_134311` | 无困难工况（封存已由用户打开，仅作演示） | 312 | `/mnt/c/Users/admin/Downloads/Stream_20261213_134311_073/Stream_20261213_134311_073/recording.mcap` | `data/frames/20261213_134311/clicks_e1.json` |
| D `233830_707` | 强抖动（鲁棒性观察，无人工参考标注） | 532 | `/mnt/c/Users/admin/Downloads/Stream_20261204_233830_707/Stream_20261204_233830_707/recording.mcap` | `data/frames/233830_707/clicks_G.json` |

- `data/baginfo/*.json`：相机彩色内参 `K/D` 与图像尺寸；深度为 320×240、
  与彩色严格 3:1 网格，读数为光轴 Z（验证见 `docs/MEASUREMENTS.md`）。
- A/B/C 的 gray/depth 缓存：`work/G1_wb/cache/{A,B,C}_{gray,depth}.npy` +
  `*_meta.json`（由 `work/G1_wb/build_cache.py` 从 MCAP 建立）。
- S/D 的 gray/depth 缓存：`work/G1_seal_D/cache/{S,D}_{gray,depth}.npy` +
  `*_meta.json`（由 `work/G1_seal_D/build_cache_seal.py` 从 MCAP 建立）。
  实建结果：A 194/194、B 687/687、C 287/287、S 312/312、D 532/532 深度匹配。
- 交付包 `ros2_ws/src/hoop_localizer/datasets/{A,B,C,S}/` 含冻结的
  `results.json`、`confidence.json`、`meta.json`（源时间戳）、`baginfo.json`、
  `clicks.json`、`dataset.json`；frozen-replay 无需重新读取 MCAP。
- **online 参考数据**：`datasets/reference/` 打包了 online E1G 所需引用资料：
  `keyframes/index.json` + `features/{A,B,C}_f*.npz`（manual_verified 关键帧特征）、
  `global/b_global_pool_merged.json`、`global/c287_raw_candidates.json`（B/C global
  候选池）以及 `confidence_model.json`（rt4 confidence 模型参数）。S 无 manual_verified
  库/global 池（仅 f0 initial_seed），与冻结 E1G_S 的自主等价设定一致。
- `clicks_e2`（S 的 f0311 末帧人工点击）只作为**事后终点参考**，不能作为在线
  第二 seed（未来信息泄漏且末帧后无未来帧）；演示视频不把它当在线输入。

## 4. 实物尺寸与测量依据

完整记录见 `docs/MEASUREMENTS.md`，摘要：

| 量 | 值 | 测量方式 / 实测依据 |
|---|---|---|
| 篮板宽 W | **1.050 m** | 现场卷尺测量外轮廓/保护套基准矩形 1050 mm；三视角图像 aspect 0.7130 vs 卷尺 0.7143（相对差 0.18%） |
| 篮板高 H | **0.750 m** | 同上，卷尺 750 mm；人工 8 点四角 PnP 重投影 RMS 0.42 px |
| 圈心偏移 `D_RIM` | **(0.525, 0.150, 0.3505) m** | x=W/2=0.525 为标准几何推定；y=0.150 m 配合圈高实测 1500 mm（卷尺）与板底基准；**z=0.3505 m 实测**（板面法向偏移）；板系 BL 原点、X 右、Y 上、Z 外 |
| 篮圈等效半径 r | **0.225 m** | 实测篮筐内径为椭圆 **421×470 mm**（卷尺），取等效圆半径 0.225 m 用于投影/评估；圆是近似表示，不声称篮圈为正圆 |
| 板平面距离交叉检查 | PnP 1.62 m vs LiDAR 1.58–1.59 m（差约 2%） | handoff2 实测；深度语义光轴 Z 拟合残差 1.69 cm vs 斜距 3.10 cm |
| 相机内参/深度 | `data/baginfo/*.json` | 彩色 960×720；深度 320×240（3:1 网格，米，光轴 Z） |

数值定义在 `tools/t9_tracker.py`（W/H）、`work/G1_c44/c44_common.py` /
`hoop_localizer/localizer.py`（D_RIM 默认 [0.525, 0.150, 0.3505]）。

## 5. 方案取舍

演进链（同一套开发**人工逐帧参考标注** A/B/C 共 122 帧上评估；`≤5px`=四角平均角点误差，`≤50mm`=篮筐中心误差，
`错误发布`=MEASURED 且角点误差>5px）：

| 版本 | 定位 | B ≤5/72 | B ≤50/72 | B 错发 | C ≤5/44 | C ≤50/44 | C 错发 |
|---|---|---:|---:|---:|---:|---:|---:|
| R0 上一版主线 | motion 无门控+状态解耦+重定位 | 34 | 41 | 26 | 20 | 34 | 22 |
| R3 实验 | anomaly + 周期检查 | 44 | 53 | 23 | 29 | 43 | 12 |
| active_replay | 立即采用 + N30 复核 + 全状态回滚重放 | 51 | 60 | 17 | 37 | **40** | 6 |
| edge4 | active_replay + edge3 边门 | 42 | 50 | 30 | 41 | 44 | 3 |
| **E1G (交付精度基线)** | **E1 + R_geom_peak 通用边门，组合 active_replay** | **55** | **64** | **17** | **41** | **44** | **3** |
| OPT3（实时性影子） | E1G 规则不变 + 向量化 track_once/梯度/SIFT 缓存 | 55 | 64 | 17 | 41 | 44 | 3 |

- 选择 E1G 作为精度基线的原因：B 在保持 active_replay 全部达标帧（0 损失）的同时，
  f229/f294/f300/f315/f447–520 等关键帧显著改善；C 达到 41/44、44/44、错发 3；
  A 与 R3 逐帧零回归。曾用 D0–D6 因果消融定位早期 f178 误接受与后段 f413/f418/f500
  链式影响，随后用 E1（dual-only 需额外留出证据）+ R_geom_peak（`dActP3≥12px` 或
  候选线 `mean_score≥2.0`）形成通用规则；不按段/帧号调参。
- 验证门/阈值冻结在 `work/G1_E1G_deliverable/rules/`；所有改进均为影子回放，
  未修改原 `tools/t9_tracker.py`/发布流程。

### 已知限制（必须阅读）
1. **依赖 `manual_verified` 关键帧库 + global 候选池**：这是允许的交付设定，
   **不是纯自主**。移除二者后（rt1 AUTO_B）B 退化到 34/72、≤50mm 41/72、错发 25、
   P90 196.99px；A/C 逐帧不变。完整系统边界、自主性消融与新视频适用边界见 **§13**。
2. **N=30 确认期 provisional 未撤回**：N30 回滚只修正最终轨迹，确认窗口内已按
   MEASURED 发布的 provisional 错误帧无法撤回（例如 B f188→218 窗口）。发布
   策略本轮未改；N 缩到 10/5/3 会重新接纳错误轨迹，N=30 保留。
3. **实时性未达 30fps**：OPT3 normal core mean：A **102.35ms**、B **204.35ms**、
   C **123.21ms**（E1G 原版 321.8/406.2/430.4ms）；距 30fps 分别约 3.1×/6.1×/3.7×。
   当前提供两种模式：`replay` 是冻结结果快速回放；`online` 真正从 bag 图像逐帧运行
   E1G+OPT3（不是预生成结果），但受 N=30 确认窗影响存在 30 帧确认延迟，且单帧耗时
   仍大于 33.3 ms，尚未达到 30fps 实时。
4. **封存 20261213**：已按用户要求在演示中打开，属于开箱后的开发/演示数据，
   不再算独立验证；`clicks_e2` 仅事后终点参考。
5. **D 233830_707** 强抖动无人工参考标注，且无 manual_verified/global，等同自主模式；
   只可报无参考标注状态（visual_valid 121/532、MEASURED 121/INVALID 411、
   TRUSTED 67/TENTATIVE 465、跳变 median/P90/max 4.94/18.13/63.39px），
   不代表精度结论。
6. **连续置信度** `board_conf` / `rim_conf` 是开发人工逐帧参考标注校准的在线 proxy，只
   记录/显示，不参与触发/发布；S 无人工参考标注不能验证校准；S 深度不可用采用
   neutral-impute+状态 guard（A/B/C 逐帧不变；S f146 INVALID 强制0）。

## 6. 实验结论

### A/B/C 人工逐帧参考标注（122 帧；E1G 冻结基线）
> **口径**：人工逐帧参考标注 = 122 帧人工四角/中心参考（A 6 + B 72 + C 44）。
> **有效输出率（覆盖）≠ 准确率**：B 685/687 (99.7%) 是 MEASURED 覆盖率，但在 72 帧人工参考标注里
> 仍有 17 帧错误发布 (23.6%)；下表把覆盖率与准确率分两栏报告。
| 段 | 工况 | 帧数 | 有效输出率 MEASURED/帧数 (覆盖) | 人工逐帧参考标注帧数 | ≤5px/参考帧 (准确率) | ≤50mm/参考帧 (准确率) | 错误发布/参考帧 | 其他 |
|---|---|---:|---|---:|---:|---:|---:|---|
| A `234019_315` | 遮挡 | 194 | 193/194 (99.5%) | 6 | **6/6** (100%) | 6/6 (100%) | 0/6 (0%) | f96 1.4856px；逐帧回归0 |
| B `233735_531` | 强反光 | 687 | 685/687 (99.7%) | 72 | **55/72** (76.4%) | **64/72** (88.9%) | 17/72 (23.6%) | active 达标帧损失0；f229 1.2、f294 2.3、f300 3.0、f315 1.8、f316 2.5；f447–520 约 19–21px；P90 8.46px；jump max 22.33px |
| C `233804_453` | 强反光 + 轻微抖动 | 287 | 268/287 (93.4%) | 44 | **41/44** (93.2%) | **44/44** (100%) | 3/44 (6.8%) | f140/150/159/160 = 2.14/3.02/2.11/3.34px；edge4 达标帧损失0；与 edge4 逐帧0差异 |
| S `20261213_134311` | 无困难工况(开箱) | 312 | 311/312 (99.7%) | 0 | - | - | - | visual_valid 311/312；MEASURED 311/INVALID 1；TRUSTED 61/TENTATIVE 251；board_conf 修复后 mean0.900/median0.926；rim_conf median0.984 |
| D `233830_707` | 强抖动(无人工参考标注) | 532 | MEASURED 121/532 (22.7%) | 0 | - | - | - | 自主模式：visual_valid 121/532；INVALID 411；跳变 4.94/18.13/63.39px；不作为精度验收 |

- 困难工况影响：A 遮挡下少量 INVALID/深度冲突但整体稳定；B 强反光下长时漂移是
  主要失败模式，E1G 将漂移段从 64–90px 压至约 19–21px 并恢复 B 达标帧；C 强反光+
  轻微抖动下右侧单边先弱，边门/时序处理使 C 全部 ≤50mm（44/44）且 41/44 ≤5px；
  S 无困难工况在深度不可用情况下仍保持 311/312 可用；D 强抖动只作为鲁棒性风险观察。
- 逐帧结果与完整报告见 `work/G1_E1G_deliverable/`、`work/G1_BC_edge6/`、
  `work/G1_rt2/`、`work/G1_rt3/`、`work/G1_rt4/`、`work/G1_seal_D/`。

## 7. 演示视频
- 最终交付录屏：`work/G1_deliver/demo_deliverable.mp4`
  - 960×720@30fps，1824 帧/60.8s，无片头/分节字卡，四段直接拼接
  - A 1×（遮挡）→ B 1.5× 慢放（强反光）→ C 1×（强反光+轻微抖动）→ 封存 20261213 1×（无困难工况）
  - 画面仅跟踪框 + 篮筐中心投影点 + 文字；框色按 publish label
    （MEASURED 绿 / DEPTH_CONFLICT_LOCALIZED 橙 / INVALID 红）；
    `board_conf`/`rim_conf` 仅数字显示；无 gold/候选/reloc 框
- 调试版（含人工参考标注/事件）：`work/G1_rt3/debug/demo_debug.mp4`，不混入交付。

## 8. AI 使用记录（一条，已核验）
见 `docs/AI_USAGE.md`：2026-12-19 使用 AI 协助接入 E1G+OPT3 ROS2 回放节点、
launch 与交付文档；提交者实际构建并运行了 `colcon build` 与
`ros2 launch hoop_localizer replay.launch.py segment:=A/B/C/S`，核验消息数量
194/687/287/312、header stamp/frame_id/status/board_conf/rim_conf 与冻结基线一致，
并核验交付视频解码回读 1824 帧、E1G 冻结清单 43 文件哈希 0 mismatch。
AI 未修改 E1G 精度规则、阈值或封存输入。

## 9. 目录与复现
```
README.md                         本文件
docs/MEASUREMENTS.md              实物尺寸/测量依据
docs/SYSTEM_BOUNDARY.md           系统边界与自主性（参考库依赖/消融/新视频边界）
docs/AI_USAGE.md                  AI 使用与核验记录
ros2_ws/src/hoop_interfaces/      HoopState/HoopObservation 消息（含 status/conf 字段）
ros2_ws/src/hoop_localizer/       ROS2 回放节点 + launch + datasets/{A,B,C,S}
work/G1_deliver/                  打包交付副本（README、视频、ros2_ws 源码、清单）
work/G1_E1G_deliverable/          E1G 精度冻结（规则/代码快照/结果/清单）
work/G1_rt4/videos/demo_deliverable.mp4  最终演示录屏
```
- 冻结精度基线：`work/G1_E1G_deliverable/manifest.json`（43 文件 SHA256）。
- 复现 E1G 指标需原始缓存/人工逐帧参考标注与 `work/G1_E1G_deliverable/code/`；
  ROS 节点回放不需要重新计算，只需要包内 `datasets/`；结果与视频为只读引用。
- 工作区无远端 git；推送前可用 `git init` 后在远程平台创建仓库并把链接补到本行。

## 10. G1-deliver2 核验（identity 外参 + online 节点）

- 外参：唯一默认改为 identity（`base_from_camera_quat_xyzw=[0,0,0,1]`、
  `base_from_camera_xyz=[0,0,0]`），`tf_static` 同步为 identity；`position`
  直接等于相机系 `p_cam`。可验证：A f0 新 position `(-0.1227,-0.1059,1.3321)`
  是旧 T10 约定 `(1.3321,0.1227,0.1059)` 经 `R_old^T` 的逆变换（全部帧往返误差 0）。
- frozen-replay 重跑 A/B/C/S：消息数 194/687/287/312、状态计数
  A 193/1、B 685/2、C 268/19、S 311/1 与基线一致；日志采样 position 与
  `p_cam` 一致（3 位小数舍入内 ≤3.9e-4 m）。
- online 节点（订阅 bag 的 color/depth 话题并真跑 E1G+OPT3，N30 使最终结果延迟
  30 帧）：A/B/C/S 输出 194/687/287/312 条，与冻结 E1G/OPT3 逐帧比较：
  - 角点最大差 **0.0 px**；`position` 最大差 **≤7.2e-16 m**；
  - `board_conf`/`rim_conf` 最大差 **0.0**；stamp/status/label 不一致 **0 帧**；
  - 事件/回滚一致：B events `[192,510]`、rollbacks `(75,105),(188,218)`；
    C 无；S rollback `(63,93)`；A 无。
- 话题实测捕获（A 段）：`/hoop/estimate` 194 条、`/hoop/observation` 194 条，
  与冻结基线角点差 ≤1.9e-5 px（消息浮点表示）、conf 差 ≤3.0e-8。
- online 参考数据：`ros2_ws/src/hoop_localizer/datasets/reference/`
  （manual_verified 关键帧特征 A/B/C、B/C global 候选池、confidence 模型参数）。
  在线运行不读取 `datasets/<seg>/results.json`。
- 性能/延迟限制：online 单帧耗时沿用 OPT3（normal core A 102.35ms / B 204.35ms /
  C 123.21ms），未达 30fps；N=30 确认窗带来 30 帧确认延迟；`replay` 模式只是
  快速回放冻结结果。

## 11. G1-depthcheck 深度雷达影子诊断（2026-12-19）

- 深度 rim 环在 240×320 深度图上存在但不完整：人工参考 pose 投影 rim 的 ±3 depth-px
  带内兼容深度点角向覆盖 A/B/C 平均约 0.64/0.65/0.57，中心线严格支持约
  0.33/0.36/0.33；反光/遮挡/前景干扰显著。
- 纯深度（无视觉 pose）board-plane RANSAC + 矩形几何推断 rim 中心不可用：
  参考帧中位误差 A 210.9 / B 319.2 / C 484.6 mm，≤150mm 仅 0/6、7/72、3/44。
- 视觉引导 depth rim 圆拟合（影子）可用率 A 192/194 / B 687/687 / C 268/287，
  但中心误差中位约 95.6 / 120.4 / 71.7 mm；`center_diff_mm` 中位全帧
  A 87.7 / B 108.7 / C 64.7 mm，good/wrong 分布重叠，无通用一致性阈值；
  depth FAIL 若用于改状态会大量误伤正常帧。详见 `work/G1_depthcheck/report.md`。
- 已在 `HoopState` 增加 `visual_status/depth_status/depth_position/center_diff_mm/
  consistency`；replay 读取 `datasets/<seg>/depth_radar.json`，online 从实时深度图
  计算；仅影子，不改 E1G 规则/阈值/发布。`work/G1_depthcheck/` 保存逐帧结果与报告。

## 12. G1-conf-gate 置信度门影子诊断（2026-12-20）

- 用 5-fold out-of-fold 置信度重算（非 in-sample）：
  - board_conf OOF AUC **0.901** / Brier 0.088 / acc 0.869（旧 in-sample AUC 0.968，明显乐观）；
  - rim30 OOF AUC **0.834**、rim50 OOF AUC **0.857**（in-sample 0.952 / 0.987）。
- OOF 阈值扫描（降级为不可发布/INVALID）：
  - B wrong 17 在 A/C 参考零损失下可降到 **10**（board<0.3，false reject 2，覆盖率 99.7%→89.2%，降 72 帧）
    或 **8**（board<0.4，false reject 3，覆盖率→85.3%，降 99 帧）；
  - 继续压低 wrong 需大量牺牲 correct（board<0.6: wrong 5 / false reject 6 / 覆盖率 74.1%；combo 0.6/0.9: wrong 4 / false reject 9 / 覆盖率 60.8%）；
  - C 3 个错误帧 f4/f6/f130 的 board_conf OOF 为 .839/.803/.948（高分），`rim<0.9` 或 combo 可降 C wrong 到 1 但 C false reject 3/4、C correct 39→36/35，违反红线；
  - **不存在**同时保持 A/C 零退化且把 C wrong<3 的阈值/组合；不采用置信度为硬发布门，仍只做显示/诊断。
- 语义自洽（评审问题 2）：**拆分 visual_conf 与 publishable**：
  - `board_conf/rim_conf` 保留为 raw visual confidence proxy（INVALID 时也可高，例如 A f108 视觉 pose 1.5px 但深度遮挡 INVALID）；
  - `HoopState` 新增 `bool publishable`（当前仅 `status_label==MEASURED` 时为 true）；`publish_confidence` 保持 TRUSTED/TENTATIVE 决策语义；若下游要求 INVALID 置信=0，应使用 `publishable` 派生有效置信而不抹掉 raw visual_conf。
- 逐帧 OOF/阈值表/报告：`work/G1_conf_gate/`；深度残差弱特征消融 OOF AUC 0.901→0.897，不采用。

## 13. 系统边界与自主性

本系统按 **「预注册场景 + 预建参考库」** 边界交付，属于任务书允许的
「自行定义系统边界」；**不声称 zero-shot / 全新视频同精度**。
（详细版见 `docs/SYSTEM_BOUNDARY.md`。）

### 13.1 交付边界与预建参考库
- **`manual_verified` 关键帧库**（A/B/C）：预先整理并核验的关键帧特征/位姿，
  位于 `ros2_ws/src/hoop_localizer/datasets/reference/keyframes/` 与 `features/`。
- **预生成 global 候选池**：B 段 `b_global_pool_merged.json`、C 段
  `c287_raw_candidates.json`，位于 `datasets/reference/global/`。
- **每段 f0 的一次人工点击初始化**（`clicks`）：A/B/C 用各段 `clicks.json`；
  S（20261213_134311）用 f0 `clicks_e1.json`。`clicks_e2.json` 是末帧 f0311 点击，
  **仅作事后终点参考**，不参与在线初始化/跟踪。

### 13.2 依赖的消融证据（rt1 AUTO：无 manual 库、无 global 池、仅 f0 seed）
| 段 | 全量 E1G | AUTO（仅 f0 seed） | 结论 |
|---|---|---|---|
| A | ≤5px 6/6 | ≤5px 6/6，与 E1G 逐帧 **0 差异** | 该库对 A 无影响 |
| C | ≤5px 41/44、≤50mm 44/44、错发 3 | 同左，逐帧 **0 差异** | 该库对 C 无影响 |
| B | ≤5px 55/72、≤50mm 64/72、错发 17 | ≤5px **34/72**、≤50mm **41/72**、错发 **25** | 依赖只在 B 明显 |

### 13.2.1 C 段 = 无参考库验证段
- **C 的逐帧人工参考标注仅用于事后精度评估，不进入运行时参考库 / global 候选池。**
- rt1 AUTO_C：无 `manual_verified` 库、无 global 候选池、仅 f0 seed 运行 C（287 帧），
  与 E1G_C **逐帧 0 差异**（287/287 行，四角最大差 0.0 px，状态/标签 0 不一致），
  结果保持 **≤5px 41/44、≤50mm 44/44、错误发布 3**。
- 口径：只声明「不进入运行时参考库、仅事后评估」。
  阈值选择曾用 A/B/C 评估，因此 C **不是 blind 独立验证集**，
  而是「无运行时参考库/候选池」验证段。

### 13.3 新视频证据（S = 20261213_134311，312 帧）
- 条件：**无 `manual_verified` 关键帧库、无 global 候选池**，仅 f0 `clicks_e1`
  初始化；`clicks_e2`（末帧）只作事后终点参考。
- 状态：`MEASURED 311 / INVALID 1`；N=30 回滚 **1 次**（`f63 → f93`）；
  帧间跳变 median/P90/max = **1.57 / 3.60 / 6.57 px**；末帧相对 `clicks_e2`
  的**事后终点参考**误差 **4.96 px**。
- **无逐帧人工参考 → 不报告新视频精度。**

### 13.4 明确声明
1. **不声称 zero-shot / 全新视频同精度**。
2. 新视频只能保证：**只给 f0 点击、无参考库能跑**；A/C 同精度、S 状态正常。
3. 新视频要达到 B 段精度，**需先做同样的参考库准备**
   （`manual_verified` 关键帧库 + 预生成 global 候选池）。
4. 若要「新视频同精度」证据，**需在 S 上做逐帧人工参考标注**（当前没有，列为待办）。

