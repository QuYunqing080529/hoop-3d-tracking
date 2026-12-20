# AI 使用记录（一条，已核验）

- 日期：2026-12-19
- 任务：G1-deliver 交付整理。
- AI 参与内容：协助把冻结的 E1G+OPT3 逐帧结果接入 `hoop_interfaces` /
  `hoop_localizer` 的 ROS 2 回放节点与 `replay.launch.py`，生成根目录 README、
  测量依据与交付清单草稿；未修改 E1G 精度规则/阈值，未修改封存输入。
- 提交者核验方式（实际运行并观察输出）：
  1. `source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select hoop_interfaces hoop_localizer`
     -> 两包构建成功。
  2. `ros2 launch hoop_localizer replay.launch.py segment:=A`（B/C/S 同样运行）
     -> A/B/C/S 分别发布 **194/687/287/312** 条 `HoopState` 与同数 `HoopObservation`，
     状态计数与冻结基线一致（A 193/1, B 685/2, C 268/19, S 311/1）。
  3. 订阅抽查 `/hoop/estimate`：A f0 `stamp=40497.649684666`、
     `frame_id=base_link`、`status_label=MEASURED`、`board_conf=0.996`、
     `rim_conf=0.989`、`position=(1.332,0.123,0.106)`（单位 m，base_link）。
  4. 交付视频 `demo_deliverable.mp4` 解码回读 **1824 帧 / 60.8 s @30fps**；
     E1G 冻结清单 43 文件 SHA256 无 mismatch。
- 结论：AI 建议的交付结构与回放代码经上述命令复核后采用；AI 未代替人工
  进行 E1G 规则判定或封存数据查看决策。

## 第二条（G1-deliver2，已核验）

- 日期：2026-12-19
- 任务：G1-deliver2 —— 修正 `base_link` 外参为 identity；新增从 bag color/depth
  话题逐帧运行 E1G+OPT3 pipeline 的在线 ROS 2 节点与 `online.launch.py`；保留
  `replay.launch.py` 冻结结果回放模式；更新 README；不改 E1G 精度规则/阈值。
- AI 参与内容：修改 `localizer.py` 默认外参与 `tf_static` 为 identity；新增
  `online_engine.py`、`confidence.py`、`online_localizer.py`、`online.launch.py`，
  将 E1G/OPT3 算法模块与 online 参考数据（manual_verified 关键帧特征、B/C global
  候选池、confidence 模型参数）打包进 `hoop_localizer`；整理核验脚本与文档。
  未修改 E1G 精度规则/阈值，未修改 20261213 数据。
- 提交者核验方式（实际运行并观察输出）：
  1. `source /opt/ros/jazzy/setup.bash && cd ros2_ws && colcon build --packages-select hoop_interfaces hoop_localizer`
     -> 两包构建成功。
  2. frozen-replay：`ros2 launch hoop_localizer replay.launch.py segment:=A/B/C/S`
     -> A/B/C/S 分别发布 194/687/287/312 条 `HoopState` 与同数 `HoopObservation`，
     状态计数 A 193/1、B 685/2、C 268/19、S 311/1 不变；A f0 新 `position=
     (-0.123,-0.106,1.332)` = 旧 T10 约定 `(1.332,0.123,0.106)` 的 `R_old^T` 变换
     （`R_old=[[0,0,1],[-1,0,0],[0,-1,0]]`）；所有帧往返误差 0。
  3. online：`ros2 launch hoop_localizer online.launch.py segment:=A/B/C/S bag:=<mcap>`
     -> 节点订阅 `/camera/color/image/compressed` 与 `/camera/depth/image_rect`，
     真正逐帧运行 E1G+OPT3（N30 确认窗延迟 30 帧输出最终轨迹）。A/B/C/S 输出
     194/687/287/312 条；与冻结 E1G/OPT3 逐帧比较：最大角点差 **0.0 px**、最大
     `position` 差 **≤7.2e-16 m**、最大 `board_conf/rim_conf` 差 **0.0**、stamp/
     status/label 不一致帧 **0**；事件/回滚一致（B events [192,510]、rollbacks
     (75,105),(188,218)；S rollback (63,93)）。
  4. ROS 话题捕获：A 段 `/hoop/estimate`/`/hoop/observation` 各 194 条，与冻结
     基线角点差 ≤1.9e-5 px（消息 float 表示）、conf 差 ≤3.0e-8。
- 结论：AI 建议的在线节点与 identity 外参实现经构建、四段 launch、话题捕获和
  逐帧定量比对后采用；AI 未代替人工进行 E1G 规则判定或数据封存决策。
