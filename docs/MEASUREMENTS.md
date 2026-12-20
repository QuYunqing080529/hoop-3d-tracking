# 实物尺寸与标定依据

本仓库的篮筐定位几何使用以下固定量；依据来自前期的卷尺/激光与多视角交叉检查记录
(`work/handoff2/README.txt`、`work/handoff3/README.md`、`work/G1/G1_report.md`)。

## 1. 篮板外轮廓
- 实测：现场卷尺测量篮板(外轮廓+保护套基准矩形) **1050 × 750 mm**，即
  `W = 1.050 m`, `H = 0.750 m`；代码常量见 `tools/t9_tracker.py:17-18`、
  `work/G1_c44/c44_common.py` 与 `work/G1_c44_geom/geom_calibration.json`。
- 交叉检查：卷尺长宽比 `750/1050 = 0.7143`；三个不同视角图像联合求解的
  aspect 为 `0.7130`，相对差 **0.18%**（handoff2 README）。
- 人工 8 点四角 -> PnP 重投影 RMS **0.42 px**（使用实测尺寸时）；板平面距离
  PnP 约 `1.62 m`，LiDAR 独立平面拟合约 `1.58–1.59 m`（差约 2%）。
- 板坐标系约定：原点 BL(左下)，X 向右，Y 向上，Z 从板面向外；
  外轮廓 `x=0,W; y=0,H; z=0`，单位米。

## 2. 篮筐几何
- 篮筐内径实测为椭圆 **421 × 470 mm**（不是正圆）；圈心高度卷尺测量约
  **1500 mm**（handoff2 / handoff3 README）。
- 板系圈心偏移 `D_RIM = (0.525, 0.150, 0.3505) m`（`work/G1_c44/c44_common.py:29`、
  `tools/t9_tracker.py` 的项目同值代码）：
  - `x = 0.525 m = W/2`：按板中心对称几何推定（handoff3 表明确写 x/y 为标准几何推定）；
  - `y = 0.150 m`：圈心相对板底基准高度，配合 1500 mm 圈高实测与标准篮板安装几何
    约定；最终位姿误差通过人工逐帧参考标注和深度/边界一致性检查验证（见实验报告）；
  - `z = 0.3505 m`：**实测**圈心到背板平面的法向偏移（handoff3 表）。
- `rim radius r = 0.225 m`：用于投影/评估的**等效圆半径**（由内径 421×470 mm
  的等效半径约 0.223–0.236 m 取标称 0.225 m）；因实际篮圈为椭圆，圆投影是
  用于可视化和评测的近似，不是把椭圆硬当正圆测量。代码中 `0.225`
  出现在 `work/G1_c44/c44_common.py`、`work/G1_rt1/confidence_rt1.py` 与圆投影评估脚本。

## 3. 相机与深度
- 彩色/深度内参与外参：来自各段 `data/baginfo/*.json` 的 `color.K/D`
  与 `width/height`；彩色 960×720，深度 320×240 与彩色严格 3:1 采样网格。
- 深度读数为**光轴 Z**（不是斜距）；handoff2 判据：平面拟合残差 Z 假设
  `1.69 cm` vs 斜距假设 `3.10 cm`，故采用光轴 Z。
- 相机光学系到输出 `base_link` 的默认关系为静态外参（见根 README
  `frame_id 与相机系`），可用 ROS 参数覆盖为车辆实际标定。
- 缓存建立方式：`work/G1_wb/build_cache.py`（A/B/C）与
  `work/G1_seal_D/build_cache_seal.py`（20261213_134311, 233830_707）；
  逐帧匹配数分别为 194/194、687/687、287/287、312/312、532/532。

## 4. 引用文件
- `work/handoff2/README.txt`：卷尺尺寸、aspect 交叉检查、椭圆内径、PnP RMS、LiDAR 对照。
- `work/handoff3/README.md`：尺寸/圈心偏移表、漂移与相机系说明。
- `work/handoff/README.txt`：早期占位 W 未实测的记录（后续已被 1050×750 实测替代）。
- `work/G1/G1_report.md`：W/H/D_RIM 冻结常量。
