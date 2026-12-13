# 场景 65：保留柱子最外层底座的绕障演示

这版障碍图把保留高度下限从 `z≥-0.5` 调到 `z≥-0.8`，让约 `z=-0.68` 的柱子最外层底座进入规划。地面约在 `z=-1.0`，大部分仍被排除。这是按高度筛选，不是地面或障碍物语义分割。

## 结果

- [新俯视图](route_topdown.png)中，灰点是保留的高斯中心，橙点只是人工框出的自行车区域高亮；红虚线是起终点直线，蓝线来自 FOCI，不含人工途经点。起点 `[4.5,1.5,-0.85,0]`，终点 `[8.5,1.5,-0.85,0]`。
- 旧路线进入了新增底座的占用范围：在新完整投影点图上的最小三球心距离 `0.136`，低于当前阈值 `0.20671`，因此已废弃。
- 新路线绕柱子**外侧**到达终点，不再从柱子与自行车之间的窄缝穿过。在 2001 个路径采样位置、完整投影点图上的最小三球心距离为 `0.521`，高于阈值；自行车局部点最小距离为 `1.039`。轨迹长度约 `11.62` 场景单位。
- 规划使用了 36,750 个体素代表高斯，复查使用了 639,899 个高斯中心。`route_demo.json` 中 `via=null`、求解器成功、`collision_validated=false`。
- `route_gaussian.mp4` 是 10 秒的简化四足视觉演示。旧地图、路线、图和视频保存为 `*_before_outer.*`。

## 重新生成

在本目录运行以下命令重建障碍图：

```bash
python rebuild_obstacle_outer.py --scene-dir . --min-z -0.8 --projection-z -0.85
```

在相邻的 `foci-mac` 目录、已安装依赖的 Python 环境中重新规划：

```bash
python demos/mac_ply.py --ply ../foci-scene-65/projected_obstacle_voxel_0p1.ply \
  --start 4.5 1.5 -0.85 0 --goal 8.5 1.5 -0.85 0 \
  --z-range -0.95 -0.75 --num-samples 80 --robot-std 0.10335 \
  --body-half-length 0.196 --body-radius 0.20671 \
  --astar-clearance-radius 0.20671 --endpoint-mode exact \
  --output ../foci-scene-65/route_demo.json
```

重新规划后用完整投影点图复查，并显式给出只用于检查的自行车坐标框：

```bash
python ../foci-scene-65/verify_bike_detour.py --scene-dir ../foci-scene-65 \
  --bike-roi 5.5 6.6 0.7 2.3
```

视频需要 Google Chrome、FFmpeg 和 Viser。从 `foci-mac` 目录运行：

```bash
python ../foci-scene-65/render_walk_gaussian.py \
  --scene-dir ../foci-scene-65 --route-json ../foci-scene-65/route_demo.json \
  --floor-z -1.04 --full-scene --fps 20 --seconds 10 --width 1280 --height 720 \
  --output ../foci-scene-65/route_gaussian.mp4
```

## 限制

图中的白色不等于可通行。高度过滤可能保留升高的地面，也可能丢失低于 `z=-0.8` 的车轮或路缘。当前仅检查投影后的**高斯中心**，没有验证高斯体积、真实机器狗外形、足端接触或动力学。场景尺度也未标定为米，所以这条路线只能用于算法演示，不能直接用于实机。
