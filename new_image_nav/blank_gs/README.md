# 无纹理 3DGS 走廊对照

直接查看[双屏演示](../../demo/Go2-comparison.mp4)、[实验图](comparison.png) 和 [三种随机种子的结果](results/metrics.csv)。视频根据实际关节和机身状态在 MuJoCo 中渲染，为观察者添加了橙色终点线和侧墙配色。这些提示不进入定位。对照图上方是贴标组第 6 秒的相机输出。深度图颜色仅作展示，暗紫色为无效深度。

## 场景与对照规则

- uniform_corridor.ply 是二进制 3DGS PLY，Z 向上，米制，SH0，136450 个高斯。六个面同色且无纹理。尺寸 25 × 1.6 × 2.6 m，X 范围为 −1 至 24 m。碰撞与路径规划栅格由同一组墙体坐标生成。
- 起点给定为 (0,0)，目标为 (10.5,0)，走廊尽头在目标后 13.5 m，前向有效深度上限为 8 m。启动后站稳的机身初始 X 约 −3 cm。目标与起点均以地图为准。此测试不评价全局图像初始化。
- 所有前后视 RGB 和深度由 PLY 经项目的 GaussianRenderer 在 Metal 上渲染，保留原相机噪声、失深和 JPEG 压缩。运行时贴标在后视 RGB 上按透视投影合成，使用地面的渲染深度。未预埋标志，未模拟贴标硬件和腿部遮挡。
- 不加载办公室特征库。24 个参考视角均无 SIFT 特征，无法建立检索词典。定位调用上游 SIFT 和少于 12 点的失败判断。若任一查询达到 12 个点，测试会中止并提示需要构建真实索引。ICP 在匹配失败时使用相同的 3DGS 生成深度参考。
- H 和 D 共享相同的几何跟踪、EKF、深度 ICP、前向里程增量系数 0.86、12 cm 刹车触发半径。D 增加在线地标、后视观测和 30 帧最多 5 个码的纵向滑动窗口。首枚在启动时放置，后续每累计至少 0.8 m 纵向里程增量触发。
- 物理仿真中的真实位姿仅用于生成传感器、模拟落点、显示和评估。实际终点误差为机身与目标的平面距离。停车且误差不超过 22 cm、无碰撞及跌倒才算达标。reached 仅表示控制器已停车。
- 结果局限于同一条路线和三个噪声种子，不能直接推断真实硬件效果，也未单独区分贴标与窗口的贡献。

## 复现与回放

从 [环境准备和录屏命令](../录屏命令.md) 开始。在 new_image_nav 目录下运行以下命令。audit.py 按每帧控制指令重新驱动 Go2，核对真实位姿、关节状态和碰撞。生成视频需要 FFmpeg 和 macOS 字体。

```bash
bash blank_gs/run.sh audit.py
bash blank_gs/run.sh verify_demo.py
bash blank_gs/run.sh replay.py
bash blank_gs/run.sh three_way.py
bash blank_gs/run.sh three_way.py --controlled
```

如需重算六组记录，使用 `bash blank_gs/run.sh compare.py`。这会更新 results 中的对应结果。三屏中无 ICP 的轨迹取自 demo_runs。文件名为 blank_original 的组使用初版时序网络，blank_noicp 的组与其余两组共用几何控制器。
