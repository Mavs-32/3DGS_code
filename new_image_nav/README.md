# Go2 图像导航与深度纠偏

这里保存独立的 MuJoCo 仿真实验。视觉定位成功时，用当前及最近三次匹配的信息预测视觉位置与航向的观测方差，交给 EKF 融合。匹配失败时，用已校准的里程计预测，并尝试把实时深度与估计位姿下的地图深度做点到平面 ICP 配准。默认选择 **C，按可观测方向纠偏**。原仓库的 FOCI 网页演示保持独立。

## 运行 20 米走廊实验

已验证环境为 Apple Silicon、Python 3.13.12。以下命令从 3DGS_code 根目录开始。需安装 Git。合成走廊无需下载扫描文件或安装 3DGS 渲染器。

```bash
cd new_image_nav
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash setup.sh
bash run.sh test
bash run.sh --mode C --seeds 12014
```

[setup.sh](setup.sh) 把 [Image_nav 固定版本](https://github.com/jmxaaa/Image_nav/tree/94339fc5b44af32d741822023a1eb9bdb92a0ed0) 检出到独立的 `.runtime/go2_gs_image_nav`，应用 [兼容补丁](compat/runtime.patch) 和配置。若已有包含该提交的本地 Git 仓库，可改用 `IMAGE_NAV_SOURCE=/absolute/path/to/Image_nav bash setup.sh`。脚本不修改已有仓库。Go2 模型和控制策略沿用上游的资产及许可。

运行三组配对实验，再用保存的控制指令重新驱动 MuJoCo，检查关节状态与首次碰撞，生成 `runs/summary.csv`。

```bash
bash run.sh --mode all
bash run.sh verify
```

默认种子为 12014、12015、12016。每趟的轨迹、匹配和拒绝原因在 `runs/{A,B,C}/OD_<seed>.json`，关节状态在同名 NPZ。已有结果自动跳过。改代码后请先将 runs 目录另存，避免混用不同版本。verify 需要三组默认种子齐全。命令成功只表明实验运行完成，是否到达要看 summary.reached。

## 对比结果

[逐趟数据](results/summary.csv)记录了同一条 20 米路线上的九次闭环仿真。走廊宽 1.6 米，端墙在 21 米处。预先给定起点和目标，传感器带噪声。每趟最多 90 秒，机器狗以估计位置判断是否停车。只有控制器完成停车且实际距离不超过 22 厘米才算到达。

| 模式 | 平均首次碰墙时的前进距离 | 进入目标范围 | 碰侧墙 | 碰端墙 | 成功停车 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 退化就丢弃整帧 | 8.27 m | 0/3 | 3/3 | 0/3 | 0/3 |
| B 取消退化检查 | 15.33 m | 0/3 | 2/3 | 1/3 | 0/3 |
| C 仅纠正可靠方向 | 20.66 m | 3/3 | 0/3 | 3/3 | 0/3 |

![九次仿真到首次碰墙的实际轨迹](results/comparison.png)

C 三次距离目标最近时只差 8.4～8.8 厘米，但估计还差 2.78～2.84 米。平行墙提供横向和航向约束，沿走廊方向仍会漂移。仿真里程计对前进增量乘 0.86，三次都没有有效视觉匹配，无法积累校准样本。所有方案均超时。该实验不验证神经网络在有视觉观测时的效果，也不代表实机性能。

## 代码与训练

- [gate.py](gate.py) 编码当前匹配质量和最近三次匹配与里程计的运动差异。[covariance.py](covariance.py) 用 24 → 24 → 12 → 2 的 MLP 预测平面位置与航向方差，构造 EKF 的观测协方差。推理使用 [noise.npz](noise.npz)。
- [recovery.py](recovery.py) 积累至少五对合格的视觉与里程计位移，估计前进比例和航向漂移。视觉丢失时调度深度配准与延迟融合。
- [depth.py](depth.py) 包含 A、B、C。C 根据归一化信息矩阵的特征值筛选可观测方向，投影 ICP 增量和 EKF 增益。B 仅供对照，遇到严格奇异矩阵时直接求逆可能失败。
- [walk.py](walk.py) 构建无纹理走廊，使用真实的 SIFT 匹配流程和几何路线跟踪。仿真真值用于生成传感器读数、训练标签与评估，行走时不传给定位器。三组均关闭在线重规划。
- 运行 `bash run.sh train` 从 data 中的数值仿真样本训练。12 条训练路线共 662 对，含增强共 31,776 个样本。路线 5 仅用于验证。新权重和指标写入 `runs/training/`，不覆盖随附权重。

## 可选的原扫描场景

[trial.py](trial.py) 运行固定扫描路线。需另装 Git LFS 与适合设备的渲染后端。下例针对 Apple Silicon，在上面的环境中执行。

```bash
git -C .runtime/go2_gs_image_nav lfs pull --include="assets/scan/test2_yup.ply,assets/test2_corridor/gaussian_atlas.npz"
python -m pip install jaxtyping rich packaging 'mpsplat @ git+https://github.com/zacsmms/mpsplat.git@5a6bf1b05f67b055135734db10134ae1caabdab1'
bash run.sh scan C OD normal
```

三个参数依次为 ICP 模式 A/B/C、恢复模块 G（仅神经 EKF）/O（加里程校准）/D（加深度）/OD（两者都开）、丢失特征的时间段 normal（不干预）/middle（8～18 秒）/end（22 秒起）/all（初始化后全程）。扫描版需要单独评估，上表仅对应合成走廊。
