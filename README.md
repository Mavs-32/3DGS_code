# 3DGS 场景中的 Go2 路径规划与交互仿真

本仓库保存交互前端、FOCI 的 Mac 适配规划器、3DGS 场景导入与障碍投影、动态重规划逻辑，以及 Go2 的 MuJoCo 仿真依赖。示例场景 65 提供经过降采样的 3DGS 预览、规划障碍输入和一条预计算路线；不含原始完整扫描、视频或 Python 虚拟环境。

## 目录

- `foci-scene-65/interactive_web/`：浏览器界面。
- `foci-scene-65/interactive_demo.py`：HTTP 接口、路径跟踪、障碍编辑和仿真主程序。
- `foci-scene-65/foci_planner_worker.py`：FOCI 优化器工作进程；`scene_import.py`：3DGS PLY 导入和地图转换；`dynamic_avoidance.py`：栅格与动态避障辅助算法。
- `foci-mac/foci/`：基于 [leggedrobotics/foci](https://github.com/leggedrobotics/foci) 的 Mac CPU 适配代码，保留上游 MIT 许可证。
- `Image_nav_mac/go2_gs_image_nav/`：演示所需的地图工具、Go2 速度控制器与 MuJoCo 资源。`assets/go2_sim/README.md` 列出模型和控制策略来源及许可证。

## 在 Apple Silicon Mac 上运行

建议使用 Python 3.11。在仓库根目录依次执行：

```bash
python3.11 -m venv foci-mac/.venv
foci-mac/.venv/bin/python -m pip install -U pip
foci-mac/.venv/bin/python -m pip install -e ./foci-mac

python3.11 -m venv Image_nav_mac/go2_gs_image_nav/.venv
Image_nav_mac/go2_gs_image_nav/.venv/bin/python -m pip install -U pip
Image_nav_mac/go2_gs_image_nav/.venv/bin/python -m pip install numpy scipy opencv-python mujoco torch

Image_nav_mac/go2_gs_image_nav/.venv/bin/python foci-scene-65/interactive_demo.py
```

终端出现 `Open http://127.0.0.1:8765` 后打开该地址。退出按 `Ctrl+C`。端口冲突时在最后一行加 `--port 8766`。FOCI 首次运行会编译 Warp CPU 内核，可能需要等待。完整操作和导入自己场景的方法见 [交互说明](foci-scene-65/INTERACTIVE_README.md)。

## 功能和边界

网页可选择起点、终点及最多三个途经点，添加静态或沿指定直线移动的障碍，并查看 FOCI 重新优化的路线和 Go2 实际轨迹。示例场景来自三维高斯中心的高度过滤和二维投影。浏览器左侧是高斯中心预览，并非完整 3DGS 渲染；新增障碍直接由用户在页面中指定，不依赖实时相机感知。场景尺度未标定为米，碰撞检查只用于演示，不可直接当作实机安全验证。

## 来源

- FOCI 原项目：<https://github.com/leggedrobotics/foci>，MIT；本仓库的 `foci-mac/` 包含 Mac CPU、精确端点和碰撞诊断等修改。
- Go2 MJCF、网格与预训练速度控制策略的来源及对应许可证见 `Image_nav_mac/go2_gs_image_nav/assets/go2_sim/README.md` 和其中的许可文件。

