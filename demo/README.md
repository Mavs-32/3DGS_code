# Go2 导航演示视频

下面四段 MP4 可以直接下载观看。演示采用 MuJoCo 仿真记录，按 2 倍速回放，随机种子为 12014。建议先看第一段，三组共用几何控制器，方便区分 ICP 与在线贴标的效果。

| 视频 | 时长 | 看点 |
| --- | ---: | --- |
| [controlled.mp4](controlled.mp4) | 35 秒 | 无纹理走廊。依次比较无 ICP 无贴标、仅 ICP、ICP 加贴标滑窗 |
| [three_way.mp4](three_way.mp4) | 35 秒 | 同一场景，左侧换成初版时序网络。控制方式也有变化 |
| [Go2-comparison.mp4](Go2-comparison.mp4) | 20 秒 | 两组都启用 ICP，仅切换贴标与滑动窗口 |
| [office.mp4](office.mp4) | 26 秒 | 办公室外走廊的四组轨迹与定位误差曲线，改进版两组均未触发 ICP |

无纹理走廊目标在 10.5 米处。橙线只在回放中标出目标，前视相机看不到这条线。贴标在运行中模拟放置。评价依据是实际停车距离不超过 22 厘米且未碰撞、未跌倒。

[运行命令](../new_image_nav/录屏命令.md) · [无纹理走廊数据](../new_image_nav/blank_gs/results/metrics.csv) · [20 米地标尺寸和分辨率实验](../new_image_nav/tag-size/tag-size.png)
