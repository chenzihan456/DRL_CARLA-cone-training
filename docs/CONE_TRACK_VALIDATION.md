# 实测记录：2026-12-07

说明：本文保留早期实验的路径、参数和测试结论，不能视为当前版本的验证。2026-12-08 代码已迁入 `cone_racing/`，旧任务归档到 `legacy/original/`，运行说明与最新参数以根目录 README 和 `config/train.yaml` 为准。日志目录和历史模型路径保留。

项目目录：`D:\CollisionAvoidance-Carla-DRL-MPC-main\CollisionAvoidance-Carla-DRL-MPC-original`。

本次新增 `tracks/`、`perception/`、`envs/`、`tests/`，以及 `cone_cli.py`、`preview_cone_track.py`、`train_cone.py`、`evaluate_cone.py` 和使用说明。原 `World.py`、`train.py`、`Controller/`、`Utils/`、`requirements.txt` 无修改，已用 Git 检查；没有覆盖旧文件，因此未另外创建备份副本。

## 实际环境

- Python：现有 `D:\anaconda3\envs\carla-drl\python.exe`，3.8.20。
- CARLA 客户端、服务端握手均为 0.9.12。
- sb3-contrib 2.2.1；Gymnasium、OpenCV、CVXPY、ECOS 均可导入。
- 本次实际启动了 CARLA，并使用离屏渲染完成真实仿真，没有只停留在离线几何检查。
- 生成了 180 × 110 m 场地、300 m 中心线、5 m 赛道、248 个橙色 constructioncone。
- 原有地图未作为选址成果；采用方案中约定的 OpenDRIVE 独立铺装场地。

## 几何和控制检查

`python -m unittest discover -s tests -v`：6 项通过。包括周长与闭合、锥桶偏移边界、进度正反向回绕、场地 XML、合成图像的深度定位、短时记忆的坐标更新，以及 MPC 在启动、转弯和 ±π 附近的求解和全部状态转移约束。

## 真实视觉闭环

以下完整一圈及首次 PPO 短训为初始 10 Hz 版本记录；当前默认已提高到 20 Hz，MPC 使用 24 步并保持 1.2 s 预测时域。这些历史指标不能直接视为 20 Hz 下的完整一圈成绩。

运行几何基线，不使用 PPO 权重，只读取与 PPO 相同的视觉锥桶观测；固定起点、seed=42、ClearNoon。证据：`logs/cone_baseline_validation/episodes.json`、`summary.json` 和 `trajectory.csv`。

| 指标 | 本次结果 |
|---|---:|
| 完成情况 | 完成一圈 |
| 进度 | 300.142 m |
| 仿真用时 | 102.1 s |
| 横向误差 RMSE | 0.249 m |
| 最大中心横向误差 | 0.716 m |
| 碰撞 / 出界 | 0 / 0 |
| MPC 求解失败率 | 0 |
| 检测位置匹配精度 | 99.86% |
| 检测位置匹配召回 | 66.98% |
| 匹配检测的位置误差 | 平均每帧匹配误差的均值 0.091 m |

位置匹配使用 1 m 门限，召回的分母为视场内的几何真值锥桶；它不是标准目标检测 AP。只验证了一回合，不代表不同天气、全部起点或高速条件下的成功率。

截图：`logs/cone_preview/overhead.png` 是 CARLA 实际相机俯视图；`detections.png` 是前视相机检测框；`layout.png` 是离线设计图。起点截图检测到 13 个锥桶，匹配 13 个，均值误差约 0.098 m。

## PPO 训练链路

视觉输入下运行 32 步 PPO，rollout=16、batch=8、epoch=1，完成参数更新、TensorBoard 写入及模型保存：`logs/cone_ppo_smoke/final_model.zip`。此目录仅为冒烟验证，正式训练建议使用默认新日志目录和正常 rollout 参数。

随后成功加载模型，在 seed=10000、10001 的随机起点各评估一次，单回合限时 5 s。结果分别是超时和出界，均未完成一圈；两回合 MPC 失败率均为 0。证据：`logs/cone_ppo_smoke_evaluation/`。

**尚未完成正式 PPO 训练，也没有宣称 PPO 已学会完圈。** 当前视觉识别是颜色和轮廓基线，深度相机提供定位；未训练专门的神经网络锥桶检测器。

正式训练、独立评估及参数说明见 [CONE_TRACK.md](CONE_TRACK.md)。

## 提高到 20 Hz 后的检查

默认 dt 改为 0.05 s，MPC 为 24 步；可通过所有入口的 `--fps 10/20/30` 切换。停车、倒行和出生稳定时间保持原来的仿真秒数。

6 项离线测试重新通过。CARLA 重新启动后，以视觉基线在固定起点运行 3 s，完成 60 步，无碰撞、无出界，MPC 失败率为 0；按配置的短时限正常截断。证据位于 `logs/cone_20hz_validation/`，本次没有重跑完整一圈，也没有测定实际墙钟时间的处理帧率。
