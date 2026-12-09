# 300 m 锥桶闭环环境

发布说明：仓库仅包含锥桶训练项目。下文所述原始任务归档仅在本地保留，不随仓库发布。

当前锥桶实现集中在 `cone_racing/`，参数集中在 `config/train.yaml`，根目录保留训练、评估和预览入口。原始 `World.py`、`train.py`、`Controller/` 等归档在 `legacy/original/`。使用本机已有的 `D:\anaconda3\envs\carla-drl\python.exe`，不要使用默认 Python 3.13。本机 CARLA 服务端为 0.9.12；以 Python API 实际握手结果核对兼容性。

配置优先级：命令行覆盖所选 YAML，所选 YAML 覆盖默认 `config/train.yaml`。每次运行将完整有效配置保存为 `resolved_config.yaml`，日志中的 `config.json` 同时保留原有字段以兼容旧的日志分析。只检查参数和续训来源可运行 `python train_cone.py --dry-run`，不会连接 CARLA。

地图选择已改为 YAML 中的 `map.path`；原地图和新增技术型地图都在 `maps/`，具体布局参数由各自 `map.yaml` 管理。详见 [地图库说明](../maps/README.md)。旧 `logs/cone_preview` 只是历史预览，运行时读取所选的正式地图定义。

## 场景

通过 OpenDRIVE 生成 180 × 110 m 铺装空地，场地中心为 CARLA `(0, 0)`；运行入口默认会加载这个新场景。不要同时运行别的 CARLA 训练客户端。`--reuse-world` 只允许复用带 `TrainingPad` 标识的场景。

中心线一圈 300 m，赛道宽 5 m，两个弯道半径 20 m，两段直道各 87.168 m，248 个固定锥桶，使用本机 `static.prop.constructioncone` 资产。起点位于 `(0, -20)`，车头沿 +x。直道锥桶间距不超过 3 m，弯道不超过 2 m。赛道真值只参与生成、奖励、终止和诊断。

## 日常使用（PowerShell，在项目目录运行）

先启动 CARLA。如果服务端已在运行，不要重复启动。

```powershell
Start-Process 'D:\CARLA\WindowsNoEditor\CarlaUE4.exe' -ArgumentList '-windowed','-ResX=1280','-ResY=720','-quality-level=Low' -WindowStyle Hidden
```

离线查看赛道，不依赖 CARLA 服务端：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe preview_cone_track.py --offline
```

生成真实场景并保存俯视图、相机检测框：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe preview_cone_track.py
```

产物在 `logs/cone_preview/`：`layout.png`、`overhead.png`、`detections.png`、`preview.json`、`track.json`、`training_pad.xodr`。脚本退出时清理自身生成的演员并恢复同步设置；再次运行会重新创建赛道。

继续已有视觉策略训练，默认自动查找 `logs/` 下最近保存的正式锥桶训练模型，并在新的 `logs/cone_resume_时间戳/` 中记录：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe train_cone.py
```

默认累计训练目标为 **500000 步**，不是在旧模型基础上额外增加 50 万步。每次启动自动按保存时间选择最近的 checkpoint、最终模型或中断模型，恢复权重、优化器状态和累计步数，不会固定退回最初的 10 万步模型。跳过冒烟测试、评估目录和不完整模型；找不到模型时会报错，只有明确加 `--from-scratch` 才从头训练。启动时打印实际模型路径和已保存步数，具体来源也写入新日志的 `config.json`。

按 Ctrl+C 正常中断时会保存 `interrupted_model.zip`，下一次启动自动恢复它。如果强制结束进程、关闭服务端导致异常或断电，只能恢复到最近一次已成功保存的模型（常规 checkpoint 每 10000 步保存一次）。旧进程必须重新启动后才会使用这项自动保存逻辑。

已达到累计目标时脚本直接退出；需要训练更久可用 `--steps 1000000` 把累计目标提高到 100 万步。`n_epochs` 仍为 10，采样按 rollout 长度向上取整。

指定其他 checkpoint：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe train_cone.py --resume logs/cone_20261207_120020/cone_ppo_100000_steps.zip --steps 500000
```

如需明确从头训练：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe train_cone.py --from-scratch --steps 500000
```

不要在使用同一 CARLA 服务端的另一个训练客户端仍运行时启动续训。

默认仿真、相机和控制频率为 20 Hz（每步 0.05 s），可通过 `--fps 10`、`--fps 20`、`--fps 30` 切换。MPC 步数同步调整，预测时域保持约 1.2 s；静止、倒行和回合限时仍按仿真秒数判断。该频率是仿真时间采样频率，实际每秒处理步数取决于渲染和求解耗时。

`--observation vision` 是默认值，使用 RGB 颜色/轮廓检测和深度定位，不读取演员位置作为策略输入；这是固定天气下的基线识别器，不是已训练的神经网络检测器。可选 `--weather-randomization`、`--dropout 0.1`、`--position-noise 0.05`。建议先检查识别结果，再开启扰动。

`--observation truth` 仅用于理想感知对照。它也会生成图像用于诊断，但策略位置来自仿真真值，不应称为识别结果。两种模式会记入配置和评估文件。

评估训练好的模型（替换实际路径，输出目录需不存在）：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe evaluate_cone.py --model logs/cone_YYYYMMDD_HHMMSS/final_model.zip --seed 10000 --episodes 10 --output logs/cone_eval_10000
```

检查视觉和控制链路，可使用只读取同一观测的简单几何基线：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe evaluate_cone.py --baseline --fixed-start --episodes 1 --output logs/cone_baseline
```

基线不等同于训练好的 PPO，其成败用于发现感知和控制问题。评估生成每回合 JSON、逐步轨迹 CSV 和汇总 JSON，包含完圈、碰撞、出界、跟踪误差、检测匹配率及 MPC 失败率。检测诊断使用 1 m 门限的一对一位置匹配，与完整检测数据集上的标准 AP 指标不同。

## 输入、输出和训练语义

观测为 float32、105 维：24 个锥桶各 `[x/30, y/30, confidence, valid]`，加 4 个自车状态和上一时刻 5 维动作。坐标为车体 x 向前、y 向右，单位 m。按车体前向距离、横向位置排序，不足补零。短时记忆仅保留 0.2 s 的传感器检测，并补偿自车运动；不会用地图补齐漏检。

5 维动作决定两个车体坐标路径点 `(x1,y1)`、`(x2,y2)` 和目标速度。当前 YAML 目标速度为 6–10 m/s，MPC 上限为 10 m/s。使用切线连续的局部 Hermite 曲线，按预测时刻采样；MPC 输出加速度和前轮转角，转换成 CARLA 油门、制动和转向。新 MPC 独立于原控制器，使用自行车运动学，默认 24 步预测（20 Hz 下为 1.2 s）、完整末端状态约束，求解失败时制动。

奖励包含沿中心线的有符号进度、横向/航向误差、控制变化和失败惩罚。碰撞、车身四角出界、持续静止/倒行会终止；超过默认 150 s 为截断。按 25 m 顺序检查点累计 300 m 才算完成一圈。随机起点时圈终点随本回合起点移动；完成的是从该起点出发的一整圈。

锥桶策略、观测和奖励与原避障任务不同，不能直接复用原避障模型。当前续训使用的是已经完成首轮训练的同一锥桶任务模型。训练步数会按 rollout 长度向上取整；续训使用独立日志目录，保留旧日志和模型。

## 验证

```powershell
& D:\anaconda3\envs\carla-drl\python.exe -m unittest discover -s tests -v
```

这些离线测试覆盖周长、闭合、锥桶边界、进度回绕、像素深度恢复、检测记忆和真实 QP 的全部状态转移。真实 CARLA 验证和 PPO 短训结果另见 `logs/` 中的实际产物；离线测试不代表已经完成训练或能稳定完圈。
