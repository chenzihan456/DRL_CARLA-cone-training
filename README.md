# CARLA 锥桶赛道：Recurrent PPO + MPC

当前训练任务：300 m 闭环锥桶赛道，车载 RGB + 深度相机识别锥桶，Recurrent PPO 规划局部路径和目标速度，MPC 控制车辆。

## 文件组织

```text
config/
  train.yaml                  # 训练、环境、感知、速度、奖励及 MPC 参数
  technical.yaml              # 新复杂赛道的地图选择覆盖
maps/                         # 两条赛道定义、坐标、预览和共用地面
cone_racing/
  settings.py                 # YAML 读取、校验与路径解析
  cli.py                      # 命令行覆盖配置
  training.py                 # 自动续训、保存与中断恢复
  evaluation.py               # 确定性评估
  preview.py                  # 赛道预览
  envs/                       # Gymnasium 环境和 MPC
  perception/                 # 锥桶识别、位置恢复和短时记忆
  tracks/                     # 赛道几何和 CARLA 场景生成
train_cone.py                  # 保留的训练入口
evaluate_cone.py               # 保留的评估入口
preview_cone_track.py          # 保留的预览入口
tests/                        # 无需启动 CARLA 的测试
logs/                         # 历史模型、日志、配置快照与备份
docs/                         # 使用说明、历史验证记录、参考论文
```

## 日常使用

建议使用 Python 3.8（本项目验证环境），先安装依赖：

```powershell
conda create -n carla-drl python=3.8
conda activate carla-drl
python -m pip install -r requirements.txt
```

另行安装与 CARLA 服务端版本匹配的 CARLA Python API（本项目使用 CARLA 0.9.12）。训练/评估前手动启动 CARLA；不要给需要显示画面的 CARLA 加 `-RenderOffScreen`。

仓库不包含训练模型和日志。首次训练使用 `python train_cone.py --from-scratch`；首次离线检查使用 `python train_cone.py --from-scratch --dry-run`。以下续训命令适用于已有本地 checkpoint 的情况。

只检查配置和将要恢复的模型，不连接 CARLA，不开始训练：

```powershell
python train_cone.py --dry-run
```

每次自动接着最近保存的模型训练：

```powershell
python train_cone.py
```

默认读取 [config/train.yaml](config/train.yaml)。修改文件后下次启动生效，不热更新运行中的训练进程。累计目标由 `training.steps` 决定，达到后退出；提高该值可以继续更久。按 Ctrl+C 保存中断模型；强制结束只保证恢复到最近一次成功保存的模型。

命令行仍可临时覆盖 YAML，例如：

```powershell
python train_cone.py --steps 1000000
python train_cone.py --config config/my_experiment.yaml --dry-run
python preview_cone_track.py --offline
python -m unittest discover -s tests -v
```

自定义 YAML 可以只写需要覆盖的部分；未知参数和不合法的速度约束会报错。每次训练把最终有效参数写入新日志目录的 `resolved_config.yaml` 和 `config.json`，旧日志与 checkpoint 路径保留。

## 常用参数位置

| YAML 分组 | 内容 |
|---|---|
| `training` | 累计步数、自动续训、设备、随机种子和保存频率 |
| `ppo` | 学习率、采样步数、batch、epoch、熵系数、折扣及损失权重 |
| `policy` | LSTM/MLP 结构，新模型使用；续训保留已有结构 |
| `environment` | CARLA 地址、FPS、回合时限、随机起点、扰动 |
| `map.path` | 启动地图地址，指向 `maps/` 内的定义文件 |
| `perception` | 相机、锥桶数量、量程、输入归一化 |
| `action` / `mpc` | 目标速度、路径点范围、预测时域、约束与代价 |
| `reward` / `termination` | 奖励权重、终止条件 |
| `control` | 加速度到油门、刹车的映射 |

当前数值沿用整理前设置：20 Hz、105 维观测、目标速度 6–10 m/s、MPC 上限 10 m/s，横向/航向惩罚权重 1.2/0.8。速度归一化仍为 8 m/s，保持已有模型的输入语义。改变锥桶数量、网络结构或归一化会影响 checkpoint 兼容性或策略输入分布。

详细说明：[锥桶环境](docs/CONE_TRACK.md)、[历史验证记录](docs/CONE_TRACK_VALIDATION.md)。

地图统一保存在 [maps/](maps/README.md)。原地图为 `maps/stadium_300/map.yaml`，新复杂地图为 `maps/technical_300/map.yaml`。在 YAML 中修改 `map.path` 即可选择；每个地图自己的 `geometry` 和控制点在对应的 `map.yaml` 中设置。训练/评估会保存地图快照和哈希，离线预览不连接 CARLA。

## 参考路径采样

`action.reference_sampling: arc_length` 沿曲线弧长按速度积分采样，加减速从当前实测速度平滑起步。MPC 默认预测时域为 1.2 s，超过第二个控制点后沿末端切线延伸。`legacy_x` 可恢复旧采样以作对照。确定性评估使用动作均值。

## Upstream and license

Based on [gustavomoers/CollisionAvoidance-Carla-DRL-MPC](https://github.com/gustavomoers/CollisionAvoidance-Carla-DRL-MPC), which also credits [yangggzhang/Carla-MPC](https://github.com/yangggzhang/Carla-MPC). This repository contains the cone-training project; the upstream task source and thesis are excluded. The original MIT license and author attribution are preserved in [LICENSE](LICENSE).
