# 锥桶赛道地图库

所有正式地图定义、地面 OpenDRIVE、赛道坐标和离线预览统一放在本目录。`logs/` 中旧地图导出仍保留为历史实验产物，不是启动时读取的地图源文件。

| 地图 | 定义文件 | 特点 | 周长 / 宽度 | 锥桶数 |
|---|---|---|---|---:|
| 原体育场形 | [stadium_300/map.yaml](stadium_300/map.yaml) | 两条直道、两个半圆弯 | 300 m / 5 m | 248 |
| 新技术型 | [technical_300/map.yaml](technical_300/map.yaml) | 连续变曲率、上下 S 形段、左右转向切换 | 300 m / 5 m | 252 |

两条赛道共用 [common/training_pad.xodr](common/training_pad.xodr) 的 180 × 110 m 平整铺装地面，使用不同的锥桶布局。技术型赛道由周期三次样条构成，包含 4 次曲率符号切换，最小中心线转弯半径约 12.86 m；它比原赛道更紧、更依赖连续转向和速度选择。控制点会整体缩放到中心线周长 300 m。

## 在 YAML 中选择启动地图

编辑项目根目录的 `config/train.yaml`：

```yaml
map:
  path: maps/stadium_300/map.yaml
```

选择新地图只需替换这一行：

```yaml
map:
  path: maps/technical_300/map.yaml
```

相对地址以项目根目录为基准，也支持绝对路径。默认保留原赛道，没有自动改变正在运行的场景。

也提供仅覆盖地图选择的 `config/technical.yaml`，先检查参数、地图几何和续训来源：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe train_cone.py --config config/technical.yaml --dry-run
```

之后使用相同配置启动训练或评估：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe train_cone.py --config config/technical.yaml
& D:\anaconda3\envs\carla-drl\python.exe evaluate_cone.py --config config/technical.yaml --model logs/实际目录/模型.zip --output logs/technical_evaluation
```

训练默认仍从最近保存的模型续训，不会因为换地图而自动清空网络。地图改变后记录到新的日志目录，不能把不同地图的训练奖励视为同一条件下的比较。

## 修改地图与预览

每个地图目录中的 `map.yaml` 是运行时使用的定义：

- `terrain`：相对该定义文件的 OpenDRIVE 地面路径。
- `geometry`：周长、赛道宽度、锥桶间距；`radius` 仅用于体育场形赛道。
- `control_points`：技术型赛道的周期样条控制点，按行驶方向排列。

`layout.png`、`centerline.csv`、`cones.csv`、`track.json` 和地图目录中的 `training_pad.xodr` 是离线导出。直接改导出 CSV 不会改变场景；请修改 `map.yaml` 后重新生成：

```powershell
& D:\anaconda3\envs\carla-drl\python.exe preview_cone_track.py --config config/stadium.yaml --offline --output maps/stadium_300
& D:\anaconda3\envs\carla-drl\python.exe preview_cone_track.py --config config/technical.yaml --offline --output maps/technical_300
```

离线预览：[原赛道](stadium_300/layout.png)、[新赛道](technical_300/layout.png)。

每次训练和评估保存地图路径、ID、定义和地面的 SHA256，以及可独立读取的 `map_definition.yaml` / `map_terrain.xodr` 快照。以后源地图变化，仍可用当时的地图快照复现布局。

## 本次验证范围

完成两条赛道的离线构建、周长/闭合、锥桶边界、连续航向、场地范围和自交/过近路线检测；通过配置选择与地图快照重建测试。没有启动 CARLA 或在新赛道训练、评估，因此尚不代表车辆已验证能跑通新地图。
