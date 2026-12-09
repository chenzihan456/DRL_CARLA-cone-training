# 2026-12-08 目录与配置整理

本文为历史整理记录；其中原始任务归档和参考论文仅在本地保留，已从发布版本移除。

项目路径：`D:\CollisionAvoidance-Carla-DRL-MPC-main\CollisionAvoidance-Carla-DRL-MPC-original`。

## 文件迁移

| 原路径 | 当前路径 |
|---|---|
| `envs/`、`perception/`、`tracks/` | `cone_racing/` 内同名子目录 |
| `cone_cli.py` | `cone_racing/cli.py` |
| `train_cone.py` 的实现 | `cone_racing/training.py`，原入口保留为薄封装 |
| `evaluate_cone.py` 的实现 | `cone_racing/evaluation.py`，原入口保留 |
| `preview_cone_track.py` 的实现 | `cone_racing/preview.py`，原入口保留 |
| 原避障项目 `World.py`、`Controller/`、`Utils/` 和旧训练/测试入口 | `legacy/original/` |
| 原始 README、requirements、MPC_record.pkl | `legacy/original/` |
| 两份锥桶说明文档 | `docs/` |
| 参考论文 PDF | `docs/references/` |

根目录 README 现在面向锥桶任务，requirements 只列当前锥桶依赖。旧任务归档源码和原说明与整理前备份逐字节一致。没有移动或删除任何训练日志或模型。

## YAML 配置

统一入口：`config/train.yaml`。包括训练预算、续训来源、PPO/LSTM、仿真、赛道、感知、动作、MPC、奖励、终止条件、执行器映射、评估和预览参数。命令行可以覆盖所选 YAML，自定义 YAML 可以只覆盖部分分组。相对路径以项目根目录为基准，不随当前工作目录改变。

沿用整理前参数：20 Hz，24 个锥桶、105 维输入；目标速度 6–10 m/s，MPC 上限 10 m/s；横向和航向惩罚 1.2/0.8；累计训练目标 50 万步。输入速度归一化仍为 8 m/s，保持旧模型输入语义。

续训仍恢复权重、优化器和累计步数，PPO 运行参数来自当前 YAML。网络结构和输入维度必须与 checkpoint 一致，否则在创建 CARLA 环境前报错。修改归一化、奖励或速度范围也会改变任务语义，应通过新日志与独立评估区分。

## 验证和备份

- 原代码和说明备份：`logs/backups/layout_20261208_075635.zip`，37 个文件。
- PyYAML 6.0.2 已安装到现有 `carla-drl` 环境；下载 wheel 已按 PyPI SHA256 校验。
- 14 项离线测试通过，包括 YAML 覆盖、命令行优先级、观测构造、速度限制、自动续训、中断保存、几何、视觉投影和 MPC。
- 与整理前备份比较，15 组路径生成结果及一组 MPC 控制输出一致。
- 最新 checkpoint 离线加载、网络结构和维度检查通过。
- 三个入口的参数解析、只读 dry-run 和离线赛道预览通过。
- 本次未启动或重启训练、未连接 CARLA 进行在线测试，原来正在运行的训练进程未中断。

下次运行 `python train_cone.py` 时使用新目录和 YAML 配置；可以先执行 `python train_cone.py --dry-run` 查看最终参数及自动选择的模型。
