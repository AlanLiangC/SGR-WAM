# SGR-WAM

**Semantic-Guarded Reactive World Action Model** 是一个面向 RoboDojo 多任务操作的独立世界动作模型。给定语言指令、头部与双腕图像以及当前关节，模型检查当前子目标、预测动作后的语义状态，并通过滚动流匹配直接生成关节命令。

[模型架构](docs/architecture.md) · [训练与复现](docs/training.md) · [实测与消融](docs/results.md) · [原始构想](docs/motivation.md) · [工作台回放](http://127.0.0.1:7860/#525a9f3f0be14c50)

## 当前结果

部署权重来自 5 项任务的联合训练，共 14.55M 个可训练参数。模型利用 400 条训练示范、288 条实测重置轨迹和其中 104 条通过验证的恢复轨迹。训练和部署共享同一动作网络。

| 测试 | 结果 |
| --- | --- |
| [训练场景过拟合检查](docs/results.md#训练场景过拟合检查) | 专家回放通过的三条示范中，部署模型 0/3，单轨迹专训 0/3 |
| 原生五任务 | 0/15 完整成功 |
| 整任务留出 swap_T | 0/3 完整成功 |
| 受控空抓后持续抬起 | 完整模型 8/24，自由阶段分类 9/24，固定 24 步计划 0/24 |
| 稳态模型耗时 | 中位 4.30 ms，P95 5.63 ms，每 4 个控制步更新一次 |

这一版的恢复主要出现在插管任务。完整任务仍未成功，硬门控的独立收益尚未得到验证。详细定义和逐任务表现见[实验报告](docs/results.md)。

## 快速开始

本机已有数据和本地冻结编码器。以下命令从项目根目录运行，训练结果写入新目录。

```bash
# 使用 8 张 L40S 联合训练
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train.sh \
    --out runs/next/full --batch 128 --steps 4800

# 用现有部署权重跑一个原生回合
GPU=0 bash scripts/wam.sh rollout --task stack_blocks --seed 2 \
    --count 1 --batch 1 --out runs/native-check
```

需要从数据准备跑到报告时，执行 `CUDA_VISIBLE_DEVICES=3,4,5,7 bash scripts/reproduce.sh runs/reproduction`。工作台使用 `checkpoints/reactive/` 下的验证最优权重。在相邻 `RoboDojo_AL` 中执行 `bash web/start.sh --background`，选择 **SGR-WAM · 端到端**。服务地址为 [localhost:7860](http://127.0.0.1:7860/)。

## 项目布局

| 目录 | 用途 |
| --- | --- |
| `sgr/` | 数据、联合损失、训练、推理和离线验证 |
| `sgr/simulation/` | 物理重置、干预和原生闭环评测，部署不依赖该模块 |
| `configs/` | 当前结构与门控配置 |
| `scripts/` | 训练、评测、复现入口 |
| `checkpoints/reactive/` | 当前部署文件。`archive/` 保留历史权重，工作台不会加载 |
| `results/` | [首轮](results/pilot.json)和[第二轮](results/guarded.json)的汇总、逐回合证据及消融 |
| `tests/` | 算法与数据边界测试、在线回放定位测试 |
| `cache/`、`runs/` | 本地数据缓存、运行日志和优化器状态，不纳入版本控制 |

当前只验证了 ARX X5 双臂关节控制。项目可接收其他任务的指令，但数据覆盖与测评结论仅限报告列出的任务。
