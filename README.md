# SGR-WAM

**Semantic-Guarded Reactive World Action Model** 研究双臂多任务操作中的动作后果和自主恢复，支持 RoboTwin 2.0 和 RoboDojo。当前主线使用三视角 FastWAM 初始化，在 RoboTwin 2.0 的 50 个任务上联合训练视频专家、动作专家、本体编码和语义反馈。

## 端到端训练

[网络结构](docs/architecture.md) · [七组设置与积木排序实例](docs/architecture.md#七组评测设置) · [本轮结果与失败分析](docs/e2e_results.md) · [训练进度与同场录像](http://127.0.0.1:7860/sgr#e2e) · [数据、训练、验收与评测](docs/e2e.md) · [配置](configs/e2e.json) · [运行脚本](scripts/e2e.sh)

**首轮端到端训练已完成 6,486 步。** 50 个已训练任务的 100 个新开局中，FastWAM 成功 88 局，统一时钟成功 93 局，加入显式规则后成功 94 局，滚动去噪成功 62 局。纯模型优先参考 `runs/e2e/models/best-common`。统一时钟新增 8 局、丢失 3 局，仍需扩大样本确认收益。工作台的“端到端滚动”使用第 3,427 步的滚动权重。

正式训练在独立进程中从发布权重重新开始。脚本先核验训练数据、因果遮罩、各分支梯度、分布式断点与真实仿真接口。网页把纯神经网络、关闭语义输入的消融和带显式空间校正的版本分开显示。运行 `bash scripts/e2e.sh status` 查看当前进度。

## 历史实验

[全量训练与验证](docs/rt50.md) · [模型架构](docs/architecture.md) · [原始构想](docs/motivation.md) · [实时进度与闭环回放](http://127.0.0.1:7860/sgr)

## RoboTwin 2.0 常规成功率

[空间校正与停滞恢复](docs/spatial.md) · [600 局同场回放](http://127.0.0.1:7860/sgr?compare=native&group=combined&subset=second#feedback) · [单看恢复的作用](http://127.0.0.1:7860/sgr?compare=native&group=recovery&subset=second#feedback) · [结果](results/completion.json) · [逐局 CSV](results/completion.csv)

**50 项已训练任务的 600 局复测中，原版 FastWAM 成功 528 局，首段校正成功 542 局，加上停滞恢复后成功 548 局。** 组合策略新增 27 局，丢失 7 局，成功率从 88.00% 升至 91.33%。分组配对 95% 区间为 +0.67 至 +6.50 个百分点。首批 200 局用于开发恢复策略，单独报告。复测种子在旧快照协议中使用过。

这版冻结 FastWAM，训练空间模型判断何时校正接近动作，长时间停滞时最多重试一次。后 600 局中，恢复相对仅校正多完成 7 局，少完成 1 局。收益来自局部重试，示范接续未挽回失败。此版尚未与 V5 的滚动恢复专家联合训练。

工作台选择 **RoboTwin → 标准场景 → SGR-WAM · 空间校正与恢复**。常规评测统一用种子直接建场，物理快照恢复可能导致静止物体自行移动。下方旧协议的数字仅在各自组内比较。

## 早期实验与消融

### 首段生成

**独立动作生成** · [首段生成和整回合评测](docs/generation.md) · [训练脚本](scripts/generation.sh) · [双视频回放](http://127.0.0.1:7860/sgr?compare=motion&group=direct-attention#feedback)。独立模型生成前 48 步，此后同一 FastWAM 接手。前置实验见[同任务动作选择与物理回放](docs/binding.md)。

100 个固定开局中，普通回归成功 57 次，匹配加权成功 71 次，全程 FastWAM 成功 94 次。新增的 [400 局中途反馈实验](docs/generation.md#第-24-步重规划)固定匹配加权的前 24 步。SGR 重新匹配时，[实时图与旧图](http://127.0.0.1:7860/sgr?compare=motion&group=held-refresh#feedback)分别成功 70 和 54 次。[第 24 步交给 FastWAM](http://127.0.0.1:7860/sgr?compare=motion&group=attention-early#feedback)成功 83 次。SGR 对新图有响应，强制重规划仍未超过沿用原计划。下方接触恢复实验使用另一批场景。

### V5 接触反馈与滚动恢复

[训练和实验协议](docs/feedback.md) · [50 项任务同场回放](http://127.0.0.1:7860/sgr?compare=steady&group=clean-normal#feedback) · [视觉核验对照](http://127.0.0.1:7860/sgr?compare=trigger&group=clean-normal#feedback) · [逐回合 CSV](results/generalization.csv)

**常规开局成功率从 V3 的 159/200 提升到 V5 的 178/200，与 FastWAM 同为 89.0%。** [旧版与新版同场复测](http://127.0.0.1:7860/sgr?compare=upgrade&group=clean-normal#feedback)中，V5 挽回 21 局、丢失 2 局。开启额外视觉核验后，[转二维码](http://127.0.0.1:7860/sgr?compare=trigger&group=clean-normal&result=new&scene=rotate_qrcode-1270301#feedback)新增一次成功，[积木排序](http://127.0.0.1:7860/sgr?compare=trigger&group=clean-normal&result=lost&scene=blocks_ranking_size-1270300#feedback)丢失一次成功。两种 V5 都未救回延迟闭爪破坏的 3 局。

V5 在冻结的 FastWAM 上联合训练约 400 万参数的接触核验、动作条件世界模型、终局风险和滚动恢复专家。新增的训练分支在碰撞始终开启的模拟器中比较正常和受扰两种状态下继续、重试的实际结果。常规执行按 24 步重规划，恢复使用 3 个 8 步块的滚动去噪和阶梯流匹配。

工作台有两个共用同一组 V5 权重的入口。**V5 常规优先** 只在停滞时重试。**V5 指令核验** 还允许连续三次视觉核验且恢复风险较低时重试。两者都从第一帧自主执行。复现从 `bash scripts/generalization.sh help` 开始。

## RoboTwin 2.0 视觉纠错

[泛化实验与复现](docs/transfer.md) · [同场景双视频](http://127.0.0.1:7860/sgr#transfer) · [逐回合结果](results/transfer.json)

在工作台选择 **SGR-WAM · 视觉纠错**。冻结第 57 轮主干，使用四项任务的配对恢复监督训练视觉核验、连续纠正和交回控制。五项任务的 15 个留出场景中，闭爪空抓恢复从 0/15 提升到 3/15，正常对照保持 15/15。旧场景换指令的恢复从 7/18 提升到 16/18。从第一帧开始的两组测试仍为 19/50 和 6/15。

## RoboTwin 2.0 全量联合训练

[最终结果与失效分析](docs/rt50_results.md)　训练在第 65 轮停止。选定的第 57 轮权重在 50 个任务的新场景中成功 19/50，独立三任务复测 3/9。闭爪空抓后的行为对指令措辞敏感，见[同场景换指令回放](http://127.0.0.1:7860/sgr#language)。

**一套 228,068,706 参数的 SGR-WAM** 在 50 个任务的 27,500 条轨迹上联合训练。每轮覆盖 771,562 个示范窗口，每 8 条 qpos 命令重新观察三路图像。动作 Transformer、语义门控、意图对齐和动作条件世界模型一起优化。实测恢复监督的覆盖范围较小，见[数据与限制](docs/rt50.md)。

主实验在 `runs/rt50/`。从 [RoboDojo_AL 的实验页](http://127.0.0.1:7860/sgr) 查看训练曲线、逐卡显存、原生任务结果和三视角回放。在[工作台](http://127.0.0.1:7860/)选 RoboTwin 和 **SGR-WAM · 228M**，可用当前验证最优权重发起新回合。

```bash
# 从已准备的缓存启动新实验。第二条在另一个终端执行。
RT50_RUN=runs/rt50-repro bash scripts/rt50.sh train
RT50_RUN=runs/rt50-repro bash scripts/rt50_watch.sh
```

## RoboTwin 2.0 三任务小模型对照

在 `demo_clean` 上，抓滚筒、抬锅、按订书机各取一条现场示范独立训练。恢复各自的训练场景并从第一帧实时闭环，三个模型全部成功。最终联合模型在迭代场景完成 5/9，冻结权重后独立复测 0/9。相同闭爪命令下，模型能在空抓时重新张爪，完整恢复仍为 0/3。见[训练与评测报告](docs/robotwin.md)和[逐回合记录](results/robotwin.json)。

```bash
# 从 SGR-WAM 项目根目录执行，使用新的运行目录
RT_GPUS=0,1,2 RT_TRAIN_GPUS=5,6 bash scripts/robotwin.sh all runs/rt-repro
```

## RoboDojo 部署结果

部署权重来自 5 项任务的联合训练，共 14.55M 个可训练参数。模型利用 400 条训练示范、288 条实测重置轨迹和其中 104 条通过验证的恢复轨迹。训练和部署共享同一动作网络。

| 测试 | 结果 |
| --- | --- |
| [同一仿真实例的闭环验证](docs/results.md#同一仿真实例的闭环验证) | 每条现场示范独立专训 12,000 步，完全相同的初始观测下自主成功 0/3 |
| 原生五任务 | 0/15 完整成功 |
| 整任务留出 swap_T | 0/3 完整成功 |
| 受控空抓后持续抬起 | 完整模型 8/24，自由阶段分类 9/24，固定 24 步计划 0/24 |
| 稳态模型耗时 | 中位 4.30 ms，P95 5.63 ms，每 4 个控制步更新一次 |

这一版的恢复主要出现在插管任务。完整任务仍未成功，硬门控的独立收益尚未得到验证。详细定义和逐任务表现见[实验报告](docs/results.md)。

## RoboDojo 快速开始

本机已有数据和本地冻结编码器。以下命令从项目根目录运行，训练结果写入新目录。

```bash
# 使用 8 张 L40S 联合训练
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train.sh \
    --out runs/next/full --batch 128 --steps 4800

# 用现有部署权重跑一个原生回合
GPU=0 bash scripts/wam.sh rollout --task stack_blocks --seed 2 \
    --count 1 --batch 1 --out runs/native-check

# 在同一仿真实例上采集、专训、复位并测试一个例子
SIM_GPU=0 TRAIN_GPU=1 bash scripts/snapshot.sh runs/check-one p92
```

需要从数据准备跑到报告时，执行 `CUDA_VISIBLE_DEVICES=3,4,5,7 bash scripts/reproduce.sh runs/reproduction`。工作台使用 `checkpoints/reactive/` 下的验证最优权重。在相邻 `RoboDojo_AL` 中执行 `bash web/start.sh --background`，选择 **SGR-WAM · 端到端**。服务地址为 [localhost:7860](http://127.0.0.1:7860/)。

## 项目布局

| 目录 | 用途 |
| --- | --- |
| `sgr/` | 数据、联合损失、训练、推理和离线验证 |
| `sgr/simulation/` | 物理重置、干预和原生闭环评测，部署不依赖该模块 |
| `sgr/robotwin/` | RoboTwin 2.0 离线数据、原生示范、配对干预、闭环评测与审计 |
| `sgr/large/` | 50 任务缓存、228M 联合网络、训练、验证与在线控制 |
| `sgr/binding/` | 动作匹配与空间预测模型、配对统计和逐局审计 |
| `sgr/feedback/` | FastWAM 接入、示范检索、在线校正与恢复、对照实验 |
| `configs/` | 当前结构与门控配置 |
| `scripts/` | 训练、评测、复现入口 |
| `checkpoints/reactive/` | 当前部署文件。`archive/` 保留历史权重，工作台不会加载 |
| `results/` | [常规执行](results/completion.json)、[首段校正](results/native.json)等各轮汇总、逐回合记录及消融 |
| `tests/` | 算法与数据边界测试、在线回放定位测试 |
| `cache/`、`runs/` | 本地数据缓存、运行日志和优化器状态，不纳入版本控制 |

两套环境分别使用 ALOHA 与 ARX X5。它们的关节输入语义和归一化统计不同，权重分开保存。数据覆盖与测评结论仅限各报告列出的任务。
