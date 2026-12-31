# OneFlow 训练与复现

[项目首页](../README.md) · [模型架构](architecture.md) · [正式配置](../configs/streams.json) · [训练脚本](../scripts/train_oneflow.sh) · [评测结果](streams_results.md)

## 查看现有模型

正式训练已完成。以下命令从 `SGR-WAM/` 运行。`report` 读取配对结果，`audit` 逐局检查开局、轨迹、动作、录像与训练记录，并重建 `results/` 中的三个文件。均不启动训练。

```bash
bash scripts/train_oneflow.sh status
bash scripts/train_oneflow.sh report
bash scripts/train_oneflow.sh audit
```

在同一台八卡镜像执行 `bash scripts/train_oneflow.sh check` 可检查验收签名。`bash scripts/train_oneflow.sh publish` 校验已选权重、独立报告、模型摘要和实际文件，生成 `models/best/policy.json`，不复制权重。工作台启动模型时再次检查文件和训练依赖。

## 训练入口

实测环境为 8 张 L40S。依赖来自相邻项目 `../NomosWAM`，包括 FastWAM 发布权重、训练环境和 RoboTwin 2.0。数据路径及解释器设置见 [robotwin_env.sh](../scripts/robotwin_env.sh)，OneFlow 固定到 [bcadfd13](https://github.com/ky-ji/OneFlow/tree/bcadfd13a6b05ab6c759e7295cf60a998a9d0fed)，优先使用已有缓存。训练和验收均使用 8 张不同的卡。

```bash
# 仅在没有既有训练的独立工作副本中启动
SGR_GPUS=0,1,2,3,4,5,6,7 bash scripts/train_oneflow.sh launch
```

`launch` 按顺序准备数据、核验环境、训练、独立测试和发布。已有 `runs/e2e-oneflow/run.json` 时拒绝覆盖。复训请使用有相同输入资产的独立工作副本，保留本次发布目录。

| 子命令 | 用途 |
|---|---|
| `prepare` | 核对或生成视频分片、真实前缀和评测场景 |
| `verify` | 新训练前做八卡数值、时钟、梯度和显存验收，丢弃验收更新 |
| `train` | 使用已通过的验收凭据开始正式训练，完成后测试和发布 |
| `resume` | 从最近完整断点继续，补齐缺失的评测 |
| `test` | 对已完成训练的模型补齐独立测试，并发布选定权重 |
| `feedback` | 单卡固定小样本检查语义分支对动作的影响，不保存模型 |
| `report` 或 `compare` | 对比 FastWAM、训练前、同权重关语义和完整模型 |

## 数据与监督

| RoboTwin 2.0 | 训练 | 离线验证 |
|---|---:|---:|
| 50 个任务的完整示范 | 26,125 | 1,375 |
| 每 8 步切分的常规窗口 | 733,007 | 38,555 |
| 成功恢复链，每条三段 | 509 | 91 |
| 正常保持窗口 | 3,550 | 711 |
| 配对接触标签 | 1,170 | 232 |
| 有交叉动作结果的分叉 | 76 | 58 |

示范按完整回合划分，验证与训练不共享完整命令轨迹或视频。Dense Reset 训练集含 461 条夹爪干预恢复链和 48 条物理接近偏差等恢复链。分叉前缀来自 28 个训练开局和 21 个验证开局，逐条重建模型缓存。

每卡 30 个普通窗口、1 个恢复窗口和 1 个保持窗口，微批 8、累积 4 次，全局批量 256。动作流匹配权重 1，视频 0.5，空间 0.015，语义 0.05。配对后果与动作决策各 0.02，预热每步使用，后续从各阶段首步起每 32 步使用，共 264 次。

| 优化步 | 阶段 | 更新范围 |
|---|---|---|
| 1–62 | 语义预热 | 新增分支及接触、空间先验 |
| 63–368 | 动作适配 | 增加动作专家 |
| 369–3,427 | 联合训练第一遍 | 增加视频专家、本体编码和动作条件投影 |
| 3,428–6,486 | 联合训练第二遍 | 重新洗牌，保持全参数更新 |

每遍按最长分片计算，共 `ceil(91,752 / 30) = 3,059` 步。前 368 步不计算视频损失，日志中的 `video=null` 符合训练计划。第 369 步起联合优化 6,029,352,068 个参数。T5 和 VAE 使用冻结缓存。

## 选模与评测

- 在初始化及第 62、368、1,133、1,898、2,663、3,427、4,192、4,957、5,722、6,486 步监控相同的 8 个任务、24 个开局。只从联合阶段选模，优先比较成功数，同分时依次比较相对 FastWAM 丢失的成功数和连续轨迹动作误差。
- 选模完成后独立测试 50 个任务，每个任务两局。四种设置共用原生专家可完成的开局、首帧、关节、物体、指令和步数上限。起始编号为 1,420,000 和 1,420,100，实际种子按专家成功条件向后搜索。
- 训练用时约 9 小时 46 分，独立测试约 31 分。训练日志采样点中，逐卡显存使用比例最低 69.11%，活跃张量比例最低 55.8%。[工作台](http://127.0.0.1:7860/sgr)展示进度、损失、动作选择和视频，运行期间每 10 秒刷新。

## 全量评测

[实时进度](http://127.0.0.1:7860/sgr#full)显示 10,000 局的完成数、当前成功率、每卡任务、速度和预计剩余时间。展开任务表可查看单项成绩。页面每 3 秒读取 `/api/sgr/robotwin50`，关闭网页不会中断评测。初期速度和成功率受任务顺序影响。

```bash
# 从 SGR-WAM 目录运行
SGR_GPUS=0,1,2,3,4,5,6,7 SGR_LANES=4 bash scripts/eval_robotwin.sh start
bash scripts/eval_robotwin.sh status
bash scripts/eval_robotwin.sh check
```

`start` 在后台启动。`stop` 停止进程并保留完整回合，`resume` 按指定的卡数和并发数续评，`run` 在前台执行。启动器持有独占锁。`check` 独立检查开局清单及已写入的动作、风险值、回合长度和终止条件。完整回合按原序号提交一次，未完成的回合按相同种子、指令和权重恢复。

使用本地 NomosWAM 评测 `8f97cdb39fe54589` 中专家已验证的开局。固定 seed 42，每个任务在 `demo_clean` 和 `demo_randomized` 各 100 局，使用 unseen 指令。每个试次预留 100 个候选种子，沿用存档中通过检查的那一个。只读取场景、指令、初始状态摘要和步数上限，所有成绩均由发布的 OneFlow 重新执行产生。初始化时对照关节和场景位姿摘要。每条指令按 RoboTwin 原生 qpos 控制执行，保留物理子步的成功判定。

每张 GPU 常驻一份模型，4 个仿真进程交错供给观测。CUDA Graph 分别捕获首段和稳态计算，动作专家继续按单环境调用，保留每 8 步重规划、每局独立的语义历史和 OneFlow 去噪轨迹。每卡启动前用交错轨迹核对原始策略。为提高吞吐量，全量测评不转码录像，原有 100 局同场回放仍可查看。

`runs/e2e-oneflow/robotwin50/` 下的 `panel.json` 固定场景和模型，`progress.json` 保存实时汇总，`log/` 保存控制进程和各卡日志，`episodes/` 保存逐局动作和接触风险。完成全部回合后自动生成 `episodes.csv`，可在页面下载。

### 复核全量结果

正式成绩见[全量闭环](streams_results.md#全量闭环)。在项目根目录使用 CPU 即可从本机存档重建统计。需保留原始 `meta/episodes.jsonl`、训练缓存和相邻项目的 `../NomosWAM/runs/queue.db`。分析脚本以只读方式打开该数据库。

```bash
source scripts/e2e_env.sh
CUDA_VISIBLE_DEVICES='' python scripts/analyze_robotwin50.py
CUDA_VISIBLE_DEVICES='' python runs/e2e-oneflow/diagnostics/robotwin50/summarize.py
```

第一条 Python 命令逐局核对动作、风险、CSV、起始状态、指令与基线，生成 `results/robotwin50.csv` 和 `results/robotwin50.json`。分项表中 `clean_*`、`randomized_*` 每项各 100 局，`gained` 和 `lost` 分别为仅 SGR-WAM 成功和仅 NomosWAM 成功的局数。`delta_pp` 为成功率差，单位为百分点。

第二条命令单独核对事后实验，生成 `results/robotwin50_diagnostics.json`。在 `runs/e2e-oneflow/diagnostics/robotwin50/`，`high-off/` 保存干预动作和风险，`paired.csv` 逐局列出首次高风险、首次动作分歧、各自步数和结果，`measurements/` 保存原动作物理回放，`recovery.mp4` 展示手机和订书机的三组对照。两条命令均不启动仿真，不写入正式评测目录。

## 资产与校验

唯一正式实验目录为 `runs/e2e-oneflow/`。`models/best/` 与 `models/final/` 都是第 6,486 步，`checkpoints/` 保留第 5,722 和 6,486 步的优化器断点。`checks/` 保存验收与分叉记录，`metrics.jsonl`、`validation/`、`reports/`、`eval/` 保存训练、离线验证、闭环统计及录像。

| 其余输入 | 保留用途 |
|---|---|
| `cache/e2e/`、`cache/rt50/` | 550 个视频分片、文本、动作索引和双臂控制数据 |
| `cache/streams/`、`cache/oneflow/` | 分叉历史、原生开局、物理回放和固定求解器版本 |
| `cache/feedback/`、`cache/generalization/` | 恢复数据、文本及组合样本 |
| `runs/feedback/`、`runs/generalization/` | 恢复链来源、保持样本、配对场景及接触先验 |
| `runs/spatial/`、`runs/generation/` | 空间先验、目标和验收用场景 |
| `runs/branch/`、`runs/centering/` | 共用身份检查读取的文件，运行时不调用外部控制器 |

原始验收签名覆盖 54 个本地源码文件。共用求解器、配置解析和校验路径保留训练时版本，其中仍有其他时钟的定义。训练脚本和工作台只选择 OneFlow，加载时会拒绝与验收不符的修改。

```bash
# CPU 回归测试
source scripts/e2e_env.sh
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests
```
