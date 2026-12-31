# SGR-WAM · OneFlow

**最终模型为第 6,486 步的 OneFlow 权重。** 模型每执行 8 步，就用三视角画面核对上一次动作的结果，再更新 32 步双臂动作计划。继续或重试由同一个动作专家生成。

[模型架构](docs/architecture.md) · [训练与复现](docs/streams.md) · [评测与消融](docs/streams_results.md) · [同场回放](http://127.0.0.1:7860/sgr)

## RoboTwin 2.0 全量测评

**9,277 / 10,000 成功，成功率 92.77%。** 标准场景 4,645 / 5,000（92.90%），随机化场景 4,632 / 5,000（92.64%）。覆盖 50 个训练过的任务，每种场景、每项任务各用 100 个开局。相比同场 NomosWAM 净增 39 局，其中挂杯净增 42 局。当前证据支持部分任务改善，整体优势仍有不确定性。

[全量成绩与逐局下载](http://127.0.0.1:7860/sgr#full) · [50 项明细](results/robotwin50.csv) · [结果解读](docs/streams_results.md#全量闭环) · [重试与误松爪闭环对照视频](http://127.0.0.1:7860/api/sgr/robotwin50/recovery.mp4)

**自然重试可以挽回任务，也可能打断正常搬运。** 对全部 262 个风险分数曾达到 0.5 的开局，单独关闭高风险时刻的语义注入。相比干预侧，完整模型独赢 18 局、独输 23 局。视频展示重试成功、重试失败和提前松爪各一例。补充对照单独计分。

```bash
bash scripts/eval_robotwin.sh status
bash scripts/eval_robotwin.sh check
```

[全量评测说明](docs/streams.md#全量评测)包含启动、续评与 CPU 复核命令。正式记录保存在 `runs/e2e-oneflow/robotwin50/`。

## 独立小样本复测与离线分叉

| RoboTwin 2.0 · demo_clean | 结果 |
|---|---:|
| 已训练的 50 个任务，每个任务两个新开局 | **95 / 100** |
| 留出分叉中应重试时选对动作 | **22 / 23** |
| 留出分叉中应继续时选对动作 | **17 / 17** |

重试和继续统计生成的前 8 步更接近哪条成功轨迹。关闭同权重的语义注入后，重试降至 0/23，继续保持 17/17。常规闭环开关语义各成功 95 局，两个指标分别报告。

[看 48 秒离线动作对比](http://127.0.0.1:7860/sgr?fork=highlights#forks) · [空杯抓空](http://127.0.0.1:7860/sgr?fork=15#forks) · [挂杯误判](http://127.0.0.1:7860/sgr?fork=25#forks)。每段左侧关闭语义注入，右侧开启。前 4 秒为正常抓取，后 4 秒为提前闭爪。[回放和计分说明](docs/streams_results.md#离线动作回放)

## 使用

从 `SGR-WAM/` 执行。已有训练记录可以直接查看，无需启动训练。

```bash
bash scripts/train_oneflow.sh status
bash scripts/train_oneflow.sh report
bash scripts/train_oneflow.sh audit
```

[测评工作台](http://127.0.0.1:7860/)选择 **RoboTwin → SGR-WAM · OneFlow → demo_clean**。例如选择 `click_bell`，填入种子 `1420000` 可从已测开局启动。服务未运行时执行 `bash ../RoboDojo_AL/web/start.sh --background`。远程使用时转发 7860 端口。

## 项目索引

| 路径 | 内容 |
|---|---|
| [sgr/streams](sgr/streams/) 与 [sgr/e2e](sgr/e2e/) | OneFlow 求解、语义反馈、联合训练和原生仿真 |
| [configs/streams.json](configs/streams.json) | 正式训练配置，启动器固定选择 `oneflow` |
| [scripts/train_oneflow.sh](scripts/train_oneflow.sh) | 训练、断点续训、独立评测和发布入口 |
| [sgr/deploy.py](sgr/deploy.py) 与 [scripts/web.sh](scripts/web.sh) | 校验导出权重、连接工作台和仿真器 |
| `runs/e2e-oneflow/models/best/` | 上线文件 `model.safetensors`、`model.json` 和 `policy.json` |
| `runs/e2e-oneflow/` | 训练日志、两个断点、最终权重、场景、逐局动作与录像 |
| [results](results/) | 全量任务成绩、配对统计、闭环重试诊断与小样本消融 |

大文件存放在项目空间的 `runs/` 和 `cache/`，未纳入 Git。其余数据目录仅保存本次训练用到的输入和校验材料，具体用途见[资产说明](docs/streams.md#资产与校验)。
