# 投币原型与历史实验

多任务模型与训练方法见[项目首页](README.md)。下面的专用运动模块和历史数字只适用于这次投币实验。原型使用独立命名的检查点与程序。放置扩展和交还控制权的后续实验已停止，部分日志不用于统计。

这个原型在 RoboDojo 的 `deposit_coin` 里检查一个具体问题。机器人闭爪、抬手之后，要继续搬运，还是回去再抓一次？它从当前腕部图像预测两种动作各自的短期后果。只有预测搬运可行时才继续。重抓后再次检查，最多重抓一次。

[研究动机与公式](docs/experiments/coin_method.md) · [实验协议](docs/experiments/protocol.md) · [结果与反例](docs/experiments/results.md) · [适配器检查](docs/experiments/adapter.md)

## 直接观察

在工作空间转发 **7860** 端口，打开 [RoboDojo 测评工作台](http://127.0.0.1:7860/)。若现有页面仍显示旧策略列表，刷新页面。需要启动服务时，从 `SGR-WAM` 目录执行以下命令。

```bash
(cd ../RoboDojo_AL && bash web/start.sh --background)
```

在工作台选 **RoboDojo → deposit_coin → ARX X5**。选择策略后可以开始新测评。原生回放中点击下方的判断记录可跳到那一帧，每局分别记录手别、分数和采用的动作。工作台一次运行一个作业。

| 观察目标 | 使用判断 | 记录判断，保留原动作 |
| --- | --- | --- |
| 正常抓取 | [SGR-WAM](http://127.0.0.1:7860/#3932df51a59f494d) | [SGR-WAM 对照](http://127.0.0.1:7860/#5d43d37949724bcc) |
| 第一次下探受限 | [SGR-WAM 空抓实验](http://127.0.0.1:7860/#0cfad90df56343db) | [SGR-WAM 空抓对照](http://127.0.0.1:7860/#e5ea075014c54bb1) |
| 原版 FastWAM 自然回合 | [FastWAM + SGR](http://127.0.0.1:7860/#b9514769198540af) | [FastWAM + SGR 对照](http://127.0.0.1:7860/#32e0ce5411794b91) |

额外的单分数诊断有[正常](http://127.0.0.1:7860/#183275f229fa4f64)和[首次下探受限](http://127.0.0.1:7860/#0e41ef9ff64d4389)两组。表中链接是当前工作空间的原生单环境运行记录，每项两局。最后一行另需大模型权重和显存。**快速看现象**可以打开[三组实录](results/examples.mp4)。要逐帧比较相同布局，可以打开以下本地页面。

- [小模型配对回放](http://127.0.0.1:7860/sgr-review/)包含正常和干扰回合，可筛选恢复成功、重抓未完成和对照成功但 SGR 失败等情形。
- [FastWAM 配对回放](http://127.0.0.1:7860/sgr-review/fastwam.html)标出了重新读取观测的帧。蓝色刻度对应左侧对照组的规划时刻。
- [即时重规划对照](http://127.0.0.1:7860/sgr-review/timing/)比较延续缓存与立即重算。
- [局部证据实验](http://127.0.0.1:7860/sgr-review/cues.html)固定本体状态和其他画面，比较 20 条示范中换入带币或空抓局部后，两种模型各自怎样响应。

页面也可离线打开，入口在 `../RoboDojo_AL/eval_result/SGR_WAM/review/`。复制时保留同目录的 MP4、PNG、字体和 JSON。服务仅供可信网络使用。[HTTP 接口与配置](../RoboDojo_AL/web/README.md)

## 模型范围

| 部分 | 参数 | 用途 |
| --- | ---: | --- |
| [接触目标网络](sgr/actor.py) | 117,236 | 由头部相机估计硬币与投入口的平面位置和方向，本轮训练 |
| [后果读出](sgr/world.py) | 2,050 | 共享特征上的两个线性输出，本轮训练 |
| 腕部编码器 | 157,504 | 复用本地 ResNet-18 到 layer1，冻结 |
| [低层运动控制](sgr/motor.py) | 1,304,063 | 复用已有的 Adaptive 几何控制、腕部微调和双臂交接，冻结 |
| 合计 | **1,580,853** | 其中 **119,286** 个参数在本轮优化 |

固定单任务指令，无文本编码开销。小模型是训练出的视觉模块加已有控制器，控制器仍有预定动作阶段。原先的恢复颜色规则未接入决策。选配的 [FastWAM 迁移](sgr/transfer.py) 用原版大模型生成初始轨迹，低搬运分数时清空剩余动作并交给小模型重新观察和抓取。迁移实验同时改变了执行器，单独报告。

## 快速迭代

以下命令均从 `SGR-WAM` 运行。使用 Bash 读取本地环境文件，无需修改系统 Python。默认使用相邻的 `RoboDojo_AL` 及其 `.runtime/dojo`、`.runtime/vla`、`.runtime/web` 和 `.runtime/twin`。已有发布权重在 [checkpoints/coin](checkpoints/coin/)，迭代输出写入独立目录。

```bash
# 约 3.3 MiB 的本地冻结特征。缓存不存在时从完整训练集生成
bash -c 'source scripts/env.sh; python -m sgr.refit --out checkpoints/iteration'

# 从原始缓存图像完整重训读出，用于图像或标签变化后的常规迭代
bash scripts/fit.sh checkpoints/from_images

# 连同接触网络一起训练，需要 CUDA，默认 4800 步
CUDA_VISIBLE_DEVICES=0 REFIT_ACTOR=1 bash scripts/fit.sh checkpoints/from_scratch
```

`sgr.refit` 固定使用当前 100 条成功示范与 720 次仿真试验的划分。修改原始样本或标签后用 `--build` 更新特征。更改训练集规模时请使用 `scripts/fit.sh`。`--delay-only` 只用最初的延迟闭爪采集和成功示范拟合，便于复现数据消融。所有拟合只监督实际执行的选项。

**在新权重上试一局**，可从原生适配器运行。此命令使用种子 0 的首个布局。训练和仿真不要与占用同一 GPU 的其他大作业同时启动。

```bash
ckpt="$(realpath checkpoints/iteration)"
(cd ../RoboDojo_AL/XPolicyLab/policy/SGR_WAM && \
 EVAL_NUM=1 bash eval.sh RoboDojo deposit_coin "$ckpt" arx_x5 joint 0 0 0 local local)
```

要在工作台选择同一版迭代权重，请在无活动作业时停止旧服务，再用 `SGR_CHECKPOINT` 指定绝对目录。重新使用默认启动命令即可恢复发布配置。已生成的配对报告始终对应冻结的发布权重。

```bash
ckpt="$(realpath checkpoints/iteration)"
(cd ../RoboDojo_AL && bash web/stop.sh && SGR_CHECKPOINT="$ckpt" bash web/start.sh --background)
```

## 从数据重建

- 原始 HDF5 在 `/inspire/dataset/robodojo/v1/data/RoboDojo/deposit_coin/arx_x5/data/`，可设置 `SGR_DATA`。图像使用 XPolicyLab 的 `decode_image_bit`。仿真器与原生布局来自 `RoboDojo_AL`。
- 使用现成的 `RoboDojo_AL/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth` 和 `RoboDojo_AL/checkpoints/Adaptive/model.safetensors`。后期采集还使用 [checkpoints/collector](checkpoints/collector/)，这是开发期的小型接触网络，保留它是为了复现数据分布。
- `cache/` 和 `runs/` 为本地生成目录。当前工作空间已经有完整缓存。以下采集耗时远高于训练，已有数据可跳过。模拟器接触和渲染有随机波动，重新生成数据不保证相同的权重或成绩。

```bash
bash -c 'source scripts/env.sh; python -m sgr.demos'
GPU=0 BATCH=8 bash scripts/collect.sh all
CUDA_VISIBLE_DEVICES=0 REFIT_ACTOR=1 bash scripts/fit.sh checkpoints/rebuilt
bash -c 'source scripts/env.sh; python -m sgr.audit --checkpoint checkpoints/rebuilt --contacts runs/fresh --out runs/rebuilt_audit.json'
```

`collect.sh` 支持分步执行 `delay`、`reopen`、`contacts` 和 `fresh`，分别生成最初 336 个干预试验、补充 384 个短暂松爪试验、4,096 张接触训练与验证图像以及 160 个重新加载的场景。每个训练布局组合两种接触条件与两种实际执行选项，按整个布局划分训练与验证。仿真器物体位姿只用于标签和事后统计。遇到重置失败时原编号保留，待进程退出后按日志补齐缺失批次。

## 评测与复核

快速开发检查可用下列 8 回合。每次使用新的输出目录，避免覆盖旧结果。

```bash
GPU=0 SEED=0 BATCH=8 bash scripts/sim.sh eval runs/try01 --start 0 --count 2 \
  --policy open,world --fault none,shallow --video --checkpoint checkpoints/iteration
```

完整复核按[预先冻结的协议](docs/experiments/protocol.md)和[附加诊断](docs/experiments/diagnostics.md)进行。多卡示例可改成 `--gpus 0` 或 `bash scripts/ablation.sh 0`。每卡一个并行仿真进程。主实验在每批前检查代码和权重摘要，跳过已完成的批次，禁止混用不同版本。FastWAM 数据目录已存在时，保留原始记录，复跑另指定输出目录。

```bash
# 小模型主实验，默认保存到 runs/main
bash -c 'source scripts/env.sh; python -m sgr.benchmark --gpus 1 2 3 4 6 7'

# 仅在新目录重跑迁移实验时执行，单张 46 GB L40S 同时容纳策略与 8 路仿真
GPU=5 SERVER_GPU=5 START=8 COUNT=32 BATCH=8 bash scripts/reference.sh runs/transfer_repeat checkpoints/coin

# 开发区四种决策消融
bash scripts/ablation.sh 0 1 2 3 4 5 6 7

# 生成或校验辅助诊断
bash -c 'source scripts/env.sh; python -m sgr.refit --delay-only --out checkpoints/delay && python -m sgr.controls'
bash -c 'source scripts/env.sh; CUDA_VISIBLE_DEVICES=0 "$R/vla/bin/python" -m sgr.sensitivity --resume'

# 从已有记录验证全部视频、复算分数、生成工作台页面
bash scripts/report.sh

# 无需启动仿真的测试
bash -c 'source scripts/env.sh; python -m pytest tests -q'
(cd ../RoboDojo_AL && bash -c 'source web/env.sh; "$R/web/bin/python" -m unittest web.test_server web.test_download web.test_sgr')
```

原生适配器在 [RoboDojo_AL/XPolicyLab/policy/SGR_WAM](../RoboDojo_AL/XPolicyLab/policy/SGR_WAM/README.md)。它所在的 XPolicyLab 是单独的 Git 工作树，迁移到另一台机器时需同时保留这部分、`RoboDojo_AL/web` 中的接入改动和本目录。
