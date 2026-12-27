# SGR-WAM

**动作已经发出，任务真的向前推进了吗？** 模型对同一幅观测生成四段候选动作，并预测每一段执行后能否触发局部进展。执行前 6 步后，重新看三路相机再决定。部署只使用 RGB、关节状态、指令和候选命令。

[闭环实验与结果](docs/experiments/closed_loop.md) · [研究动机与框架图](docs/tasks/motivation.md) · [训练手册](docs/training.md) · [RoboDojo_AL 工作台](http://127.0.0.1:7860/)

## 现在可以看什么

当前提供[联合模型](checkpoints/general/policy.json)，由 400 条真实示范、2,385 个有实际结果的训练窗口和其中 10 个经确认的重抓目标训练得到。五任务独立结果预测测试的宏平均 AUROC 为 **0.903**。受控接触与自由执行分开统计，五任务独立仿真中，首候选和语义排序的完整任务成功率均为 **0/30**。受阻后的局部抬升在给定候选时从 0/12 提高到 10/12，模型自采样时从 4/12 提高到 5/12。详情见[分任务报告](docs/experiments/closed_loop.md)。

- 工作台选择 **SGR-WAM · 多任务**。点击[投币的两段录像](http://127.0.0.1:7860/#b557f102316d4225)或[按键测评](http://127.0.0.1:7860/#32ec5d81d5f143ac)，展开决策记录，点某一步可以跳到对应画面。转发此机器的 7860 端口即可访问。服务未启动时执行 `(cd ../RoboDojo_AL && bash web/start.sh --background)`。
- **SGR-WAM · 首候选**读取同一个 `checkpoints/general`，生成并评分后固定执行第一条。**SGR-WAM · 动作基线**单独保留用户原来的 `checkpoints/bc`，它只覆盖最初四项训练任务。五任务动作预训练权重在 `checkpoints/bc-five`。
- 训练任务为 `push_T`、`press_by_number`、`stack_blocks`、`insert_tubes` 和 `deposit_coin`。`swap_T` 整项留出。任务由语言指令给出，动作模型里没有按任务名选择的控制器。早期的[投币专用实验](COIN.md)单独保留。
- 独立模型有 3,045,521 个可训练参数和 2,782,784 个冻结视觉参数。每条指令的 Qwen3 向量可缓存。每次预测 24 步，部署每次执行 6 步。

## 运行

在 `SGR-WAM` 目录下，使用相邻 RoboDojo_AL 的本地环境与已有权重。三个入口可按需独立执行。

```bash
# 使用现有带标签的多任务缓存，自动调批量，每张训练卡要求至少 50% 显存
bash scripts/train.sh

# 精确使用本轮联合微调的单卡配置，另存权重和采样验证
CUDA_VISIBLE_DEVICES=0 bash scripts/closed_loop.sh fit

# 用当前已部署模型重新跑独立评估，含原生任务、扰动和恢复实验
bash scripts/closed_loop.sh test
```

`bash scripts/closed_loop.sh all` 会从模拟采集开始重跑训练与测试，复用存在的示范和动作预训练权重。每次新实验写独立目录，不覆盖工作台当前版本。只做动作训练时显式指定 `--mode bc`，只做无更新压测用 `--benchmark`。见[完整命令与数据划分](docs/training.md)。

## 代码

- [数据准备](sgr/general/prepare.py)与[训练样本](sgr/general/data.py)独立保存模仿标记和事件结果。
- [共享网络](sgr/general/model.py)、[多卡训练](sgr/general/fast.py)和[部署策略](sgr/general/policy.py)实现动作生成、后果评分和重新规划。
- [物理事件](sgr/general/rollout.py)、[受控接触与重抓](sgr/general/replay.py)、[独立诊断](sgr/general/diagnose.py)和[配对统计](sgr/general/report.py)保留实际执行依据。
- [XPolicyLab 接口](../RoboDojo_AL/XPolicyLab/policy/SGR_WAM/README.md)和[本地测评接入](../RoboDojo_AL/web/sgr_general.py)负责工作台推理。
