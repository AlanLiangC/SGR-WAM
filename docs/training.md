# 独立 WAM 训练与验证

[框架图和损失公式](tasks/motivation.md) · [项目首页](../README.md) · [在线测评](#在线测评)

以下命令从 `SGR-WAM` 目录执行，复用相邻 RoboDojo_AL 的隔离环境与本机预训练权重。从 zsh 启动也请显式使用 Bash。默认任务组合中，`push_T`、`press_by_number`、`stack_blocks`、`insert_tubes` 和 `deposit_coin` 参加训练，`swap_T` 用于整任务留出。

## 单机多卡快速启动

```bash
bash scripts/train.sh
```

[脚本](../scripts/train.sh)使用全部可见 GPU，每卡一个进程。也可用 `CUDA_VISIBLE_DEVICES=0,2,4,6` 限制设备。直接启动默认读 `cache/loop-joint` 及 `checkpoints/bc-five`，同时更新动作流和语义后果头。缺少预备数据时，无参数入口调用[采集和训练脚本](../scripts/closed_loop.sh)构建所需输入。新实验使用独立输出路径。当前可直接评测的联合模型已放在 `checkpoints/general`。

默认使用 1,400 次联合更新，学习率 0.00005，事件损失权重 0.1，每 200 步验证。每张训练卡的显存下限为 50%。默认按吞吐选批量，卡数和批量会改变一次更新看到的样本数。要对齐本轮训练，用下表的单卡命令。

| 目的 | 命令 |
| --- | --- |
| 复用本轮有标签的数据，按固定批量重训与验证采样噪声 | `CUDA_VISIBLE_DEVICES=0 bash scripts/closed_loop.sh fit` |
| 重采监督、联合训练、测试和写报告 | `bash scripts/closed_loop.sh all` |
| 重新测试当前工作台模型 | `bash scripts/closed_loop.sh test` |
| 只压测四任务动作基线 | `bash scripts/train.sh --benchmark --report runs/bench.json` |
| 指定联合训练目录 | `bash scripts/train.sh --batch 256 --out checkpoints/my-joint` |
| 在该目录续训至总计 2,000 步 | `bash scripts/train.sh --resume --out checkpoints/my-joint --steps 2000` |
| 使用自定义数据做动作预训练 | `bash scripts/train.sh --mode bc --data cache/custom --out checkpoints/custom` |

`closed_loop.sh` 的 `all` 模式会复用本地已有的动作预训练权重，使用新的 `runs/<实验名>` 和 `cache/<实验名>`。单独指定 `SGR_RUN` 可固定实验名。每个仿真进程的日志在实验目录的 `log` 下。单独重测时，`SGR_MODEL`、`SGR_DATASET` 分别指定检查点和对应训练清单目录。指定新的 `--data` 将退出默认预设，需显式传入初始化、学习率、步数、损失权重等。完整复现指令、测量值和独立测试限制见[实验记录](experiments/closed_loop.md)。

### 怎么判断显存与吞吐

- **逐卡硬门槛为 50%**。用 CUDA 设备 UUID 找到对应物理卡，通过 NVML v2 读取与 `nvidia-smi` 一致的总显存、已用显存。缓存建好后、每轮试批结束、第一步、日志点和保存点均逐卡检查。每张卡的已用量和当前进程活跃张量都必须达到门槛。只靠缓存分配器的空闲块、驱动保留量或其他进程无法通过。可用 `--min-vram 60` 提高门槛。
- **生效范围**从训练特征驻留到最后一次保存结束。CPU 数据准备、进程启动、首次加载和退出释放显存期间没有下限保证。固定的训练特征在训练和验证时持续驻留。若有效数据不足、空闲显存不足或分片无法满足要求，脚本会在更新前报错。请使用步幅 1 的缓存、增加训练任务或调整卡数。旧的 `cache/demos-general` 步幅为 8，在此机器上不能满足快速入口的下限。
- **自动选批量**默认每卡比较 256、512、1,024、2,048 条。可用 `--candidates 128 256 512` 限制搜索范围，或用 `--batch 512` 跳过搜索。只按单位时间处理的窗口数选择。相同步数下更大的批量会看到更多样本，也会增加单步时间。全局每路批量等于每卡值乘以 GPU 数。联合训练每步各取一批示范和一批已知结果，稀疏标注会重复抽取。比较消融时固定批量、卡数和总步数。吞吐最优不能保证收敛最快。
- **查看日志**。终端和 `settings.jsonl` 给出实际批量、缓存分片和每卡显存。每次训练日志写入 `metrics.jsonl`，包含动作损失、语义损失、每秒窗口数和每卡的 `used_pct`、`live_pct`。默认每 100 步记录一次，可用 `--log-every` 调整。发生验证时还会写各任务指标和快照耗时。
- **测量口径**。`--benchmark` 每档默认计时 100 步，训练前自动选批量默认每档 30 步。可用 `--bench-steps` 修改。计时包括采样、BF16 前向、反向、FP32 梯度同步和裁剪，不含视觉缓存、优化器、验证和检查点。报告文件要求新路径。参见[八卡测试记录与原始数据](experiments/throughput.md)。

### 训练实现

1. 多卡协作从训练折提取冻结 ResNet-18 的三路视觉特征，缓存 LayerNorm 中与参数无关的标准化结果。本轮联合训练每卡缓存 111,479 个不同的有效训练窗口，单个窗口的视觉特征为 `[324, 256]`。大数据集按任务分片。同一个窗口同时有两种监督时只存一次。图像特征不写入策略文件，每次启动按实际冻结权重重建。
2. 每路独立地等概率抽任务，再在任务内等概率抽窗口。联合预设从动作批次中给经过核验的仿真修正预留 1/64，批量为 256 时每步每卡 4 条。跨卡分片在边界处分配对应概率，稀有任务也可见。缓存优先选能满足显存范围的 BF16 或 FP32 布局。可用 `--cache-dtype` 固定精度。`--workers` 控制每进程读缓存的线程数，默认 2。`--encode-batch` 控制每次编码的三视角窗口数，默认 128。
3. 在 GPU 上完成抽样、特征读取和混合精度计算。训练时把注意力的线性投影移到较少的查询端，保留全部可训练参数。批量固定后通过 CUDA 图重放前向与反向，使用一次 NCCL 归约同步梯度，按全局梯度范数裁剪，然后执行融合 AdamW。可用 `--eager`、`--torch-gather` 分别关闭图重放和 Triton 合并读取。
4. 只有主进程验证和写盘。固定的小验证集单独复用冻结特征，训练采样器无法访问。每次验证都重新计算当前模型输出。保存时先复制当前权重和优化器状态，后台写盘，末步等待写完。标准检查点可直接被 RoboDojo_AL 加载。

此路径需要支持 BF16、NCCL 与 CUDA 图的 NVIDIA GPU 和带 NVML v2 的驱动。现有环境包含 Triton。需要在 CPU 检查很少的样本时，使用下方的 `--check`。

## 路径与数据约定

| 内容 | 默认位置或设置 |
| --- | --- |
| 数据根目录 | `/inspire/dataset/robodojo/v1/data/RoboDojo`，可用 `SGR_DATA_ROOT` 或 `prepare --root` 指定 |
| 示范文件 | `<task>/arx_x5/data/episode_*.hdf5`。本机有 35 个任务目录，各 100 条。34 个在 RoboDojo_AL 中有同名任务，`dlc` 仅按离线数据处理 |
| RoboDojo_AL | 工作空间下相邻目录。外置时设置 `DOJO_ROOT`，另需相应的本地运行环境 |
| 冻结视觉主干 | `RoboDojo_AL/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth`。可用 `train --backbone` 替换为相同结构的权重 |
| 缓存文本 | 本机 `/inspire/qb-ilm2/project/spatiotemporal-intelligence-research/ky26298/Projects/pure_checkpoints/Qwen/Qwen3-Embedding-0.6B`。可设置 `SGR_TEXT_MODEL` |
| 缓存和模型 | `cache/`、`runs/`、`checkpoints/`。新训练目录必须为空，使用 `--resume` 才会继续已有训练 |

离线图像由 XPolicyLab 的 `decode_image_bit` 读取，在线观测已经是 RGB。两者共享缩放、三路相机顺序和双臂关节拼接方式。命令顺序为左臂 6 维、左夹爪、右臂 6 维、右夹爪。只取当前图像与 $q_t$，目标为原始命令 `action[t:t+H]`。默认频率 25 Hz，窗口长度 24。快速入口的默认缓存步幅为 1，独立调用 `prepare` 时步幅默认为 8。末尾不足 24 步的示范窗口跳过。每个缓存窗口的 RGB 约 243 KiB，实际空间随任务长度、步幅和数量变化。

### 分组规则

| 来源 | 训练 | 验证 | 测试 |
| --- | --- | --- | --- |
| 示范 | 回合编号末位 0 至 7 | 末位 8 | 末位 9 |
| 本地仿真 | 布局种子 0 | 布局种子 1 | 布局种子 2 |

`--holdout` 选中的任务在所有来源中统一进入 `transfer`。配对分支不会落到不同数据集。语言缓存允许包含验证和测试指令，模型只在训练样本上更新，动作归一化也只统计训练折中允许模仿的窗口。`--limit` 取每项任务按文件名排序后的前若干回合，小于 10 时可能没有完整的验证或测试折。

**本地实验与官方测评的边界**　自采训练数据会用到本地 RoboDojo 的 `Eval_Layout`。使用种子 0 采集训练后，应把种子 0 的页面回放视作开发样例。这里只能报告预先分开的本地实验，不能把使用过评测布局训练的模型成绩当作官方榜单结果。要完全避免使用评测布局，可只用外部有标注的训练轨迹并保留全部原生布局用于评测。

## 从动作基线到语义闭环

### 1　缓存示范与动作基线

以下三步用原四任务动作基线示范自定义实验。它和当前投放的五任务模型有不同的任务列表。四任务缓存为 `cache/dense`，五任务示范缓存为 `cache/loop-dense`。以下是更换任务、留出项或缓存目录时的手动示例。已存在的缓存不能覆盖。

```bash
bash scripts/wam.sh prepare \
  --tasks push_T press_by_number stack_blocks insert_tubes swap_T \
  --holdout swap_T --workers 40 --stride 1 --device cpu --out cache/custom
bash scripts/train.sh --mode bc --data cache/custom --out checkpoints/custom
```

省略 `--tasks` 时会发现数据根目录下所有对应任务。全量准备需要更多磁盘空间，建议先检查可用容量。训练后续应统一使用同一组基线、缓存和留出任务。下面的流程使用默认 `checkpoints/bc` 和 `cache/dense`。

文本缓存按规范化后的完整指令去重。`--mode bc` 只优化动作流，部署时只用首候选。示范文件没有逐窗口语义结果。训练语义头须实际采集带结果的分支，或者提供已经确认的标签。没有逐窗口的语义标签时，联合训练将明确报错。

### 2　从自己的动作基线采集可核验窗口

下面每项任务、每个种子取 8 个布局。`--lag 6 --at 2` 对每个布局同时跑原始分支和延迟分支。延迟分支在从零计数的第 2 个动作块开头保持当前关节目标 6 步，再执行该块前 18 步。记录的是施加干扰后的命令。标签来自执行结果，干扰本身不决定正负。

```bash
for task in push_T press_by_number stack_blocks insert_tubes; do
  for seed in 0 1; do
    GPU=0 bash scripts/wam.sh collect --task "$task" --seed "$seed" \
      --checkpoint checkpoints/bc --out runs/general-records \
      --count 8 --batch 2 --lag 6 --at 2 --objective native || break 2
  done
done
bash scripts/wam.sh report runs/general-records
```

- `--batch` 为一个 Isaac Sim 进程里的环境数，须整除布局数乘以分支数。显存紧张时用 1。`--start` 调整布局起点。`GPU` 是物理卡号，Vulkan 枚举顺序不同时另设 `VULKAN_GPU`。
- 采集按完整 $H$ 步执行，尽量避免把后续重新规划时才看到的信息混入起始动作。终局提前到达时，存储事前生成的完整命令和实际执行长度。已经发生的原生事件可记正例，其余截断窗记未知。`move` 和 `lift` 只标注完整窗口。
- `.npz` 包含各窗口起点的 RGB、关节状态、命令和结果。`.json` 记录每次重规划、实际执行长度、干扰是否生效和原生分数。采集不会向远端提交结果。第一次使用建议先跑 `--count 1 --batch 1`，并使用独立的小目录。
- 可去掉 `--lag`，只记录自然分支。迟滞只是一种制造差异的方式。不能把所有干扰局叫做失败，或把两次重置当成完全相同的物理状态。

**先看 `report` 的 `labels`。** 联合训练也会逐项打印训练任务的正负窗口数。只有任务间有差异、任务内没有正反例时，模型可能只凭指令区分任务，无法验证动作条件。 `native` 使用原生检查推进、阶段得分条目达成或终局成功。部分任务只有终局才给信号。对于全零的任务，先检查原生判分是否足以描述关心的局部事件，或者增加已核验标注。若要研究一般刚体位移或抬升，可独立采集 `--objective move` 或 `--objective lift`，准备数据时也指定同一目标。二者的 3 cm 阈值仅是物理诊断。不要将其解读成对齐、插入或放置成功。

### 3　复用示范缓存，加入结果数据

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/wam.sh prepare \
  --base cache/dense --rollouts runs/general-records \
  --objective native --device cuda --out cache/joint

bash scripts/wam.sh train --mode joint --data cache/joint --init checkpoints/bc \
  --check --device cpu --batch 2 --workers 0

bash scripts/train.sh --mode joint \
  --data cache/joint --init checkpoints/bc --out checkpoints/custom-native \
  --steps 5000 --interval 500 --weight 1
```

`--base` 复用原缓存的任务列表、留出划分、步幅、窗口长度、文本向量和未变化的示范文件。新索引会引用原目录，训练期间请保留两者。若提供了新的示范标注，只重新处理涉及的回合。联合训练的 `--batch 32` 每卡每步各抽 32 条动作示范和 32 条有结果的样本。训练折必须同时有正负结果。确认手册中的事件定义与标注一致后才有必要比较分数。

`--init` 在载入 BC 权重时沿用其归一化参数，任务和留出列表、文本编码器、模型尺寸需一致。显式指定自定义 `--data` 时，省略 `--init` 可从头联合训练。日志保存在 `metrics.jsonl` 和 `settings.jsonl`。每到保存间隔和末步更新 `policy.safetensors`、`policy.json` 和 `resume.pt`。恢复时用原来的数据、参数和目录，省略 `--init`，改用 `--resume` 并设更大的总步数。恢复优化器但重新采样，不能保证与不中断的训练逐位一致。

```bash
bash scripts/train.sh --mode joint \
  --data cache/joint --resume --out checkpoints/custom-native --steps 7000
```

### 4　已有标注时可以跳过仿真采集

每个 JSONL 行标注一个真实窗口。以下是字段格式示例，数值没有经过真实回合核验，勿直接作为训练标签。

```json
{"task":"push_T","episode":"episode_0000003","start":32,"horizon":24,"y":0,"imitate":false}
{"task":"stack_blocks","episode":"episode_0000012","start":88,"horizon":24,"y":1,"imitate":true}
```

- 示范用文件名去掉 `.hdf5`，模拟记录使用回合 JSON 中的 `id`。`start` 是从零计数的命令下标。示范可标注步幅网格之外的起点，模拟记录只能标注实际规划过的起点。
- `y` 取 1、0 或 −1，分别为已发生、已完整观察但未发生、未知。`imitate` 缺省时未标注的成功示范保留动作监督，明确负例会移除该窗口的动作监督。常规仿真记录默认不参与模仿。受控重试实验单独记录已确认的修正目标。仅对确认值得学习的成功修正显式写 `"imitate":true`。
- 训练目录里的 HDF5 默认都是成功示范。含大量失败的自采日志应使用采集数据格式，或为每个窗口显式标记是否模仿。标注单个窗口不会自动移除与它重叠的其他窗口。
- 一次训练只有一个事件定义。自定义标注可使用 `--objective` 给该定义命名。不要把“同一条动作顺序看起来不对”直接当成物理失败。

```bash
bash scripts/wam.sh prepare --base cache/dense --labels my_labels.jsonl \
  --objective verified_progress --out cache/annotated
```

在第 3 步将 `--data` 换成 `cache/annotated` 即可。如果标注的是已采集动作，可在同一条 `prepare` 命令里同时提供 `--rollouts` 和 `--labels`。侧标优先于对应窗口自动记录的值。

### 本轮采用的局部事件与重试

`progress` 保留原生进展。对推 T 再接受中心点到目标的平面距离减少至少 1 cm，对抓取类三任务再接受任一活动物体上升至少 3 cm。按键仍完全按原生检查。每条命令的训练目标由执行前后实测差值给出。重放时只保留完整的 24 步窗口，提前结束后丢弃未执行完的命令。原生自然回合和受控重放采用不同目录。

- `collect --max-blocks 6` 只采前缀，`report` 跳过所有未结束回合。
- `collect --replay cache/loop-dense --objective progress` 使用同折示范的前 72 步，扰动物体位置或命令。加入 `--recovery` 会对正常和抑制闭爪两种情况执行继续与重试。只有重试前物体未明显离开原高度且重试窗口内抬升达标时，此条修正命令才进入模仿流。模型推理时看不到这些标签和布局。
- 测试时加 `--selector checkpoints/general --with-policy`，在动作第 48 步比较两种来源的候选。前者由实验提供两条动作，后者由模型自行采样四条。用 `probe` 分开统计。重抓结果与从初始状态开始的原生成功率分开报告。
- `diagnose` 核对测试来源折、轨迹编号和目标定义。独立仿真测试数据在 `runs/loop/hold`，未并入训练索引，因此完整的语义测试用下面的命令。

```bash
bash scripts/wam.sh diagnose --data cache/loop-joint --checkpoint checkpoints/general \
  --split test --rollouts runs/loop/hold --out runs/semantic-test.json
```

## 验证假设

```bash
bash scripts/wam.sh evaluate --data cache/loop-joint --checkpoint checkpoints/general \
  --split val --out runs/general-val.json
bash scripts/wam.sh evaluate --data cache/loop-joint --checkpoint checkpoints/general \
  --split transfer --out runs/general-transfer.json

GPU=0 bash scripts/wam.sh rollout --task stack_blocks --seed 1 \
  --checkpoint checkpoints/general --out runs/general-pairs \
  --count 8 --batch 2 --policy paired --replan 6 --objective progress
bash scripts/wam.sh report runs/general-pairs --out runs/general-pairs-summary.json
```

`evaluate` 固定噪声，按任务分别报告单候选关节 MAE、夹爪 MAE 以及已标注样本的 Brier 分数、AUROC、正样本率和平均预测值。没有标签时后果样本量为零，只有单一类别时 AUROC 为空。`transfer` 若只有动作示范，则只支持动作误差比较。`evaluate` 核对训练索引摘要，请使用同一版缓存。训练中的验证最多抽取各 512 个窗口，最终评估默认遍历整个指定折。

`rollout --policy paired` 保持相同布局、模型、采样噪声种子、候选数和重规划周期，只改变是否按分数选择。`report` 分任务、种子和干扰条件给出原生成功局数、平均分、采用其他候选次数以及配对胜负。可加 `--lag 3 --at 5` 单列扰动实验。这时 `--at` 的单位是重规划周期。自然组与扰动组分别解读。延迟尚未触发便结束的回合在 `lag_applied` 中不会计为受扰。整任务留出可在 `swap_T` 上单独运行。选定模型后，再用预留的种子 2 和 `--split test` 做一次独立验证。

`--critic no_action` 会从后果头去掉动作，`--critic no_image` 去掉图像，两个对照都保留完整的动作生成器。请用独立目录训练各项对照。若要隔离短周期重规划的作用，在同一权重上比较 `--replan 6` 与 `--replan 24`。动作误差、后果预测和成功率回答不同问题，分开报告。

## 在线测评

在 `SGR-WAM` 目录运行 `(cd ../RoboDojo_AL && bash web/start.sh --background)`，然后打开 [7860 工作台](http://127.0.0.1:7860/)。默认扫描相邻的 `checkpoints/bc` 和 `checkpoints/general`。操作端重启服务时可以分别用 `SGR_BC_CHECKPOINT`、`SGR_WAM_CHECKPOINT` 指定其他绝对路径。标准目录的新权重在刷新时自动发现。

选择 RoboDojo 的任务、ARX X5 和策略。联合版的规划记录给出全部候选的分数、采用的候选和重规划间隔。点已完成回合下的记录可跳到对应录像帧。分数是当前事件头的输出，未经校准时不能解释为最终成功率。没有训练过的任务会标记为留出或新任务。服务不会从 HTTP 请求读取任意权重路径。

如果使用 XPolicyLab 原生入口，可在 `RoboDojo_AL/XPolicyLab/policy/SGR_WAM` 运行以下命令。

```bash
EVAL_NUM=1 bash eval.sh RoboDojo push_T general arx_x5 joint 1 0 0 local local
```

**当前检查范围**　已检查 35 个任务的输入格式，完成独立五任务联合训练、去动作与去图像对照、整任务留出和 RoboDojo_AL 回放。结果见[闭环报告](experiments/closed_loop.md)。

## 无训练核验

在项目根目录运行。下面的 CPU 前向与 WebSocket 测试使用 `cache/check`，已生成时跳过第一条命令。WebSocket 测试在临时目录构造随机网络，调用本地策略服务验证 RGB、JPEG、回合重置和候选记录，完成后自动清理。浏览器检查依赖已经启动的 7860 工作台，测试数据只在当前浏览器页面生效。

```bash
bash scripts/wam.sh prepare --tasks push_T press_by_number stack_blocks insert_tubes swap_T \
  --holdout swap_T --limit 1 --stride 40 --workers 2 --device cpu --out cache/check
bash scripts/wam.sh train --mode bc --data cache/check --check --device cpu --workers 0 --batch 2
bash -c 'source scripts/env.sh; CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_general.py tests/test_fast.py'
bash -c 'source scripts/env.sh; CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 tests/fast_cuda.py'
bash -c 'source scripts/env.sh; CUDA_VISIBLE_DEVICES="" python tests/general_rpc.py --data cache/check'
bash -c 'source scripts/env.sh; "$R/twin/bin/python" tests/general_browser.py'
(cd ../RoboDojo_AL && bash -c 'source web/env.sh; "$R/web/bin/python" -m unittest web.test_server web.test_download web.test_sgr')
```

CUDA 测试只更新临时测试张量来核对 AdamW，WAM 参数始终保持不变。核验包含两个损失的梯度可达性、权重不变、BC 到联合模型的加载、验证分组、原生计数器的模拟输入、缺失标签和多环境隔离。临时测试权重不得用于仿真打分。训练开始后应先用一个小规模真实回合核对事件定义和阳性率。
