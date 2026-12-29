# RoboDojo 训练、验证和部署

RoboTwin 2.0 的接触反馈、普通场景评测和同场回放见[指令核验与动作后果](feedback.md)。独立模型见[228M 全量训练与原生测试](rt50.md)。早期单例过拟合和三任务对照见[小模型复现](robotwin.md)。

从项目 `SGR-WAM/` 执行。训练和 Isaac 使用相邻 `RoboDojo_AL/.runtime/dojo`，策略服务用 `.runtime/vla`，工作台用 `.runtime/web`。已有的 `scripts/env.sh` 会设置路径。默认数据根目录为 `/inspire/dataset/robodojo/v1/data/RoboDojo`，支持用 `SGR_DATA_ROOT` 覆盖。

## 快速训练

本机已准备好 600 条示范和 360 条重置轨迹。八张 L40S 上已测得每次更新使用全局 1024 个窗口。使用新的输出目录，避免覆盖服务中的权重。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train.sh \
    --batch 128 --steps 4800 --interval 400 --out runs/next/full
```

复现当前部署的四卡设置可改用 `CUDA_VISIBLE_DEVICES=3,4,5,7` 和 `--batch 256`。每卡批量按窗口计。八卡实测来自首轮 4000 步。第二轮使用四卡，空出的显卡并行评测。每卡一个进程，默认采用 BF16 自动混合精度、CUDA Graph、梯度归约、裁剪和融合 AdamW。基础学习率 0.0002，预热至多 200 步，余弦衰减到 10%。用 `--eager` 可关闭图捕获。

训练前按卡分配互斥图像区间，各自计算冻结视觉特征，随后通过 NCCL 汇聚。每张卡常驻约 34.4 GiB 的 FP32 patch 数据，供随机抽取当前和未来帧使用。预处理只保存冻结部分的输出，后续视觉瓶颈和动作专家联合更新。缓存装入后、前 10 步、每 100 步以及每个验证点分别核对 NVML 与活跃张量。任一卡任一比例低于 50% 会报错。该配置针对本机 46,068 MiB 卡，其他容量需调整实际训练数据量，未用无效占位分配。

`settings.json` 记录选项和初始显存，`metrics.jsonl` 记录训练、验证与每张卡的显存。`policy.json` 和 `policy.safetensors` 始终是当前验证最优权重，`resume.pt` 保存最近的优化器和网络。恢复时指定同一目录和更大的总步数，并保持模型、数据和消融配置一致。断点恢复会重新初始化采样随机流。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train.sh \
    --resume --out runs/next/full --steps 6000 --batch 128
```

## 从数据到完整报告

```bash
CUDA_VISIBLE_DEVICES=3,4,5,7 bash scripts/reproduce.sh runs/reproduction
```

该命令创建新目录，复用现有缓存，缺失时从原数据构建。之后运行联合训练、留出示范验证、三类接触干预和六项原生评测，最后写入 `runs/reproduction/report.json`。不会切换线上权重。每一阶段也可单独运行。

```bash
# 只在缺少对应缓存时运行这两行
bash scripts/wam.sh prepare
bash scripts/wam.sh reset runs/collection

# 下列命令假设 runs/next/full 已经训练完成
bash scripts/wam.sh evaluate --checkpoint runs/next/full --out runs/next/offline.json
bash scripts/wam.sh test runs/next runs/next/full
bash scripts/wam.sh report runs/next --out runs/next/report.json
```

- `prepare` 直接读取 RoboDojo HDF5 的 25 Hz 关节命令和三相机 RGB。依赖本地 `RoboDojo_AL/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth` 与 `pure_checkpoints/Qwen/Qwen3-Embedding-0.6B`。后者可由 `SGR_TEXT_MODEL` 指定。所有阶段关闭在线下载。
- `cache/loop-dense/` 包含示范窗口、`semantic.json` 和 `instruction.safetensors`。五项训练任务各 100 条，编号末位 0–7、8、9 分别用于训练、验证、测试。`swap_T` 全量留出。400 条训练示范共 109,094 个窗口，50 条验证示范，50 条测试示范。每个动作窗口必须包含完整 24 帧。未来视觉标签按当前窗口起点加 4 取样，靠近尾部时截断到最后一个完整窗口。
- `cache/resets/` 中每次物理干预分别保留 JSON 和 NPZ。训练为 seed 0，每项 24 条源示范，验证为 seed 1，每项 6 条。每条 4 个分支。seed 2 专供测试。采集与标准评测都要求空的目标路径，避免同名数据混用。部分采集失败时查看 `runs/<名称>/log` 并按未完成的完整布局范围补采。
- 每 400 步用验证折选模。分数越低越好，等于示范短期 MAE 加 0.2 倍实测恢复 MAE、0.1 倍门控均衡错误率和 0.025 倍空抓双查询失败率。首轮 `--lift-only` 去掉末项。示范验证按每 12 个窗口取一个，最终离线测试使用所有留出窗口。所有动作 MAE 默认按训练示范的增量尺度归一化。
- `test` 固定测试折第 4–7 条接触示范和自然布局 3–5。`pilot` 复现首轮范围。汇总程序会检查权重摘要、示范重叠、各分支数量和末段高度。局部恢复与原生成功分别报告。

## 小规模复查与消融

```bash
GPU=0 bash scripts/wam.sh rollout --task press_by_number --seed 2 \
    --count 1 --batch 1 --out runs/native-check
GPU=1 bash scripts/wam.sh probe --task insert_tubes --seed 1 \
    --count 1 --batch 3 --out runs/contact-check

# 使用同一个全局批量复现两项训练消融
for variant in no-reset no-dropout; do
    CUDA_VISIBLE_DEVICES=3,4,5,7 bash scripts/train.sh --"$variant" \
        --steps 4800 --batch 256 --out "runs/next/$variant"
    bash scripts/wam.sh evaluate --checkpoint "runs/next/$variant" \
        --out "runs/next/$variant/offline.json"
done
bash scripts/wam.sh report runs/next --out runs/next/report.json
```

`--no-reset` 仅去掉训练折的重置数据，仍用相同验证折。`--no-dropout` 关闭本体状态掩码与噪声。推理消融 `--variants full ungated chunk` 在同一检查点上对比硬指针、自由阶段分类和 24 步固定计划。每项接触示范有三种前缀，每一批必须整除总回合数。

## 在线评测

本机部署目录为 `checkpoints/reactive/`。工作台核验格式、重置监督标记以及文件 SHA-256。默认从项目目录加载，无需上传。要观察新模型，通过启动服务时的环境变量指定验证最优目录。若服务已经运行，先检查没有其他活动回合再重启，停止服务会结束在线任务。

```bash
cd ../RoboDojo_AL
bash web/start.sh --background
# 首次启动时也可改用自己的模型
# SGR_WAM_CHECKPOINT="$(realpath ../SGR-WAM/runs/next/full)" bash web/start.sh --background
```

打开 [工作台](http://127.0.0.1:7860/)，选择 RoboDojo、arx_x5、任一任务和 **SGR-WAM · 端到端**。工作台按训练任务、整任务留出和新任务标记。当前分数与执行后预测均指向本行被核验的目标，时间以模型调用计。点击已完成回合的记录可以跳到对应时刻。新增任务的指令可在首次推理时编码，支持加载不代表已经在该任务取得成功。

## 验证代码

```bash
source scripts/env.sh
"$R/dojo/bin/python" -m pytest -q tests
"$R/vla/bin/python" tests/console.py 'http://127.0.0.1:7860/#525a9f3f0be14c50'
cd "$DOJO_ROOT"
"$R/web/bin/python" -m unittest web.test_server web.test_sgr
cd XPolicyLab/policy/SGR_WAM
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_blocks reactive arx_x5 joint 0 0 0 local local
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_blocks reactive arx_x5 joint 0 0 0 local local
```

浏览器测试依赖本地回放。若迁移项目，可将 URL 换成任意一个已完成的 SGR-WAM 视频回合。WebSocket 调试只检查控制协议和图像传输，物理结果以 [评测报告](results.md) 为准。
