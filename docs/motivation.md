# Semantic-Guarded Reactive WAM: Motivation & Method Plan

> **现行实现**见[端到端架构](architecture.md)和[训练协议](e2e.md)。保留动作后果核验、Dense Reset、恢复动作监督和滚动去噪，参数预算调整为约 60.29 亿。模型学习未来四个时间段内的视觉效果和可执行意图，不要求研究者为每个任务手写阶段表。下文的轻量预算与离散子目标指针属于最初设想。

> 本文保留最初的研究设想和参数预算。独立模型扩展到 [228M](rt50.md)。后续用三视角 FastWAM 区分两个问题，一是模型能否看出动作没有产生预期效果，二是此时重试能否提高任务成功率。后者还需要测量原本会成功却被打断的回合。参见[模型架构](architecture.md)、[接触反馈实验](feedback.md)和[同场回放](http://127.0.0.1:7860/sgr#feedback)。

## 1. Motivation（研究动机）

### 1.1 核心痛点：训练期间状态跟随（Training-time State Following）
在对现有世界动作模型（WAM）与视觉-语言-动作模型（VLA）的大量推理结果进行观察后，我们发现一个普遍且致命的失效模式——**训练期间状态跟随**。

以典型的精细操作任务“夹起硬币并放入存钱罐”为例：当机器人执行完“夹起”动作但实际上并未成功抓住硬币（发生空抓或滑落）时，现有模型往往不会重新尝试抓取，而是机械地继续执行后续的“抬起并放入存钱罐”的模板式动作流。

### 1.2 根因分析
从当前 WAM/VLA 的标准训练与推理范式来看：
$$a_t = \pi_\theta(V_t, I, s_t, \text{Cache}_{<t})$$
该范式本质上是一套**“纯正样本、成功轨迹模仿范式”**，导致了三个深层次问题：

1. **因果混淆与快捷方式学习（Causal Confusion & Shortcut Learning）：**
   如果将 $(V_t, I, s_t, \text{Cache}_{<t})$ 整体视为状态输入，在纯成功轨迹中，本体状态 $s_t$ 和历史上下文 $\text{Cache}_{<t}$ 与后续动作具有极强的时序自相关性。模型为了最小化行为克隆损失，会倾向于走捷径——盲目跟随本体姿态与历史轨迹的惯性，而非根据当前视觉反馈做决策。
2. **关键视觉 Token 淹没（Token Dilution）：**
   决定任务是否推进的关键物理事件（例如“硬币是否稳固在夹爪内”）在当前帧视觉输入 $V_t$ 中可能仅占极少数几个 Patch Tokens，极易在全局特征聚合过程中被海量背景与本体状态信息淹没。
3. **缺少语义对齐（Lack of Semantic Alignment）：**
   现有世界模型将重点放在预测**“执行当前动作会触发什么视觉后果（像素/特征级预测）”**，而忽略了**“执行当前动作是否触发了预期的语义后果（语义级状态跃迁）”**。模型不知道“夹爪闭合且抬起”这一动作在语义上必须伴随着 `Grasped = True` 才能进入下一阶段。

### 1.3 核心洞察与借鉴思路
为了以轻量化方式根治“训练期间状态跟随”，我们融合以下三个方向的核心思想：
* **语义级目标对齐与可达性判断（借鉴 [INTACT / arXiv:2607.26056](https://arxiv.org/abs/2607.26056)）：** 显式设定语义层面的子目标（Semantic-level Goal），在潜空间中对齐动作与语义状态跃迁，判断当前语义目的是否达成以及后续动作是否可达。
* **高实时性与动态纠偏（借鉴 REACT）：** 通过滚动去噪（Rolling Denoising）与双解耦（Dual Decoupling）机制，打破长 Action Chunk 的开环惯性，一旦检测到错误状态跟随，能够在毫秒级控制周期内实时重塑后续轨迹。
* **密集重置与边界探索（借鉴 OmniReset / SGS / AlphaNIST）：** 通过 Dense Reset 策略丰富训练过程中的关键阶段重置状态，并引入反事实（Counterfactual）失败恢复样本，打破纯正样本的数据分布偏差。

---

## 2. Method Plan（初步方法规划）

### 2.1 总体架构：轻量化双流解耦设计
为了兼顾推理实时性与训练成本，我们提出 **Semantic-Guarded Reactive WAM**。架构冻结庞大的基座 VLM/WAM 主干，仅训练轻量级核心模块（总可训练参数控制在 **20M–50M** 级别），实现**“慢流文本缓存 + 快流语义核验 + 滚动去噪执行”**的闭环控制：

| 模块层级 | 核心组件 | 运行频率 / 缓存策略 | 解决的核心问题 |
| :--- | :--- | :--- | :--- |
| **慢流语义锚点** | Frozen Base VLM + **Instruction KV-Cache** | **任务级缓存**（仅首帧计算） | 消除重复文本编码开销，提供全局语义子目标原型 |
| **轻量语义瓶颈** | **Goal-Conditioned Semantic Bottleneck** | **高频**（每帧运行） | 以子目标为 Query 聚焦关键视觉 Token，防止小目标被淹没 |
| **同构意图与门控** | **Isomorphic Intent Head + Semantic Gate** | **高频**（每帧运行） | 核验语义后果是否达成，阻断未达标时的错误状态跃迁 |
| **滚动动作专家** | **Rolling Denoising DiT / MLP** | **高频异步**（单步 Euler 更新） | 消除开环惯性，检测到失败后实时在 Buffer 内掰回动作 |

---

### 2.2 核心模块设计

#### 1. 文本 Instruction 缓存基模 Cache（Slow Stream）
* **静态指令持久化：** 在任务初始化（$t=0$）时，利用冻结基座模型一次性将自然语言指令 $I$ 编码为持久化的 **Instruction KV-Cache** $(K_I, V_I)$，并分解/提取出有序的语义子目标原型序列 $G = \{g_1, g_2, \dots, g_M\}$（例如：$g_1$ 接近硬币，$g_2$ 硬币稳固在夹爪内，$g_3$ 硬币投入存钱罐）。
* **切断历史状态惯性：** 在推理阶段，**不再维护长时序的历史动作与本体状态 KV-Cache**，仅保留静态的 Instruction Cache 与极短窗口（1–2 帧）的视觉特征，从架构上斩断“历史轨迹惯性”。

#### 2. 目标导向的轻量视觉语义瓶颈（Semantic Bottleneck）
* 在视觉编码器后接入一个轻量级的 2 层 Cross-Attention 模块。
* 将当前激活的语义子目标 $g_k$（结合 Instruction Cache）作为 **Query**，当前帧视觉 Patch 特征 $V_t$ 作为 **Key/Value**，提取高度压缩的语义对齐特征 $z_t^{\text{sem}}$。
* 这种设计迫使模型带着“当前子目标是否达成”的明确问题去检索图像局部区域（如夹爪与硬币的接触区），彻底解决关键 Token 被稀释的问题。

#### 3. 同构意图对齐与语义门控（Isomorphic Intent & Semantic Gate）
* **同构意图-动作算子：** 借鉴 INTACT，将局部单步转移 $(z_t^{\text{sem}}, z_{t+1}^{\text{sem}})$ 与当前子目标意图 $(z_t^{\text{sem}}, \text{sg}(g_k))$ 通过共享算子映射到动作潜空间，利用非对称梯度（对 $g_k$ 使用 stop-gradient）迫使视觉语义特征 $z_t^{\text{sem}}$ 与机器人的可控动作自由度严格对齐。
* **语义达成门控（Semantic Progress Gate）：** 引入轻量 MLP 输出标量概率：
  $$p_t = \sigma(\text{MLP}(z_t^{\text{sem}}, g_k)) \in [0, 1]$$
  * 仅当 $p_t > \tau$ 时，子目标指针才允许从 $g_k$ 推进至 $g_{k+1}$。
  * 若夹爪已完成闭合抬起动作，但视觉语义判定 $p_t < \tau$（空抓/滑落），指针**强行锁定在 $g_k$**，从机制上阻断后续的“放入存钱罐”动作流。

#### 4. 滚动去噪与双解耦执行（Rolling Denoising & Dual Decoupling）
* **Rolling Denoising Buffer：** 借鉴 REACT，将长度为 $H$ 的 Action Chunk 划分为 $K$ 个处于阶梯状噪声层级（$t_1 < t_2 < \dots < t_K$）的子块。
* **单步实时纠偏：** 每个控制周期仅利用最新的 $(z_t^{\text{sem}}, g_k, s_t)$ 与常驻的 Instruction Cache 对 Buffer 执行一次单步 Euler 去噪，下发最前端最干净的动作块，并在 Buffer 尾部补入新噪声。
* **异步解耦：** 图像采集、语义瓶颈编码、滚动去噪与底层控制异步运行。一旦语义门控检测到抓空并锁定 $g_k$，Buffer 中尚未执行的后续动作块会在极短时间内被实时重塑为“张开夹爪并重新下探抓取”。

---

### 2.3 训练策略：打破纯正样本跟随

#### 1. 基于阶段边界的 Dense Reset 与反事实数据构造
借鉴 OmniReset 的密集重置思路，在仿真环境或真机微调中重点扩充关键接触阶段（Contact-rich phase）的数据覆盖：
* **关键瓶颈密集重置：** 在子目标切换边界（如夹爪刚接触硬币、刚夹起但未稳定）高频执行 Reset 并 rollout，大幅提高关键决策点在训练 Batch 中的权重。
* **反事实失败恢复对（Counterfactual Failure-Recovery Pairs）：** 构造本体状态 $s_t$ 高度一致、但视觉语义相反的对比样本：
  * **正样本：** 夹爪闭合抬起 + 视觉存在硬币 $\rightarrow$ 门控标签 $y_{\text{gate}}=1$，目标推进至 $g_{k+1}$。
  * **负样本（空抓/滑落）：** 夹爪闭合抬起 + 视觉无硬币 $\rightarrow$ 门控标签 $y_{\text{gate}}=0$，目标锁定 $g_k$，动作标签为“中止抬升、张开夹爪并重新对齐”。

#### 2. 联合损失函数
整体训练采用端到端联合优化，总损失函数定义为：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{staircase-FM}} + \lambda_1 \mathcal{L}_{\text{iso-intent}} + \lambda_2 \mathcal{L}_{\text{sem-gate}}$$
* $\mathcal{L}_{\text{staircase-FM}}$：阶梯流匹配损失（Matched Staircase Flow Matching），在单次前向中对不同噪声层级的 $K$ 个动作块同步监督，消除训练与滚动推理的分布偏移。
* $\mathcal{L}_{\text{iso-intent}}$：同构意图对齐损失，确保 $z_t^{\text{sem}}$ 具备动作可读性（Action-readable）。
* $\mathcal{L}_{\text{sem-gate}}$：语义门控的二元交叉熵损失，利用 Dense Reset 的阶段状态标签或离线 VLM 自动打标进行监督。

#### 3. 防快捷方式正则化（Proprioception Dropout）
在训练阶段，以 $30\%\text{–}50\%$ 的概率对本体状态 $s_t$ 施加随机高斯噪声或直接 Mask 掉关节历史信息，**强行切断模型对本体状态的过度依赖**，逼迫策略网络从 $z_t^{\text{sem}}$（视觉语义）中寻找行动依据。

---

## 3. 初步实验与验证路线（Roadmap）

1. **基准任务构建：** 选取典型的细粒度、易发生“状态跟随”的接触式操作任务（如：夹硬币入存钱罐、插拔细小插头、叠放薄片物体）。
2. **核心评测指标：**
   * **常规任务成功率（Success Rate）**
   * **人为干扰/空抓恢复率（Failure Recovery Rate）：** 在抓取瞬间人为移除或碰掉目标，统计模型中止错误后续动作并成功重试的比例。
   * **闭环响应延迟（Control Latency）：** 验证 Instruction KV-Cache + 滚动去噪的实时性优势。
3. **关键消融实验（Ablation Study）：**
   * 对比有无 **Semantic Bottleneck & Gate** 对“空手执行后续动作”现象的抑制效果。
   * 对比 **Rolling Denoising** 与传统 **Action Chunking** 在突发滑落时的纠偏速度。
   * 验证 **Dense Reset + Proprioception Dropout** 对打破因果混淆的贡献度。
