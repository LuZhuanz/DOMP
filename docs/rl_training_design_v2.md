# Mahjong GPT 强化学习训练设计 v2（特权 Critic + 高吞吐长期训练）

GRP、采样、PPO 和分级评测已实现，目标 GPU 的性能数据待实测。本设计基于已完成 SFT 预训练的 `base` 模型（12 层 / 768 维，约 1.1 亿参数，默认起点 `out/train/base_all_years_shuffled_stage1/checkpoints/step_340000_model.pt`），面向 **24 GB 显存单卡服务器（以 Tesla P40 为主，原生兼容 RTX 4090）+ 6 核以上 CPU**，目标是进行**高吞吐、长期可持续进化的平均顺位优化**。

与 v1 本地原型设计（[rl_training_design.md](rl_training_design.md)）保持策略权重格式与推理接口完全兼容。

---

## 1. 相对 v1 的核心升级

| 维度 | v1 本地验证版 | v2 大规模长期训练版 |
| --- | --- | --- |
| **硬件与精度** | 单纯按 FP32 小 batch 编写 | 自动识别硬件精度：**P40 (`sm_61`) 强制 FP32**，**4090 (`sm_89`) 自动 BF16 + FlashAttention + TF32**；模型底层升级为 SDPA + RoPE 缓存 |
| **Critic 架构** | 共享骨干 + 单层线性头（易受价值噪声干扰策略表征） | **非对称特权 Critic（Asymmetric Actor-Critic）**：`stop_grad(h_state)` + `OracleEncoder(z_oracle)` + 轻量 ResMLP，零干扰 SFT 骨干、几乎零额外算力、大幅压低牌运方差 |
| **防遗忘正则** | 固定系数 SFT KL 约束 | 冻结 SFT KL 约束（支持自适应 $\beta$）+ **可选混入少量真实天凤牌谱 SFT 辅助交叉熵 Loss** |
| **自博弈样本效率** | 每桌仅 1 座学习，75% 推理算力未产出样本 | **60% 四座纯自博弈（4 座全学习，样本效率 ×4）** + 20% 冻结 SFT + 20% 扩展历史池（PFSP，最多 10 个里程碑版本） |
| **采样与训练吞吐** | 单进程 8 环境、batch=16、每局写/读/删 JSONL、`ppo.py` Python 循环算 loss | **多进程 CPU Env Worker（64~192 并发环境）+ GPU Dynamic Batching（batch=64~128）+ 纯内存轨迹 + 离线大 Batch Reference/Value + Length Bucketing + 全向量化 PPO** |
| **训练周期与评测** | 固定 5 轮 / 6 小时，每轮必跑 800 场重度评测 | **无硬轮次上限（只要持续进步就继续跑）**，分级评测（在线监控 + 轻量快评 + 周期精评 + 独立确认集），优雅中断与原子续训 |

---

## 2. 训练起点、目标与严格边界

1. **SFT 起点与参考策略**：
   - 默认起点固定为 `out/train/base_all_years_shuffled_stage1/checkpoints/step_340000_model.pt`（对应 `model_config.json` 与 `vocab.json`）。
   - 该权重同时用于初始化可训练 Actor 与整个长期训练期间冻结的 SFT Reference（`pi_SFT`）。
2. **优化目标**：
   - 四人赤牌天凤半庄规则（`RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())`，依赖 `riichienv==0.4.10`）。
   - 核心棋力目标为**降低平均顺位**，顺位奖励映射固定为 `[1, 1/3, -1/3, -1]`。
3. **信息边界（零泄露红线）**：
   - **Actor（策略网络）**：在训练采样、PPO 更新与所有评测中，**严格只接收本家手牌与公共可见状态**（与 SFT 及 `PlayerView` 完全一致），严禁接触任何隐藏信息。
   - **Critic（特权价值网络）**：**仅在训练阶段**访问全知特权状态 `z_oracle`（对手暗牌、听牌/向听/待牌、牌山剩余分布等），**严禁输入未来发牌顺序**；推理与评测阶段不加载 Critic，导出的 `model.pt` 保持原纯策略格式，可直接被 `mjgpt-infer` 加载。

---

## 3. 算法设计

### 3.1 奖励主方案：独立 GRP + 局级势函数差分

沿用经过立直麻将验证的 **GRP（Global Reward Predictor）** 方案，并保留 `reward_mode="terminal"` 作为消融对照：

- **网络与标签**：2 层 GRU（`hidden_size=64`），输入截至当前局的 7 维绝对座位开局特征序列 `[grand_kyoku, honba, kyotaku, score0/10000, score1/10000, score2/10000, score3/10000]`，输出 24 种最终顺位排列的交叉熵 logits。
- **GRP 数据集构建优化**：
  - `dataset/`（2018–2024）共有约 127 万场牌谱，而 64 维 GRU 的 GRP 无需全量扫描。
  - 升级 `mjgpt-rl prepare-grp` 支持**按年份均匀抽样（默认 5 万 ~ 10 万场完整半庄）+ 多进程并行解析**，严格排除 `out/val_manifest_70files.txt`，先按整场划分训练/验证集（9:1）再展开前缀。
- **局级差分与终局校正**：
  - 设半庄共 $K$ 局，每局开局 GRP 边缘顺位概率与 `[1, 1/3, -1/3, -1]` 点积得 $U_k$，令 $U_K = R_{\text{actual}}$（引擎真实终局顺位奖励）。
  - 第 $k$ 局奖励 $r_k = U_{k+1} - U_k$，挂在局末前该座位的最后一次决策转移上（跨无决策局自动累积）；半庄总奖励严格满足 $\sum_{k=0}^{K-1} r_k = R_{\text{actual}} - U_0$。
  - **关键性质**：每局开局时，后续剩余 GRP 回报期望 $\mathbb{E}[\sum_{j=k}^{K-1} r_j] = \mathbb{E}[R_{\text{actual}} - U_k] \approx 0$，因此 Critic 只需学习局内手牌/攻防相对开局基准的期望盈亏与跨局实力差，数值分布非常稳定。
- **GAE 设置**：主方案 $\gamma = 1.0, \lambda = 0.95$，仅半庄终局标记 `terminated=True`，局间不重置 bootstrap；仅对 `autonomous=True`（合法动作数 $>1$）的样本做全局优势标准化。

---

### 3.2 非对称特权 Critic（Asymmetric Actor-Critic）

#### 架构设计

```mermaid
flowchart TB
    VIS["可见状态 Tokens (input_ids)"] --> BB["12层 Transformer 骨干 (Actor)"]
    BB --> HS["h_state (768维, <CHOICE>位置)"]
    BB --> HA["h_actions (K×768维)"]
    HS --> SC["Policy Scorer"]
    HA --> SC
    SC --> LOGITS["合法动作 Logits"]

    HS -. "stop_gradient (detach)" .-> CAT["拼接 [h_state.detach(), h_oracle]"]
    ORC["特权特征 z_oracle (288维)"] --> OE["OracleEncoder\nLinear(288→256)+LN+SiLU\nLinear(256→256)+LN+SiLU"]
    OE --> CAT
    CAT --> RM["Value ResMLP\nLinear(1024→512)+LN+SiLU\n+ Residual Block(512)\n+ Zero-Init Linear(512→1)"]
    RM --> VAL["标量价值 V(h_vis, s_oracle)"]
```

**设计理由**：
1. **梯度隔离（`h_state.detach()`）**：避免立直麻将高方差的价值回归梯度冲刷 12 层 SFT 骨干，同时复用骨干对公共牌河、副露、手牌结构的深层语义表示。
2. **算力极省（P40 友好）**：Critic 参数量仅 ~1.6M（不到 Actor 的 1.5%），无需运行第二套 12 层 Transformer；同时在配置中预留 `critic_mode: "detached_privileged" | "shared_head"` 以便做消融对照。
3. **理论无偏**：由于 $V(h_{\text{vis}}, s_{\text{oracle}})$ 同时条件化于当前时刻的可见历史 `h_state` 和隐藏状态 `z_oracle`，且独立于策略当前采样的动作 $a_t \sim \pi(\cdot | h_{\text{vis}})$，在 POMDP 中作为基线不引入策略梯度偏差，却能大幅降低因对手暗听大牌或牌山分布造成的方差。

#### 特权特征 `z_oracle` 规格（共 288 维 `float32`，落盘/内存缓存可用 `float16`）

所有与玩家相关的特征均**按当前行动者的相对座位顺序**排列：`[本家(0), 下家(1), 对家(2), 上家(3)]`，直接通过 `riichienv==0.4.10` 的原生 Rust 属性（`env.hands`、`env.melds`、`env.wall`、`env.dora_indicators`、`HandEvaluator`、`calculate_shanten`）在微秒级提取：

| 分组 | 维度 | 内容与归一化方式 | 作用 |
| --- | --- | --- | --- |
| **1. 三家对手暗牌计数** | `3 × 34 = 102` | 下家/对家/上家暗牌中 34 种牌的枚数 `/ 4.0` | 直接暴露对手手牌结构与危险花色 |
| **2. 三家对手暗牌赤宝牌** | `3 × 3 = 9` | 三家手中是否持有 `5mr / 5pr / 5sr`（0 或 1） | 刻画对手隐藏打点 |
| **3. 四家威胁与进度摘要** | `4 × 8 = 32` | 每家 8 维：`is_tenpai`（0/1）、`shanten / 8.0`（通过 `calculate_shanten(hand)`，传引擎物理牌 ID）、`wait_count / 10.0`（`len(HandEvaluator.get_waits())`）、`riichi_declared`（0/1）、`open_meld_count / 4.0`、`total_dora_count / 8.0`（手牌+副露含赤与表宝牌）、`is_oya`（0/1）、`furiten_or_reach_stage`（0/1） | 快速刻画四家攻防态势与听牌速度 |
| **4. 三家对手待牌掩码** | `3 × 34 = 102` | 若对手 `is_tenpai()`，将其 `HandEvaluator.get_waits()` 对应牌种标为 `1.0`，否则全 `0.0` | **核心去噪信号**：区分“对暗听大牌不幸放铳”与“盲目打生张” |
| **5. 牌山剩余分布（无顺序）** | `34` | 当前 `env.wall` 中 34 种牌的剩余枚数 `/ 4.0`（**严禁编码摸牌先后顺序**） | 反映有效进张与安全牌的真实剩余量，避免过拟合发牌顺序 |
| **6. 局况与 GRP 锚点** | `9` | `grand_kyoku / 12.0`、`honba / 5.0`、`kyotaku / 5.0`、`live_wall_left / 70.0`、四家相对点数 `(score - 25000) / 30000.0`、当前局开局 GRP 预测期望回报 `U_k` | 将 Critic 锚定在当前局的顺位期望基准上 |
| **合计** | **288** | 单条样本 `float16` 仅 **576 字节**（10 万条决策仅 55 MB 内存） | 轻量、无序、高信噪比 |

> **引擎实测**　`riichienv==0.4.10` 的 `calculate_shanten` 接收 0..135 的物理牌 ID 列表。`HandEvaluator.get_waits()` 返回 0..33 的牌种。单测覆盖有副露时 1、4、7、10 张暗牌的单骑听牌。

#### 价值预热阶段
- 正式进入 PPO 前，冻结 `model.policy`，采集一轮完整轨迹（至少 256 场半庄），仅训练特权 Critic（4~6 个 epoch，`lr=1e-3`），同时在日志中记录预热后的 **Value Explained Variance（解释方差）**，确认 Critic 有效拟合后再丢弃预热轨迹、重新采集进入 PPO 第 1 轮。

---

### 3.3 PPO 损失、自适应 KL 与可选 SFT 辅助 Loss

对合法动作切片后的策略分布 $\pi_\theta(\cdot|s)$，记 $\rho = \exp(\log \pi_\theta(a|s) - \log \pi_{\text{old}}(a|s))$：

$$
\begin{aligned}
L_{\text{policy}} &= -\mathbb{E}_{\text{auto}}\Big[\min\big(\rho A,\ \text{clip}(\rho, 1-\epsilon, 1+\epsilon) A\big)\Big] \\
L_{\text{value}} &= \mathbb{E}_{\text{all}}\Big[\big(V_\phi(h_{\text{vis}}, s_{\text{oracle}}) - \hat{R}\big)^2\Big] \\
L_{\text{ref}} &= \mathbb{E}_{\text{auto}}\Big[\text{KL}\big(\pi_\theta(\cdot|s)\ \|\ \pi_{\text{SFT}}(\cdot|s)\big)\Big] \\
L_{\text{SFT-aux}} &= \mathbb{E}_{(s_{\text{real}}, a_{\text{real}}) \sim \mathcal{D}_{\text{tenhou}}}\Big[-\log \pi_\theta(a_{\text{real}} | s_{\text{real}})\Big] \\
L_{\text{total}} &= L_{\text{policy}} + c_v L_{\text{value}} + \beta_{\text{ref}} L_{\text{ref}} - c_H H(\pi_\theta) + \lambda_{\text{sft}} L_{\text{SFT-aux}}
\end{aligned}
$$

其中：
1. **策略与价值解耦更新**：在 `detached_privileged` 模式下，$L_{\text{value}}$ 的梯度仅流向特权 Critic 参数 $\phi$，不污染 Actor 骨干参数 $\theta$；Actor 与 Critic 仍可使用独立学习率（如 `policy_lr = 1e-5`, `critic_lr = 3e-4`）。
2. **精确 `old/current KL` 早停**：每个 PPO epoch 监控 $\text{KL}(\pi_{\text{old}} \| \pi_\theta)$，超过 `target_kl`（默认 `0.015 ~ 0.02`）时提前结束本轮更新，防止单轮步子过大。
3. **可选自适应参考 KL（`adaptive_ref_kl`）**：
   - 初值 $\beta_{\text{ref}} = 0.015$；若某轮结束后平均 $\text{KL}(\pi_\theta \| \pi_{\text{SFT}}) > \text{kl\_high}$（如 `0.20`），按 `1.25×` 温和上调 $\beta_{\text{ref}}$（上限 `0.1`）；若长期过小（`< 0.02`），可温和下调（下限 `0.005`），既给模型足够空间超越 SFT，又防止长训漂移。
4. **可选真实天凤牌谱 SFT 辅助 Loss（`sft_aux`）**：
   - **默认可开关**（`sft_aux.enabled: true/false`，默认 `weight = 0.02 ~ 0.05`，设为 `0` 或 `enabled: false` 即完全关闭）。
   - **数据源与隔离**：直接复用 [MjsonStreamingPolicyDataset](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_training/dataset.py#L206)（跨年份平衡打乱流式读取 `dataset/2018..2024`，或读取预抽取的 `.jsonl.gz` 切片），**强制排除 `out/val_manifest_70files.txt`**，且独立保存流式游标以支持断点续训。
   - `sft_aux.inputs` 支持牌谱目录、单个 `.mjson` 或每行一个牌谱路径的 `.txt` 清单（相对路径以清单所在目录为准），也可使用带 `source_file` 的 `.jsonl[.gz]` 切片。启用辅助损失时，`prepare --probe-games` 的第一次更新就执行辅助反向传播。探针成功后，原始牌谱的有序文件列表保存在运行目录的 `sft_aux_files.txt`，启动及续训直接读取该快照。
   - **计算方式**：每个 PPO minibatch 步同步采一小批真实天凤样本（`batch_size = 8~16`，走独立的 `microbatch` 反向传播累积梯度），避免把真实牌谱和自博弈样本混在同一个 padding tensor 里。日志中单独追踪 `sft_aux_loss` 与 `sft_aux_top1_acc`。

---

### 3.4 四座自博弈与扩展对手池（PFSP）

为了在长期训练中同时最大化吞吐与棋力上限，按对局组分配桌型：

| 桌型 | 默认占比 | 座位配置 | 采集训练样本的座位 | 作用 |
| --- | --- | --- | --- | --- |
| **`selfplay_4seat`** | **60%** | 4 座均为当前冻结 Learner（`temperature=1.0`） | **全部 4 个座位（4× 样本产出）** | 吞吐最大化；同桌四家优势零和抵消牌运噪声；推动军备竞赛 |
| **`vs_sft`** | **20%** | 2 座 Learner（采样）对阵 2 座冻结 `step_340000`（argmax，每个牌山轮换两组对家座位，四场使用两个牌山）或 1v3 | 所有 Learner 座位 | 锚定人类高水平打法，防止自博弈偏科 |
| **`vs_history`** | **20%** | 2 座 Learner（采样）对阵 2 座历史池对手（argmax）或 1v3 | 所有 Learner 座位 | 防止策略循环克制与灾难性遗忘 |

- **扩展历史池（最多 10 个版本）**：
  - 历史池仅保存纯策略权重（`model.pt` + config + vocab，每份约 440 MB，10 份仅 4.4 GB）。
  - 每次开发评测刷新最优成绩，或每隔固定轮次（如每 10 轮）且未退化时，将当前策略加入历史池；满员后保留早期/中期/近期代表版本，避免池子退化为只剩最近几轮。
  - 每批并发环境中的新对局组共用一次 PFSP 抽样。跨批的换座组沿用原对手，因此一批最多加载两个历史版本。
  - **PFSP 采样权重**：记录当前 learner 对池中各历史版本的近期平均顺位，对表现更强（让当前 learner 顺位更差）的历史版本分配更高采样概率（如 $w_i \propto \max(0.1,\ \bar{r}_i - 1.5)^2$）。

---

## 4. 大规模性能优化架构（P40 主力 + 4090 兼容）

### 4.1 整体流水线

```mermaid
flowchart LR
    subgraph CPU["CPU 多进程采样池 (4~6 Workers × 16~32 Envs)"]
        ENV["RiichiEnv + PlayerView\n+ OracleExtractor\n(纯内存, 零逐局JSONL写盘)"]
    end
    subgraph GPU["24GB GPU (P40: FP32 / 4090: BF16+FlashAttn)"]
        SRV["中心化推理服务\n按模型聚合 Dynamic Batch\n(batch=64~128)"]
        OFF["离线大 Batch 预处理\nLength-Bucketed\nref_logp + old_value"]
        UPD["全向量化 PPO + SFT-Aux\nLength-Bucketed Microbatch"]
    end
    ENV -- "紧凑 token_ids" --> SRV
    SRV -- "动作 + old_logp" --> ENV
    ENV -- "内存 Episode 分片\n(含 z_oracle fp16)" --> OFF
    OFF -- "完整带 GAE 轨迹" --> UPD
    UPD -- "新策略权重" --> SRV
```

### 4.2 关键性能改造清单

#### 1. 硬件自适应精度与模型算子优化（[src/mjgpt_training/model.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_training/model.py)）
- **P40 / 4090 精度策略**：
  - 配置项 `precision: "auto" | "fp32" | "bf16"`。
  - `auto` 逻辑：检测 `torch.cuda.get_device_capability(device)`：
    - `major >= 8`（RTX 3090 / 4090 / A10 / L4 等）：启用 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` + `torch.backends.cuda.matmul.allow_tf32 = True` + FlashAttention SDPA；
    - `major < 8`（**Tesla P40 `sm_61`**）：**严格保持 `FP32`**（P40 无 FP16/BF16 Tensor Core，开启半精度会严重降速）。
  - 注意：`log_softmax`、KL、ratio、GAE 及 Critic 标量回归始终在 `float32` 下完成，保证数值稳定与 behavior log-prob 一致。
- **Attention & RoPE 加速**：
  - 将手写 `q @ k.T` + `tril` 分配 + 两次 `masked_fill` 替换为 `F.scaled_dot_product_attention`（同时传入因果+padding 掩码或无 padding 时的 `is_causal=True`）；
  - 在 `RotaryEmbedding` 中预缓存至 `max_position_embeddings=512` 的 `cos/sin` 缓冲，消除每次前向 12 层重复计算；
  - 保持所有参数名称与 `step_340000_model.pt` 完全一致，并通过回归测试验证 FP32 下 logits 与旧实现误差 `< 1e-5`。

#### 2. 彻底去除训练采样中的磁盘 I/O 与文本冗余
- 训练采样不再复用会写 `decisions.jsonl` / `events.mjai.jsonl` / `result.json` 并调用 `GameViewer` 的评测 runner；
- 新增轻量内存驱动 `play_training_game(...)`：
  - 全程不拼接调试用长 `candidates` 字典文本、不落盘 JSONL、不每组覆盖重写 `rollout.pt`；
  - 直接在内存中记录紧凑的 `input_ids (int16)`、`choice_pos (int16)`、`action_pos (int16)`、`z_oracle (float16)`、`action (int16)`、`old_log_probs (float32)`；
  - 仅对每轮随机抽样的 `keep_replays`（如 4~8 场）单独落盘完整回放用于人工复盘和 GRP 诊断。

#### 3. 多进程 CPU 并发采样 + 中心化 GPU Dynamic Batching
- 针对 6 核以上 CPU：默认启动 `env_workers = 4`（或 6，留 2 核给主进程和 GPU 调度），每个 Worker 内部轮询驱动 `envs_per_worker = 16~24` 个 `RiichiEnv`，总并发 **64~144 场半庄**。
- Worker 通过 `multiprocessing.Queue` / 共享内存把待推理的紧凑 `input_ids` 发给主进程 GPU 推理器；主进程按 `(model_tag)` 动态聚合到 `inference_batch = 64~128`（或等待超时 `2~5 ms`）后批量执行一次前向并返回采样动作与 `old_log_probs`。
- **编码侧优化（[adapter.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_inference/adapter.py)）**：对未变化的河牌条目缓存 token ID 片段，避免每步重复拼接整段文本并跑全量分词。

#### 4. 离线大 Batch 计算 `reference_log_probs` 与 `old_value` + Length Bucketing
- 采样阶段 GPU 仅常驻当前推理模型（纯自博弈桌只驻留 1 份 Actor，显存极低）。
- 一轮轨迹收齐后，按 `len(input_ids)` 排序分桶（同桶内序列长度相近，减少 ~25%~40% 无效 padding 计算）：
  1. 用当前 Actor + 特权 Critic 跑一次大 batch（`batch=128`）前向，得到 `old_value`（确保与更新前完全一致）；
  2. 将冻结 `reference` 移入 GPU，跑一次大 batch（`batch=128~256`）前向得到 `reference_log_probs`，随即移回 CPU。

#### 5. 全向量化 Length-Bucketed PPO 更新
- 重写 [src/mjgpt_rl/ppo.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/ppo.py#L32-L55) 的 `losses()`，完全消除 Python 样本级 `for` 循环：
  - 将 `old_log_probs`、`reference_log_probs` 按 `max_actions` pad 为 `(B, A)` 张量，结合 `action_mask` 与 `autonomous_mask` 一次张量运算求完 `log_softmax`、PPO clip loss、精确 `KL(pi_old || pi_cur)`、`KL(pi_cur || pi_sft)`、熵和 Critic MSE；
  - minibatch 内部按序列长度分桶构建 microbatch，在 24 GB 显存上将 `microbatch_size` 提升至 **16（P40 FP32）** 或 **32（4090 BF16）**，`minibatch_size = 128~256`。

#### 6. 24 GB 显存与吞吐量预估（110M `base` 模型）

| 阶段 / 指标 | Tesla P40 (24 GB, FP32) | RTX 4090 (24 GB, BF16+FlashAttn) |
| --- | --- | --- |
| 采样阶段峰值显存（`batch=96~128`） | ~4–6 GB | ~3–4 GB |
| PPO 更新峰值显存（Actor + 特权 Critic + AdamW + 激活） | ~10–13 GB (`microbatch=16`) | ~7–10 GB (`microbatch=32`) |
| 综合采样速度（含 60% 4 座自博弈） | ~500–800 半庄/小时<br>（~15 万–25 万 learner 决策/小时） | ~3,500–6,000+ 半庄/小时<br>（~100 万–180 万 learner 决策/小时） |
| 建议单轮采集规模 | 256–512 半庄（约 10 万–20 万决策） | 512–1024 半庄（约 20 万–40 万决策） |
| 单轮端到端耗时（采样 + 离线预处理 + PPO） | ~45–90 分钟 / 轮 | ~10–20 分钟 / 轮 |

---

## 5. 分级评测、长期监控与停止机制

为避免 P40 上评测时间反超训练时间（v1 每轮 800 场精评在 P40 上需 ~45–60 分钟），采用四级评测体系，且所有评测同样复用多进程大 Batch 推理加速：

1. **L0 在线训练监控（每轮，零额外耗时）**：
   - 直接统计本轮训练对局中 `vs_sft` 与 `vs_history` 桌的均顺、一位率、四位率、和牌率、放铳率、立直率；
   - 记录 `old_current_kl`、`ref_kl`、`entropy`、`clip_fraction`、`critic_explained_variance`、`sft_aux_loss`、`sft_aux_top1_acc` 与采样/训练吞吐。
2. **L1 轻量开发快评（每 3~5 轮）**：
   - 固定 30 个开发种子（`2000000..2000029`）× 4 座轮换，分别对阵 `heuristic` 和冻结 `step_340000`（合计 240 场），argmax 执行；
   - 用于高频跟踪进步曲线，快评显著刷新最佳时自动触发 L2 精评，复用当轮快评的 240 场结果，只补余下 560 场。快评与定期精评同轮时，直接从精评结果中提取快评种子。
3. **L2 完整开发精评（每 10~15 轮，或 L1 刷新最佳时）**：
   - 完整 100 个开发种子（`2000000..2000099`）× 4 座轮换 × 2 对手（合计 800 场），计算按种子簇配对的 2000 次 bootstrap 95% 置信区间；
   - 依据精评主指标更新 `best` 指针并归档进历史池。
4. **L3 独立最终确认集（阶段性定版时单次运行）**：
   - 独立 200 个确认种子（`3000000..3000199`，合计 1600 场），严格一次性验证，防止对开发集过拟合。

**长期运行与停止控制**：
- `max_rounds: null`、`wall_seconds: null`（无限期持续训练，只要持续进步就继续跑）；
- 捕获 `SIGTERM` / `SIGINT` 优雅退出：当前轮次未提交时干净退出，下次 `--resume` 从上一个完整提交边界无缝接续；
- **安全早停**：出现 NaN/Inf、非法动作、行为概率重算超容差立即停机保存现场；连续 3 次 L2 精评均较 `step_340000` 基准退化 ≥ 0.10 顺位时自动暂停并输出诊断报告；
- **里程碑归档**：每 10 轮在 `milestones/` 下保存一份仅含纯策略权重的轻量目录（440 MB/份），方便长训结束后运行多代模型循环赛绘制 Elo 成长曲线。

---

## 6. 建议默认配置（`configs/rl.v2.server.example.json` 规范）

```json
{
  "sft_run": "/path/to/out/train/base_all_years_shuffled_stage1",
  "sft_step": 340000,
  "grp_checkpoint": "/path/to/out/rl/grp-model/best.pt",
  "output_dir": "/path/to/out/rl/v2_base_340k_privileged",
  "reward_mode": "grp",
  "device": "cuda",
  "precision": "auto",
  "seed": 43,
  "max_rounds": null,
  "wall_seconds": null,
  "gamma": 1.0,
  "gae_lambda": 0.95,
  "critic": {
    "mode": "detached_privileged",
    "oracle_dim": 288,
    "oracle_hidden": 256,
    "mlp_hidden": 512,
    "warmup_epochs": 5,
    "warmup_lr": 0.001,
    "warmup_min_games": 256
  },
  "opponents": {
    "selfplay_4seat_ratio": 0.6,
    "sft_ratio": 0.2,
    "history_ratio": 0.2,
    "non_selfplay_learner_seats": 2,
    "history_pool_size": 10,
    "pfsp_power": 2.0
  },
  "collection": {
    "min_games": 256,
    "min_decisions": 100000,
    "max_games": 1024,
    "env_workers": 4,
    "envs_per_worker": 20,
    "inference_batch": 96,
    "offline_batch": 128,
    "keep_replays": 8
  },
  "ppo": {
    "epochs": 2,
    "minibatch_size": 128,
    "microbatch_size": 16,
    "policy_lr": 0.00001,
    "critic_lr": 0.0003,
    "weight_decay": 0.01,
    "clip_epsilon": 0.2,
    "value_weight": 0.5,
    "reference_weight": 0.015,
    "adaptive_ref_kl": true,
    "ref_kl_low": 0.02,
    "ref_kl_high": 0.20,
    "entropy_weight": 0.003,
    "max_grad_norm": 1.0,
    "target_kl": 0.02
  },
  "sft_aux": {
    "enabled": true,
    "inputs": ["dataset/2018", "dataset/2019", "dataset/2020", "dataset/2021", "dataset/2022", "dataset/2023", "dataset/2024"],
    "exclude_manifest": "out/val_manifest_70files.txt",
    "weight": 0.03,
    "batch_size": 8,
    "every_optimizer_steps": 2,
    "shuffle_buffer_size": 2048
  },
  "evaluation": {
    "fast_every_rounds": 4,
    "fast_seed_count": 30,
    "full_every_rounds": 12,
    "full_seed_count": 100,
    "milestone_every_rounds": 10,
    "development_seed_start": 2000000,
    "confirmation_seed_start": 3000000,
    "confirmation_seed_count": 200
  }
}
```

> 在 **RTX 4090** 上运行时，只需保持 `precision: "auto"`，并可将 `collection.min_games` 提高到 `512`、`min_decisions` 提高到 `200000`、`microbatch_size` 提高到 `32`、`inference_batch` 提高到 `128`。

---

## 7. 模块改造清单

| 模块 | 改造内容 |
| --- | --- |
| [src/mjgpt_training/model.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_training/model.py) | `CausalSelfAttention` 升级为 SDPA；缓存 RoPE `cos/sin`；兼容 `bf16` autocast 与原 FP32 权重 |
| `src/mjgpt_rl/oracle.py`（新增） | 基于 `riichienv==0.4.10` 的 `env` 对象实时提取 288 维相对座位特权特征 `z_oracle`（严格不含发牌顺序） |
| [src/mjgpt_rl/model.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/model.py) | 扩展 `MahjongActorCritic` 支持 `detached_privileged` 特权 Critic 与 `precision` 解析工具 |
| `src/mjgpt_rl/fast_collector.py`（新增） | 多进程 CPU Env Worker + 主进程 GPU Dynamic Batching + 4 座自博弈 + 纯内存轨迹 + 离线大 Batch `ref_logp`/`old_value` 计算 |
| [src/mjgpt_rl/ppo.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/ppo.py) | 全张量向量化 `losses()` + Length Bucketing + 自适应 KL + 可选真实天凤牌谱 `sft_aux` 梯度累积 |
| [src/mjgpt_rl/grp_data.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/grp_data.py) | `prepare-grp` 增加 `--sample-games` 按年份均衡抽样与 `--workers` 多进程解析 |
| [src/mjgpt_rl/train.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/train.py) & [checkpoint.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/checkpoint.py) | 支持无限轮次、SIGTERM 优雅中断、扩展 PFSP 历史池、分级评测调度、特权 Critic 与 `sft_aux` 游标断点续训 |
| [src/mjgpt_rl/evaluate.py](file:///home/ww_xuerz/archive/GPT-maj/src/mjgpt_rl/evaluate.py) | 评测引擎复用多进程大 Batch 推理加速，支持 L1 快评 / L2 精评 / L3 确认集 |
| `tests/test_rl_v2.py`（新增） | 覆盖 SDPA 数值一致性、特权特征零泄露（改暗牌 Actor 不变 / Critic 响应）、`h_state.detach()` 梯度隔离、4 座采样、向量化 PPO、SFT-aux 与断点续训一致性 |

---

## 8. 分阶段实施与验收计划

1. **阶段 A：GRP 训练（可立即独立推进）**
   - 给 `prepare-grp` 补上多进程抽样，从 `dataset/` 按年份均衡抽取 5 万~10 万场完整牌谱（排除 `out/val_manifest_70files.txt`）训练并验证 GRP 模型，检查验证集 NLL、Brier 分数和期望顺位 MAE。
2. **阶段 B：底层算子与特权 Critic**
   - 完成 `model.py` SDPA + RoPE 缓存 + `precision=auto`；实现 `oracle.py` 与 `detached_privileged` Critic；跑通零泄露和梯度隔离单测。
3. **阶段 C：高吞吐多进程采样 + 向量化 PPO + SFT-Aux**
   - 完成纯内存多进程采样器（4 座自博弈 + PFSP 对手池）、离线大 Batch `ref_logp`/`old_value`、全向量化 Length-Bucketed PPO 和 `sft_aux` 开关；跑通小模型端到端中断续训一致性测试。
4. **阶段 D：服务器 Benchmark 与正式长期训练**
   - 在目标 24 GB 服务器（P40 / 4090）上用 `step_340000` 跑一次 `prepare --probe-games` 性能压测，实测峰值显存、采样速度、PPO 步速与 Critic 解释方差；
   - 确认参数无误后启动正式长期 RL 训练，持续监控 L0/L1/L2 曲线与里程碑 Elo。

## 9. 运行入口

从仓库根目录运行。服务器样例指向第 340000 步的 SFT 权重和 5 万场训练流程生成的 GRP 权重。[服务器配置](../configs/rl.v2.server.example.json)

```bash
mjgpt-rl prepare-grp --dataset dataset --sample-games 50000 --workers 6 --output-dir out/rl/grp-data-50k
mjgpt-rl train-grp --data-dir out/rl/grp-data-50k --output-dir out/rl/grp-model-50k --batch-size 512
mjgpt-rl prepare --config configs/rl.v2.server.example.json --probe-games 80
mjgpt-rl train --config configs/rl.v2.server.example.json
```

探针在内存副本上执行 PPO 更新，`prepare.json` 记录实际精度、采样速度、行为概率重算误差、更新速度、解释方差及 CUDA 峰值显存。按当前配置启动或续训时使用同一输出目录。恢复命令为 `mjgpt-rl train --config configs/rl.v2.server.example.json --resume`。

生产训练运行目录的 `train.log.jsonl` 记录逐轮指标，`pointers.json` 提供完整检查点的 `latest` 和 `best` 路径。阶段性定版时可运行 `mjgpt-rl eval --confirmation --config configs/rl.v2.server.example.json --checkpoint <best目录> --output-dir <确认集输出目录>`。
