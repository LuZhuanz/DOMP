# 本地 GRP / PPO 系统

本轮代码只在本地构建，未连接、同步或修改计算服务器，也未启动正式 GRP / RL 训练。小模型优化器更新仅发生在临时目录中的工程测试。

## 已实现的链路

- `mjgpt_rl.grp`：独立 GRU 奖励预测器，7 维公共开局特征、24 种最终顺位排列、顺位边缘概率与最终真实顺位差分校正。
- `grp_data`：完整牌谱提取、固定整场训练/验证划分、既有验证文件排除、有限缓冲前缀打乱、交叉熵训练、NLL / 准确率 / Brier / 期望顺位误差。历史座位先归一为起始东南西北；无法确定最终结算的牌谱进入拒绝清单。
- `model`：原策略参数格式保持兼容，单次骨干前向输出动作分数与零初始化价值头；更新关闭 dropout，保留 autograd。
- `collector`：多个环境共享推理入口，按模型和参考策略聚合 batch，学习座位独立随机流，按四座完整半庄收集，固定对手池和版本。复用推理模块同一引擎推进器，立直联合动作只记录一次。
- `trajectory` / `ppo`：局末差分、无学习决策局的奖励累积、完整半庄 GAE、强制动作价值学习、合法候选上的 PPO / KL / 熵、microbatch 按有效样本总数归一化、梯度裁剪和 KL 停止。
- `train`：冻结策略价值预热，重新采样后 PPO；SFT / 历史 / 当前策略对手池；开发评测、best 晋级、回退诊断、总时间与采样预算。
- `checkpoint`：完整 generation 原子提交，latest/best 一次指针事务，恢复 optimizer / RNG / 轮次，清理未提交轮次，策略权重可被原推理模块直接读取。
- `evaluate` / `report`：两个固定对手、四座轮换、按种子簇配对 bootstrap、最终确认入口；离线训练曲线、局级顺位预测和差分奖励、既有牌桌回放。

## 依赖与本地验证边界

当前本地 Python 环境可以运行 Torch CPU。缺少 `riichienv==0.4.10`；安装请求受当前网络沙箱限制，因此真实引擎的完整半庄集成测试尚未执行。相关测试已加入 `tests/test_rl.py`，依赖可用时会运行。

已执行的验证包括 GRP 小样本训练与导出、策略前向一致、概率重算、批量调度与独立随机流、PPO 梯度和强制动作掩码、价值预热、断点恢复参数逐项一致，以及模拟采集/评测下完整控制器的中断续跑。模拟环境用于验证控制流程，不作为真实麻将对战或棋力证据。

`prepare` 的普通模式只检查模型并报告依赖；没有通过真实半庄探测时，`ready=false`，不能据此启动 PPO。正式的吞吐、实际 GPU 峰值显存和棋力提升尚未验证。

## 命令

所有命令均可以通过 `PYTHONPATH=src .venv/bin/python -m mjgpt_rl ...` 调用；安装项目后也可使用 `mjgpt-rl`。命令相互独立，不会自动接续训练。

### 1. 提取 GRP 数据，不更新参数

清单每行一个本地 `.mjson` 路径，支持明文或 gzip。路径建议使用绝对路径。

```bash
PYTHONPATH=src .venv/bin/python -m mjgpt_rl prepare-grp \
  --manifest /local/data/files.txt \
  --exclude /local/sft/validation_files.txt \
  --output-dir out/rl/grp-data
```

先查看 `prepare.json` 的有效场数与拒绝原因，再决定是否训练。不会默默用不完整牌谱推断顺位；若最后供托分配无法重建，需要提供带明确终局结算的源数据。

### 2. 明确启动独立 GRP 训练（本轮未执行正式训练）

```bash
PYTHONPATH=src .venv/bin/python -m mjgpt_rl train-grp \
  --data-dir out/rl/grp-data --output-dir out/rl/grp-model \
  --epochs 5 --device cpu
```

输出 `best.pt`、`latest.pt` 和训练/验证日志。GRP 首版训练按完整 epoch 保存模型和 optimizer，用新目录启动；目前不提供 GRP 训练中途的逐样本续训入口。PPO 的轮次恢复是独立实现。

### 3. 准备 PPO，不更新参数

复制并填写 [配置样例](../configs/rl.local.example.json)。`sft_step=null` 读取监督目录最终模型；指定整数读取 `checkpoints/step_N_*`。GRP 主方案必须提供已训练的 GRP；终局对照设置 `reward_mode=terminal`、`grp_checkpoint=null`，可选择 `gae_lambda=1`。

```bash
PYTHONPATH=src .venv/bin/python -m mjgpt_rl prepare \
  --config configs/rl.local.json
```

依赖就绪后，在本地执行完整四座探测，才可能产生 `ready=true`：

```bash
PYTHONPATH=src .venv/bin/python -m mjgpt_rl prepare \
  --config configs/rl.local.json --probe-games 4
```

只有模型配置、真实概率一致性、引擎和磁盘检查通过才标记 ready。配置变更后重新 prepare。探测无 optimizer 更新，但会运行真实对局并写本地回放。

### 4. 正式 PPO 与恢复（需要用户另行同意后执行）

```bash
PYTHONPATH=src .venv/bin/python -m mjgpt_rl train --config configs/rl.local.json
PYTHONPATH=src .venv/bin/python -m mjgpt_rl train --config configs/rl.local.json --resume
```

首次启动建立 SFT 开发基准；价值预热后丢弃旧轨迹，再开始 PPO。配置与已准备/提交版本必须一致。中断轮次不提交，恢复从完整 generation 重采样。不安装后台服务、定时任务或监督训练结束后的自动续接任务。

`pointers.json` 指向 latest 和 best 的实际 checkpoint 目录；这些目录包含原格式 `model.pt`、`model_config.json`、`vocab.json`，可直接用于原推理命令。训练首页为运行目录的 `index.html`，最近局级奖励诊断在 `replays/index.html`，各轮统计始终保留。

### 5. 独立确认评测

`seeds.json` 是 JSON 整数数组。普通 `eval` 可使用指定种子；`--confirmation` 要求配置规定的完整确认种子，以及开发集选定的 best checkpoint。首次开始即写标记，防止对同一确认集反复调参。

```bash
PYTHONPATH=src .venv/bin/python -m mjgpt_rl eval \
  --config configs/rl.local.json \
  --checkpoint /local/rl/checkpoints/round_N_rollout_M \
  --seeds /local/confirmation-seeds.json \
  --output-dir /local/rl-confirmation --confirmation
```

会在相同种子上同时评估候选与 SFT 起点，报告配对平均顺位差及 95% 区间。确认集不回流到模型选择。

## 存储与仍需实测的部分

- 保留 latest/best 最多两份完整 checkpoint，历史对手最多两份 actor 权重；原子保存时存在额外临时 generation。
- 活跃轨迹默认 1 GiB 上限；完成提交后清除，保留最近轮次的轻量奖励诊断。
- 全运行保留回放默认最多 16 场、256 MiB；删除回放不删除每轮评测结果。采样或评测正在进行时仍有短暂批次文件，实际峰值需真实引擎验证。
- 默认要求 8 GiB 可用空间，可在准备检查中查看参数量与估算 checkpoint 字节数。P40 的准备检查留待服务器监督训练结束并得到授权后再做。

监督起点 280000 / 380000 的比较仍需两份真实 checkpoint；本地没有自动选择或下载远程模型。本系统通过配置显式固定所选起点，并在整个试验中冻结参考策略。
