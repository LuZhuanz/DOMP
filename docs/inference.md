# 推理、自我对局与离线回放

模块加载本项目已有的策略网络，用 RiichiEnv 0.4.10 执行完整的四人立直麻将规则。默认有赤牌、天凤半庄规则，包含连庄、击飞及规则规定的延长。单场可能因击飞而提前结束。

## 安装和模型输入

```bash
uv sync --extra inference
uv run --extra inference mjgpt-infer --help
```

需要 Python 3.12；沿用项目的 PyTorch 2.7.1 CUDA 12.6。`--device auto` 优先选择 CUDA，也支持 `cpu`、`cuda`。同一模型控制多家时只加载一次权重，各家独立维护自己的可见状态。模型仅使用本家手牌和公共信息；默认选择最高分的合法动作，不进行训练或更新权重。

模型目录内需要 `vocab.json`。不指定 `--step` 时读取 `model.pt` 和 `model_config.json`；指定 `--step 280000` 时读取 `checkpoints/step_280000_model.pt` 及对应的配置文件。无需优化器文件。

## 自我对局

```bash
uv run --extra inference mjgpt-infer selfplay \
  --run-dir out/train/base_all_years --step 280000 \
  --mode hanchan --games 1 --seed 42 \
  --output-dir out/inference/selfplay-280000
```

`--mode` 支持 `single`（单局）、`east`（东风）和 `hanchan`（半庄，默认）。每场使用递增的牌山种子。输出目录必须是新的运行目录，避免覆盖已有结果。

## 基线与 checkpoint 对比

```bash
# 一个被测模型对阵三个牌效基线：10 个种子，各轮换四个座位，共 40 场
uv run --extra inference mjgpt-infer compare \
  --run-dir out/train/base_all_years --step 280000 \
  --opponent heuristic --seed-count 10 --seed 42 \
  --output-dir out/inference/compare-280000

# 不同训练步数对战；各自加载自己的配置和词表
uv run --extra inference mjgpt-infer compare \
  --run-dir out/train/my-model --step 200000 \
  --opponent out/train/my-model --opponent-step 100000 \
  --seed-count 10 --output-dir out/inference/compare-checkpoints
```

`random` 在去除等价实体副本后的合法文本动作中均匀选择。`heuristic` 有和牌必和、能够立直则立直，弃牌优先减少向听数，再最大化根据可见牌计算的剩余进张，同分时采用固定动作顺序；其他鸣牌和杠均放弃。它是可复现的简单牌效基线。

每个种子重新初始化引擎，被测模型依次坐四个座位。记录种子、规则和座位以便复现；行动路径不同会改变后续摸牌和比赛进程。平均顺位和一位率按参赛次数统计，和牌、放铳和立直按参赛手数统计，多家荣和只计一次放铳。自我对局中同一策略占四家，平均顺位固定为 2.5，可用于观察行为；不同模型或固定基线对比用于评测相对表现。

## 离线查看结果

打开输出目录的 `index.html`。每场比赛的 `games/<比赛编号>/replay.html` 也是独立文件，可直接分享。页面不需要 Web 服务、网络或 CDN。

- 牌桌：手牌、摸牌、弃牌、副露、宝牌指示牌、立直、分数和余牌。
- 操作：逐步回放、播放/暂停、调速、按局跳转、切换座位及展开全部手牌。方向键逐步，空格播放/暂停。
- 决策：候选动作、选择概率、模型选择和实际执行情况，可展开全部候选及实际模型输入。多个玩家同时响应时可切换决策玩家。
- 结算：和牌或流局、役种、番符、点数变化及整场分数走势。候选动作概率是策略偏好，不是胜率。

保存的数据：

| 文件 | 内容 |
| --- | --- |
| `run.json` | 模型路径、checkpoint 步数、设备、种子、规则和运行参数 |
| `summary.json` | 汇总指标和各场结果，失败对局不计入棋力统计 |
| `games/<编号>/events.mjai.jsonl` | 引擎产生的完整标准 MJAI 牌谱 |
| `games/<编号>/decisions.jsonl` | 决策位置、输入、全部候选、概率、logit、选择、执行位置和耗时 |
| `games/<编号>/result.json` | 分数、顺位、逐局役种和运行状态；失败时包含原因 |

每完成一场都会更新首页；中断时保存当前场的已产生数据。完整结果与失败结果都有回放入口。重建页面只需 Python 标准库，无需模型权重或 CUDA：

```bash
PYTHONPATH=src python -m mjgpt_inference render out/inference/selfplay-280000
```

超过 checkpoint 上下文长度时，输入按全局弃牌顺序裁剪最早的完整河牌条目，保留各家的最近弃牌、手牌、其他局面和完整候选动作；实际裁剪数量会保存并显示。原始完整牌谱不裁剪。

## itxia 服务器

服务器的推理环境为 `/data/DOMP/.venv-infer`，使用独立的 Python 3.12：

```bash
cd /data/DOMP
PYTHONPATH=src .venv-infer/bin/python -m mjgpt_inference selfplay \
  --run-dir out/train/base_all_years --step 280000 \
  --output-dir out/inference/my-selfplay
```

复制整个输出目录到本机后打开首页，可保留所有比赛链接；只复制一场的 `replay.html` 也能完整查看这一场。

## 验证

```bash
uv run --extra inference python -m unittest discover -s tests
```

推理测试覆盖 checkpoint 加载与 CPU 推理、输入信息隔离、红牌和摸切/手切、鸣牌和杠动作映射、立直联合选择、上下文裁剪、固定种子复现和统计口径。不安装推理依赖时引擎测试会跳过。
