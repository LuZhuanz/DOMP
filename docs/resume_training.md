# 续训、跨年份采样与断点恢复

训练支持读取最终模型、周期 checkpoint，或在目录中自动选取步数最高的完整 checkpoint。恢复模型权重、优化器、累计步数和样本数；未指定 `--lr` 时沿用 checkpoint 中的学习率。

## 本次已准备的续训

服务器为 `itxia`，项目目录 `/data/DOMP`。准备检查完成后，已按用户确认在后台启动监督续训；启动进程 PID 为 `1645318`，日志为新输出目录下的 `training.stdout.log` 和 `train.log.jsonl`。

| 配置 | 值 |
| --- | --- |
| 源 checkpoint | `out/train/base_all_years/checkpoints/step_280000_model.pt` |
| 新输出目录 | `out/train/base_all_years_shuffled_stage1` |
| 目标步数 | 380000，即增加 100000 步 |
| 模型和词表 | 从源 checkpoint 自动恢复 |
| 优化器和学习率 | 恢复 AdamW；学习率 0.0003 |
| batch / 数据进程 | 24 / 2 |
| 随机种子 | 43 |
| 文件顺序 | 各年份内打乱，年份交错，无放回 |
| 决策样本打乱 | 每个数据进程每 4096 条为一块，块内打乱 |
| 训练集 | 1272061 个牌谱文件 |
| 验证集 | 沿用原来的 70 个文件，与训练集隔离 |
| 日志 / 验证 / checkpoint 间隔 | 100 / 10000 / 20000 步 |

准备检查仅执行两批前向计算，没有反向传播或优化器更新，结果写入 `preflight.json`。它还记录七个年份的文件数量、前 56 个文件顺序、实际 batch 来源、可用磁盘及预计输出大小。

旧 checkpoint 没有保存数据游标及随机状态，因此本次显式使用 `--reset-data-stream`，在原模型与优化器上开启新的打乱采样阶段。不能声称精确恢复了旧训练的数据位置。

## 准备命令

```bash
cd /data/DOMP
.venv-infer/bin/mjgpt-train prepare dataset/{2018..2024} \
  --data-format mjson \
  --output-dir out/train/base_all_years_shuffled_stage1 \
  --resume-from out/train/base_all_years/checkpoints/step_280000_model.pt \
  --reset-data-stream --shuffle-files --balance-years --shuffle-buffer-size 4096 \
  --batch-size 24 --num-workers 2 --seed 43 --device cuda \
  --max-steps 380000 --log-every 100 \
  --val-manifest out/val_manifest_70files.txt --val-batches 20 \
  --eval-every 10000 --save-every 20000
```

`prepare` 会加载权重、优化器和词表，并检查样本前向计算。只有 `train` 子命令会更新模型。服务器保存的 `start_after_confirmation.sh` 包含对应的完整 `train` 命令，已在用户确认后执行；中断恢复应使用下节的 `--resume` 命令，不能重新运行首次启动脚本。

验证保持固定文件顺序，使用前 20 个 batch，沿用原来的评测口径。训练的文件与样本打乱不作用于验证；目前这个验证窗口并不保证覆盖全部 70 个文件。

## 后续中断后的恢复

新阶段产出的 checkpoint 包含 `runtime.pt` 和 `train_state.json` 中的 `data_stream`。再次恢复时使用 **`--resume`，去掉 `--resume-from` 和 `--reset-data-stream`**，其余采样、batch、worker、种子配置保持一致：

```bash
cd /data/DOMP
.venv-infer/bin/mjgpt-train train dataset/{2018..2024} \
  --data-format mjson \
  --output-dir out/train/base_all_years_shuffled_stage1 --resume \
  --shuffle-files --balance-years --shuffle-buffer-size 4096 \
  --batch-size 24 --num-workers 2 --seed 43 --device cuda \
  --max-steps 380000 --log-every 100 \
  --val-manifest out/val_manifest_70files.txt --val-batches 20 \
  --eval-every 10000 --save-every 20000
```

`--max-steps` 始终表示累计目标步数。改变 batch、worker、种子或打乱方式时，需要在新目录开启显式重置的数据阶段。

## 恢复机制与保存文件

- 保存每个数据进程最后真正用于梯度更新的样本游标，以及下一批应来自哪个逻辑进程；预取但未训练的样本不计入游标。
- mjson 恢复时只需重建当前位置的一块样本，不从头转换已消费的所有牌谱。块顺序由种子和位置确定，无需把几千条样本直接写入 checkpoint。
- 保存 Python、PyTorch CPU/CUDA 随机状态，支持 dropout 的连续恢复；数据加载器采用独立的随机数生成器。
- 训练文件列表固定在 `training_files.txt`，验证列表固定在 `validation_files.txt`。请保留它们及原数据路径。
- 文件用临时文件替换，最后提交训练状态；`save.pending` 标记存在时视为未完成保存，自动恢复会跳过它。
- 已有训练日志或 checkpoint 的目录不允许被新任务覆盖。续训速度按本次运行新增的样本数计算。
- mjson 数据耗尽后会用下一轮种子继续；日志记录累计步数和样本数，各数据进程的轮次和游标保存在 checkpoint 中。

已有测试验证了单进程与两个数据进程下，带 dropout 的连续训练和中断恢复产生完全相同的参数；也验证了跨年份无放回打乱、预取恢复、跨轮次游标，以及准备检查没有优化器更新。
