# Source Only 跨域基础训练

03-C 用每个方向的源 Train 更新一个学生，按源 Val 完整图幅的全局 mIoU 选权。训练无需目标数据，保留未启用的目标描述供实验登记。全程不构造源 Test 或目标 Dataset。[方向与数据接口](uda_data.md) 中的 `ema` 当前只能检查数据。训练入口收到该模式会报错退出。

## 1. 环境与静态计划

单卡 Linux CUDA 环境，参考 RTX 3090 24 GB、PyTorch 2.7.1+cu126。已有 03-B 工程需增量同步 `configs/_base_/schedules/adamw_cosine_iter.py`、`tools/train.py`、`uda/{train_config,runner,checkpoint,smoke}.py` 和 `scripts/train_source_only_{isprs,goji,smoke}.sh`。若只有 02H，还需补齐 03-A 数据读取模块、03-B 八个方向、两份数据基配置、`uda/{__init__,config,data}.py` 和 `datasets/uda_dataset.py`。使用已有成品。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
bash scripts/train_source_only_isprs.sh --all-directions --plan
bash scripts/train_source_only_goji.sh --all-directions --plan
```

每行 JSON 对应一个方向。`--plan` 只读静态配置，未检查挂载、权重、GPU 或恢复文件，也不创建目录。训练入口以配置路径为位置参数，默认模式为 `source_only`。CLI 显式参数优先于[公共训练配方](../configs/_base_/schedules/adamw_cosine_iter.py)和方向基配置。

默认挂载为 `/root/shared-nvme/datasets`，初始化使用 `/root/shared-nvme/weights/sam2_hiera_large.pt`。替换数据根时传父级挂载路径，程序只使用该挂载下的源域。Vaihingen 读取工程内 JSON；Potsdam 和 NGMSeg 读取源成品的 `metadata/irrg.json` 或 `metadata/rgb.json`。A1、A3 无需 Potsdam 文件，A2、A4 无需 Vaihingen 文件。

## 2. 首次工程验收

**优先执行 A1 短跑**，仅需 Vaihingen 源和原始 Hiera 权重。

```bash
bash scripts/train_source_only_smoke.sh
```

按需单独执行 C1，仅需 HN_30 源。

```bash
bash scripts/train_source_only_smoke.sh configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py
```

若挂载不同，可在上述命令末尾追加 `--datasets-root /shared-nvme/datasets --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt`。三个阶段使用相同参数，第三阶段只加载父运行状态。

脚本打印新建的短跑父目录，先运行 continuous 的 4 步，再运行 part1 的前 2 步，最后在 part2 续至第 4 步。三段均保持余弦总预算 4，合计 8 次成功更新、4 次完整源 Val。磁盘需同时容纳三组完整 latest、best 和原子保存的临时文件，耗时和存储开销高于单次 4 步训练。

自动对照包含逐批 stem、坐标、有效像元、跳过计数、学习率、调度位置、恢复首步、验证序列、best 继承及严格选权，另用 `checkpoint_path=None` 独立严格加载两个最终 best。损失各项绝对误差阈值为 1e-4，验证 mIoU 为 1e-5。精确项失败、数值超限或未完成均非零退出。超限需复核日志，非确定性 CUDA 运算可能产生浮点差异。

需要手动定位时，以下是同一套对照的完整展开。已运行自动脚本时无需再跑。

```bash
set -euo pipefail
cd /root/projects/Local_SAM2_UNet
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
BASE=/root/shared-nvme/experiments/sam2_unet/uda/smoke
mkdir -p "$BASE"
RUN=$(mktemp -d "$BASE/source_only.XXXXXXXX")
echo "$RUN"
COMMON=("$CFG" --mode source_only --seed 2026 --precision bf16
        --max-iters 4 --val-interval 2 --checkpoint-interval 2
        --log-interval 1 --source-batch-size 1 --num-workers 0 --trace-batches)
python tools/train.py "${COMMON[@]}" --work-dir "$RUN/continuous"
python tools/train.py "${COMMON[@]}" --work-dir "$RUN/part1" --stop-after-iters 2
python tools/train.py "${COMMON[@]}" --work-dir "$RUN/part2" --resume-from "$RUN/part1/latest.pth"
python -B -m uda.smoke "$RUN"
```

## 3. 正式启动方式二选一

### 单方向独立运行

按需要选一行。A3、C3 单独指定时照常创建独立实验。

```bash
# A1
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode source_only
# A2
python tools/train.py configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py --mode source_only
# A3
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py --mode source_only
# A4
python tools/train.py configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py --mode source_only
# C1
python tools/train.py configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py --mode source_only
# C2
python tools/train.py configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py --mode source_only
# C3
python tools/train.py configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py --mode source_only
# C4
python tools/train.py configs/sam2_unet/goji26RGB2goji30RGB_sam2_unet.py --mode source_only
```

示例中沿用默认输出目录。切换挂载、指定完整输出路径的用法如下。

```bash
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
    --mode source_only --datasets-root /shared-nvme/datasets \
    --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/custom_vaihingen_source
```

### 分组顺序运行

同组的默认与全方向方案选择一种即可。各脚本单卡串行，任一方向失败即停止。避免与已启动的单方向重复。

```bash
# 默认 3 + 3
bash scripts/train_source_only_isprs.sh
bash scripts/train_source_only_goji.sh
```

```bash
# 显式 4 + 4
bash scripts/train_source_only_isprs.sh --all-directions
bash scripts/train_source_only_goji.sh --all-directions
```

默认城市运行 A1、A2、A4，枸杞运行 C1、C2、C4。脚本先比较两份静态源计划，只有 A3 与 A1、C3 与 C2 源方案等价时才省略对应启动。不会创建被省略方向的权重、目录或完成标志。03-E 仍需核对真实源训练身份才能复用。分组命令允许透传种子、批量、预算、间隔、精度、挂载和权重路径等参数，拒绝共享 `--work-dir`、`--resume-from` 或冲突模式。

## 4. 训练和选权口径

| 设置 | 当前工程默认值 |
|---|---|
| 设备与种子 | CUDA，seed 2026，BF16，deterministic 与 cuDNN benchmark 均关闭 |
| 数据 | Train 4，Val 1，4 workers，pin_memory 开启，保留尾批 |
| 预算 | 10,000 次成功更新，每 500 步完整源 Val，每 500 步定期保存，每 10 步输出区间日志 |
| 优化 | AdamW，lr 0.0006，weight_decay 0.01，betas 0.9/0.999 |
| 调度 | CosineAnnealingLR，每次成功更新后推进一次，T_max 等于总预算，eta_min 1e-7 |
| 可视化 | 每次源 Val 最多 4 个原窗，按当前源调色板着色 |

可用 `--seed`、`--precision bf16|fp16|fp32`、`--source-batch-size`、`--num-workers`、`--max-iters`、`--val-interval`、`--checkpoint-interval`、`--log-interval` 覆盖。仅 FP16 使用 GradScaler。BF16 要求原生支持，显存不足或精度不支持时不会自动降级。以上为开发初值。03-D 短跑后统一锁定两种方法的预算、批量和验证频率。如需减小批量，两组一起调整并重跑必要基线。

源端保留 02H 的冻结与增强策略。ISPRS 使用 512 随机裁剪，NGMSeg 使用原生切片。标签只由 03-B 监督接口映射一次。三个输出按主头、side1、side2 排列，监督损失为 `(CE_sum_main + 0.4 × CE_sum_aux1 + 0.4 × CE_sum_aux2) / 有效源像元数`。Ignore 为 255。训练区间损失按有效像元加权，裁剪指标仅供监控。

`attempted_batches` 按实际交付递增。全 Ignore 在前向前跳过，FP16 溢出保留 scaler 调整。两者均不推进优化步和调度器。连续跳过 100 批会报错。每个可保存边界满足 `attempted_batches = iter + all_ignore_batches + fp16_overflow_batches`。实际样本计数包括尾批和跳过的批次。

源 Val 按原图连续读取，whole 推理后以原窗坐标累加主头 FP32 logits，覆盖平均再 argmax。合并所有原图混淆矩阵计算全局指标。只按未舍入的 `val_tile_mIoU` 严格提升选权，首个 0 有效，平局保留较早步。无有效像元或数值非法会报错。验证后、定期保存、暂停和末步都会写最新状态，重合只写一次。末步强制完整验证。

## 5. 受控暂停、恢复与权重位置

以下为独立示例，使用新的输出目录。K 是全局成功步，必须满足当前步 < K < 总预算。暂停不会改变总预算或额外插入验证。

```bash
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
ROOT=/root/shared-nvme/experiments/sam2_unet/uda
python tools/train.py "$CFG" --mode source_only --max-iters 10000 \
    --work-dir "$ROOT/a1_part1" --stop-after-iters 750
python tools/train.py "$CFG" --mode source_only --max-iters 10000 \
    --resume-from "$ROOT/a1_part1/latest.pth" --work-dir "$ROOT/a1_part2"
```

实际中断时只运行第二条，换成真实父路径和未使用的新目录，保持原方向、预算、种子、批量、workers、精度、验证频率、日志间隔及优化设置。允许只更换数据挂载前缀。新训和恢复均拒绝非空目录，父运行只读。恢复使用完整学生与优化状态，无需原始 Hiera 文件。首次验证前可无 best，已有 best 缺失或不匹配则拒绝恢复。禁止跨方向、跨模式、已完成预算、旧 Epoch 权重或 best 直接续训。

默认目录为 `/root/shared-nvme/experiments/sam2_unet/uda/<name_dataset>/<name>_source_only/seed_<seed>/`。`--work-dir` 指定完整目录。读取 A1 默认结果的示例如下。

```bash
DIR=/root/shared-nvme/experiments/sam2_unet/uda/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_source_only/seed_2026
cat "$DIR/run_state.json"
tail -n 20 "$DIR/logs/train.log"
python - "$DIR" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
best = json.loads((root / 'run_state.json').read_text(encoding='utf-8'))['best']
print(root / best['path'] if best else '尚无有效源验证结果')
PY
```

- `configs/` 保存方向、基文件、配方、有效配置、源协议、两类身份、初始化来源及摘要和环境版本。
- `logs/train.log` 与 `logs/events.jsonl` 记录训练、源验证、跳过、恢复和存档。逐类支持数和混淆矩阵在 metrics 中。`--trace-batches` 仅用于短跑。学习率字段 lr 为更新前实际值，next_lr 为调度后值。
- `vis/iter_<k>/` 保存源验证输入、GT 和预测。`run_state.json` 记录 running、paused、completed 或 failed 及父运行和最新发布位置。异常后从已发布的 latest 恢复。
- 根目录的 `latest.pth` 保存学生、AdamW、调度、scaler、数据位置、未结算统计和随机状态。`best_mIoU_iter_<k>.pth` 含完整学生和源协议，可独立加载。只读取可信工程文件。发生错误时提供启动命令、原始 traceback、run_state、configs、日志末段及短跑对照输出，保留父目录与原始文件。

## 6. 03-D 接口交接

1. 在 `uda/train_config.py` 的 `resolve` 和 `uda/runner.py` 的 `source_stream`、`run_updates` 增加双域模式，复用 03-B 的 `build_train_stream`，按模式读取目标 weak、strong 和 valid_mask。
2. `source_loss` 返回可微监督损失。`Session.update` 在 `optimize` 前组合总损失，保留一次反向及一次优化。
3. `Session.after_update` 仅在学生成功更新后调用，可接入教师更新。跳过事件不触发该函数。
4. 在 `Session.prepare/restore/save`、`uda/checkpoint.py` 的身份、位置及版本校验中扩展教师与目标流状态，保持源 Val 选学生的规则。03-D 使用独立格式与新目录，八方向分别初始化和训练，禁止直接续接 Source Only 的 latest。
