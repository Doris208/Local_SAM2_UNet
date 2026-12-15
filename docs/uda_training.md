# Source Only 与 EMA 跨域训练

统一入口 `tools/train.py` 使用[八份方向配置与数据接口](uda_data.md)。两种模式都只按源 Val 完整图幅的全局 mIoU 选最佳学生。第 1–5 节介绍 Source Only 和共用训练设置，仅源模式无需目标数据。**EMA 从第 6 节开始**，额外使用目标 Train 纯影像。训练不构造源 Test、目标 Val 或目标 Test。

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

## 6. EMA 远端启动与验收

在同一工程使用同一训练入口和八份方向配置。默认路径为 `/root/shared-nvme/experiments/sam2_unet/uda/<name_dataset>/<name>_ema/seed_<seed>/`。仅源与 EMA 目录互相独立。已同步 03-C 时，运行端补齐以下文件，保留相对路径。

- `configs/_base_/uda/ema.py`
- `uda/ema.py`、`uda/train_config.py`、`uda/data.py`、`uda/runner.py`、`uda/checkpoint.py`、`uda/smoke.py`
- `scripts/train_ema_isprs.sh`、`scripts/train_ema_goji.sh`、`scripts/train_ema_smoke.sh`、`scripts/train_source_only_isprs.sh`、`scripts/train_source_only_goji.sh`

### 静态计划与短跑

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
bash scripts/train_ema_isprs.sh --plan
bash scripts/train_ema_goji.sh --plan
bash scripts/train_ema_smoke.sh
```

A1 需要原始 Hiera Large、Vaihingen Train/Val 和 Potsdam IRRG Train 影像及纯影像索引。脚本可追加 `--datasets-root /shared-nvme/datasets --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt`。C1 使用 HN_30 IRRG 源和 ZN_26 IRRG 目标。替换方向时把配置路径放在首位。

```bash
# 默认 0.968 未覆盖正分支时，单独诊断同一方向
bash scripts/train_ema_smoke.sh --probe-target
# 独立 C1 验收
bash scripts/train_ema_smoke.sh configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py
```

脚本在 `/root/shared-nvme/experiments/sam2_unet/uda/smoke/` 下打印独立父目录。正常短跑使用 BF16、seed 2026、源/目标批量 1/1、workers 0、逐批追踪，continuous 连续 4 步，对照 part1 在第 2 步暂停、part2 从第 3 步继续至 4。源 Val 和保存只在 2、4 步，保留全部图幅。需为三份双模型 latest、三份完整学生 best 和原子写入临时文件预留磁盘。进程中断请保留父目录。

- `python -B -m uda.smoke "$RUN" smoke` 可对脚本打印的父目录重新检查。脚本已经自动调用。逐批 ID、位置、跳过、几何、光度、lr、调度、alpha、接受数、类别计数及 best 步数精确匹配。接受数漂移单独报错。损失绝对容差 1e-4，源 mIoU 1e-5，EMA 主头更新公式 1e-6。连续与恢复末步逐名比较完整学生和教师，浮点报告最大绝对误差，容差 1e-5，整数精确相等。
- `teacher_copy` 检查初始等值、独立存储和 eval 无梯度。`teacher_before_prediction.digest` 对首次预测前的真实教师状态计算 SHA-256，恢复后须与 part1 归档一致。每个成功步检查主头更新和全部 buffers，独立 strict 加载两条最终 best。失败时保留原始对照输出和 traceback。
- 训练恢复通过且正常阈值没有目标贡献时，终端另报 `PENDING`。目标反传期间临时挂接 `student.head.weight` 钩子，只检测本次传入的梯度，记录 `target_grad_norm` 和 `target_grad_finite_nonzero`。验收要求成功步、非零目标贡献和有限非零梯度同时成立。独立 probe 使用阈值 0、权重 1、1 个成功步及末步源 Val，要求接受全部有效像元且有效数大于 0。它仅说明梯度路径连通，不能判断默认阈值效果。短跑和 probe 均禁止用于正式评价。
- 请回传父目录路径、命令及终端对照结论，各段的 `run_state.json`、`logs/events.jsonl`、`logs/train.log`、`configs/effective_config.json`、`configs/environment.json`、身份文件和初始化摘要。重点核对训练和 Val 峰值显存、接受数、覆盖率、梯度、继承的 best 和最终误差。无需重跑数据准备。

### 正式训练选择单方向或分组

下列命令逐行独立。八份配置完整保留。短跑通过并确定预算后，再按需要选用，避免和分组命令重复启动同一目录。

```bash
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode ema  # A1
python tools/train.py configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py --mode ema  # A2
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py --mode ema  # A3
python tools/train.py configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py --mode ema  # A4
python tools/train.py configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py --mode ema  # C1
python tools/train.py configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py --mode ema  # C2
python tools/train.py configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py --mode ema  # C3
python tools/train.py configs/sam2_unet/goji26RGB2goji30RGB_sam2_unet.py --mode ema  # C4
```

每组按配置顺序串行启动四次，任何一次失败即停止。A1/A3 和 C2/C3 的目标光谱不同，EMA 不去重。不允许分组共用恢复路径或指定同一个工作目录。

```bash
bash scripts/train_ema_isprs.sh
bash scripts/train_ema_goji.sh
```

### 恢复

以下为单独的受控暂停示例。真实中断时只用恢复命令，并替换为实际父目录与全新输出目录。

```bash
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
ROOT=/root/shared-nvme/experiments/sam2_unet/uda
python tools/train.py "$CFG" --mode ema --run-purpose train --max-iters 10000 \
    --work-dir "$ROOT/a1_ema_part1" --stop-after-iters 750
python tools/train.py "$CFG" --mode ema --run-purpose train --max-iters 10000 \
    --resume-from "$ROOT/a1_ema_part1/latest.pth" --work-dir "$ROOT/a1_ema_part2"
```

总预算、两域身份、方向、模式、用途、EMA 配方、训练协议和日志间隔须一致。可以迁移数据挂载前缀。禁止跨模式恢复，禁止用 best、已完成预算或旧 Epoch 文件续训。首次验证前可以没有 best。已有 best 必须存在且身份匹配。父目录只读，继承 best 写入新目录。

`latest.pth` 除第 5 节状态外还保存 `teacher_state_dict`、`adaptation_identity`、`run_purpose`、`target_totals`、`window.target`、`diagnostics` 和双域位置。分别严格恢复学生与教师、AdamW、scheduler、scaler、流状态、未结算窗口和 RNG（含源 Val 独立 generator）。`up4` 未参与前向，保持没有 AdamW moment。两侧独立以 `divmod(delivered, ceil(N/B))` 得到 epoch 与下一批 offset，实际消费为 `epoch*N + offset*B`。恢复后先用存档教师预测，不补做一次 EMA。

## 7. EMA 配方和日志

仅 `--mode ema` 读取 [ema.py](../configs/_base_/uda/ema.py)。源配方、精度和预算沿用第 4 节。下列选项仅 EMA 接受，CLI 显式覆盖优先。

| 选项 | 默认与限制 |
|---|---|
| `--target-batch-size` | 默认跟随最终源批量，可独立指定正整数 |
| `--ema-alpha-max` | 0.999，有限值，范围 [0,1) |
| `--pseudo-threshold` | 0.968，有限值，范围 [0,1]，0 仅允许 probe |
| `--lambda-target` | 1，有限非负，0 用于消融或诊断，不能代替 Source Only |
| `--run-purpose` | train、smoke、probe，默认 train，写入配置、状态和两类权重 |

参考 [PSSAL-DA 消融配方](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda/pssalda_26irrg2_30rgb_ablation_common.py) 的初值、教师衰减与配置路径启动习惯。仍需两种方法远端试跑后统一冻结预算和批量。

每次只取一对源、目标批次。学生源三头损失先反传并释放图。教师由初始学生完整深复制，始终 eval、无梯度。教师对 weak 主头用 FP32 softmax，取最大概率及 0–4 类 ID，`valid_mask & (confidence >= threshold)` 以外置 255。目标只读 Train 纯影像，不做二次映射或增强。接受数非零且权重大于 0 时，学生 strong 主头 FP32 CE 总和除全批接受数，乘权重后单独反传。每次仅清梯度一次、提交 AdamW 一次。FP16 两次反传共用同一 scale，最后一次 step/update。零接受或零权重跳过学生目标前向。

第 k 次成功更新后，`alpha=min(alpha_max,1-1/(k+1))`，`T=alpha*T+(1-alpha)*S`。首次 0.5。按名仅平均学生可训练参数，原冻结 Hiera 保持初值，全部 buffers 含 BN 整数计数直接复制。成功边界 `ema_updates=iter=scheduler.last_epoch`。源全 Ignore 不执行模型，溢出时学生训练态 BN 可能已变化。两种跳步都消费两域数据，教师与调度器保持不变，跳步详情单列。仍只按完整源 Val 选学生。

| 日志字段 | 解释 |
|---|---|
| 公共进度 | `mode/task_id/direction/run_purpose` 标识运行，`iter/attempted_batches/source_samples/target_samples/ema_updates/target_updates` 为累计量。alpha、pseudo_threshold、lambda_target、lr、next_lr 记录系数和学习率 |
| `source_train` | loss_main、loss_aux1、loss_aux2、loss 按有效源像元加权。seconds 为区间秒数，peak_allocated_mib、peak_reserved_mib 为显存 MiB，源 Val 对应字段有 val_ 前缀 |
| `target_unlabeled.window` | EMA 只汇总成功步。updates 为教师预测批次，zero_accept_batches 为零接受批次，target_updates 为执行目标反传且优化成功的次数。与钩子实测的非零梯度证据分开 |
| 覆盖与类别 | n_valid、n_keep 为像元数，coverage 为两者总数之比 Σkeep/Σvalid。confidence_valid、confidence_keep 分别按有效区和接受区取均值。class_counts 按组内五类顺序求和等于 n_keep，class_ratios 用 n_keep 作分母。分母为零填 null。属于伪标签统计，不代表真实精度 |
| 区间损失 | loss_source 同源窗口 loss。mean_step_source 为逐步源均值。loss_target 为 ΣCE/Σ实际参与目标损失的接受像元，未执行时 null。loss_target_weighted 为其乘权重，无贡献时 0。loss_total 为逐步联合损失的算术均值，零接受步仅计源项 |
| `batch` 和 `skip` | 追踪时记录源 stems、windows、crops，target_meta 包含 sample_id、tile_id、source_window、crop_bbox、pad_bottom_right 和光度参数。positions 为两域下一批。teacher_attempted、target_backward、target_contributed 分别记录预测、反传和成功贡献。逐步损失见 losses 和 target_unlabeled。全 Ignore 目标统计为 null，溢出只供诊断 |
| `warnings` | 连续两个及以上窗口未贡献目标梯度，或单类接受占比至少 95%，分别提示 no_gradient、concentrated。只告警，不自动调整配方 |

例如有效区 3 个像元、接受 2 个、CE 为 2 和 4，则 coverage=2/3、loss_target=3。源损失 1.5、目标权重 0.5 时该步 loss_total=3。若下一步源损失仍为 1.5 且无接受，窗口 loss_total=2.25。

## 8. 03-E 独立评价与 03-F 基线登记

使用[独立评价入口](uda_evaluation.md)和[基线管理入口](uda_baselines.md)。两类 best 都可以脱离 latest、教师、优化器和预训练文件加载。下方代码说明技术加载契约。正式目标 Test 必须使用锁定清单，不能仅凭技术加载成功取得评价资格。可选接口见 [04 交接](uda_extensions.md)。

| best 字段 | Source Only | EMA |
|---|---|---|
| format / version / kind | sam2_unet.source_only / 1 / best | sam2_unet.ema / 1 / best |
| model_state_dict | 完整学生参数及 buffers | 完整学生参数及 buffers |
| source_identity | model、protocol.classes、input、seed、初始化摘要、源训练与验证协议 | 同结构，只含源端可比项 |
| best / run_id / initialization | 源 Val 的 metric、iter、score、path、来源 run_id 及初始化路径和 sha256 | 同左 |
| mode / inference_role / run_purpose | v1 无这些字段，按格式、源身份和实验登记判断 | ema / student / train、smoke 或 probe |
| adaptation_identity | 无 | method、task_id、direction、group、source、target、target_size、recipe、classes、inference_role。target 含 domain、view、batch_size、records_sha256、geometry、photo、normalization |

从可信文件独立读取的最小操作如下。调用方传入预期模式和方向配置路径。正式评价还须将源身份、适应配方、初始化摘要、预算和数据版本与实验登记逐项核对，排除短跑、诊断和任何目标标签选权。

```python
from SAM2UNet import SAM2UNet
from uda import checkpoint as ck
from uda.config import load_config, plan, require

def load_student(path, config, mode):
    expected = plan(load_config(config), mode)
    best = ck.load_file(path, 'best', mode)  # CPU, weights_only=True
    source = best['source_identity']
    protocol = source['protocol']
    require(source['group'] == expected['group'] and protocol['classes'] == expected['classes']
            and all(protocol[k] == expected['source'][k] for k in ('domain', 'view')), 'Source mismatch')
    if mode == 'ema':
        a = best['adaptation_identity']
        require(best['run_purpose'] == 'train' and a['task_id'] == expected['task_id']
                and a['direction'] == expected['name_dataset']
                and all(a['target'][k] == expected['target'][k] for k in ('domain', 'view')), 'EMA mismatch')
    student = SAM2UNet(checkpoint_path=None, num_classes=protocol['num_classes'])
    ck.check_parameters(student.state_dict(), best['model_state_dict'])
    student.load_state_dict(best['model_state_dict'], strict=True)
    return student.eval()
```

- Source Only 的 A1/A3、C2/C3 仅在完整 `source_identity` 和正式运行登记一致后才能复用。EMA 仅原登记方向可用，不能跨光谱或跨方向复用。续训另用 `resume_identity`，不作为推理依赖。
- 独立评价复用 `train.evaluate_tiles`，保留 on_patch、on_tile、on_progress，另提供可选 on_input 和 on_fused。按 tile、stem 排序，原生窗口、batch 1。使用 `utils.inference.infer_logits` 的 whole 分支和 `TileAccumulator.add/finish`，主头 FP32 logits 先融合再 argmax。返回 patch 损失、有效数、全局 metrics 和 tile 数。
- `utils.metrics.MulticlassConfusion.update/compute` 忽略 255，合并原图混淆矩阵后给出 mIoU、mF1、OA、mAcc、mPrecision、per_class 与 confusion_matrix。保持组内类别顺序。03-D 只接入源 Val，目标真值、独立评价与结果汇总由 03-E 另行实施。
