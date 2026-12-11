# SAM2-UNet 全监督多类别训练

`train.py` 读取实验、模型和数据集 JSON，构建 02C 的 Train、Val Dataset 与 PyTorch DataLoader，再以数据配置中的 `num_classes` 构建 02B 的 SAM2-UNet。Vaihingen 的训练读取已上传的 `processed/`，用 IRRG 和整数索引 GT 监督三个预测头。Test 保留给 02G，训练只构建 Train 和 Val 加载器。[数据加载接口](rs_dataset_loader.md) · [模型接口](sam2unet_multiclass_model.md)

## 配置与训练

路径相对于仓库根目录解析。CLI 显式覆盖实验 JSON，数据路径和 Hiera 权重路径可从实验 JSON 或各自引用的配置继承。默认输出为 `work_dir_root/<name>/run_<timestamp>/`，也可以用 `--work-dir` 指定新目录。`--batch-size` 调整 Train，原始 tile 验证固定使用 Val batch size 1。[实验配置](../configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json)

| 项目 | 默认值 |
| --- | --- |
| 训练 | 20 Epoch，batch size 1，4 workers，pin memory |
| 输入 | Train 512×512 在线随机裁剪，Val 1024×1024 原始 Patch |
| 优化器 | AdamW，LR `0.001`，weight decay `0.0005`，betas `(0.9, 0.999)` |
| 调度 | Epoch-based CosineAnnealingLR，`eta_min=1e-7` |
| 深监督 | 主头、side1、side2 的 CE 权重分别为 `1.0`、`0.4`、`0.4` |
| 精度 | CUDA BF16，可显式选择 `fp32` 或 `fp16` |
| 验证 | 每轮完整 Val，窗口 512×512，步长 512×512，按 tile mIoU 选 best |
| 随机性 | Seed 2026，Train shuffle，Val 按 tile 分组，cuDNN benchmark 和确定性算法默认关闭 |

原始 Hiera Large 初始化沿用 02B。每轮恢复训练状态时保留原始 Hiera 的 eval 状态，使梯度经冻结 Block 回传到可训练 Adapter。AdamW 接收 `requires_grad=True` 的参数，运行配置记录总参数、可训练与冻结参数，以及保留且未参与前向的 `up4`。BF16 要求显卡原生支持。FP16 使用 GradScaler，并记录梯度溢出跳步。正式入口要求 CUDA。

每个分支以 FP32 对有效像元的 CE 求和，使用有效像元数做分母，整轮沿用同一归约。全 ignore Batch 跳过前向和优化器更新。有限 Loss 的 FP16 溢出 Batch 计入像元 Loss 和 crop 指标，并单独计入跳步。整轮无更新时退出。余弦调度在每次成功训练的 Epoch 后更新一次。硬件和 PyTorch 版本的变化可能改变浮点结果。

## 独立验证与指标

验证使用 `eval()` 与 `inference_mode()`。Whole 一次处理完整 Patch。Slide 将三个分支分别以 FP32 累加，再除以窗口覆盖次数。边窗对齐边界，窗口大小满足 Hiera 位置编码约束。02D 验证使用原尺寸 Patch，遇到 Val Resize 配置会报错。三分支 CE 记录为 `val_patch_*`，重叠离线 Patch 会重复贡献 Loss。

按原始 tile ID 排序后，CPU 一次累计一幅 tile 的主头 Logits，重建索引 GT，检查重叠 GT 逐像元一致以及整幅覆盖，然后对平均 Logits 执行 Argmax。混淆矩阵行是 GT，列是预测，每个原始有效像元计一次。六个类别都参与统计，`255` 排除。汇总提供 OA（aAcc）、mIoU、mF1、mAcc 和 mPrecision，逐类提供 IoU、F1、Precision、Recall 及 GT 支持像元数。零分母记为 JSON `null` 或 CSV 空值，并从对应宏平均排除。验证没有任何有效像元时 mIoU 为 `null`，无法更新 best。

## Checkpoint 与恢复

- `last.pth` 在每个完整 Epoch 后原子更新，包含模型、AdamW、Scheduler、适用的 GradScaler、Epoch、全局迭代和更新数、当时最佳状态、有效配置及随机状态。随机状态包含 Python、NumPy、PyTorch CPU、当前 CUDA 设备和两套 DataLoader generator。
- `best.pth` 仅在原始 Val tile mIoU 严格提高时更新，包含模型和训练／数据协议。分数相同保留较早的 Epoch。磁盘检查为临时写入保留空间。
- `--resume-from` 接收可信的本项目 `last.pth`，并要求显式新 `--work-dir`。恢复前核对原定总 Epoch、优化器和调度、精度、种子、批量配置、模型和类别信息，以及划分清单和 Patch 清单摘要。采用 `weights_only=True` 读取，继承此前最佳模型一次，然后从下一个 Epoch 续训。若最新 Epoch 更新了 mIoU 而 `best.pth` 写入中断，可从同 Epoch 的 `last.pth` 恢复最佳权重。对于其他历史最佳，保留源 `last.pth` 同目录的 `best.pth`。恢复按完整 Epoch 边界进行，父实验日志留在原目录。

## 实验产物

| 目录 | 内容 |
| --- | --- |
| `configs/` | 生效的实验、模型、数据配置及固定划分 |
| `checkpoints/` | `best.pth`、`last.pth`、`checkpoint_meta.json` |
| `logs/` | `train.log`、窗口耗时和跳步 `train_steps.jsonl`、`train_epochs.csv`、`per_class_metrics.csv`、`val_confusion.jsonl`、`run_config.json`、`environment.json`、`summary.json` |
| `visualizations/epoch_NNN/<stem>/` | 固定 Val Patch 的 `input.png`、`gt.png`、`prediction.png` |

迭代日志默认每 20 步和 Epoch 最后一步记录。耗时按日志窗口进行 CUDA 同步，数据时间代表主进程等待 Batch 的时间，显存区分峰值 allocated 与 reserved。指标以 0–1 小数记录。`summary.json` 记录 running、completed、failed 或 interrupted。三张可视化图使用离线 Patch 尺寸，GT 和主头预测复用 02A 的 RGB palette。

## 远端调用

```bash
cd /root/projects/Local_SAM2_UNet
conda activate doris
CUDA_VISIBLE_DEVICES=0 python train.py configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json
```

`bash train.sh` 使用同一配置，可接收 `--work-dir`、`--data-root`、`--hiera-checkpoint`、`--epochs`、`--batch-size`、`--num-workers`、`--lr`、`--seed`、`--precision` 和 `--resume-from`。续训示例中的原实验需有尚未完成的 Epoch。

```bash
bash train.sh --resume-from /path/to/parent/checkpoints/last.pth --work-dir /path/to/new_run
```

02E 用远端实际 CUDA 测试权重加载、模型前后向、AMP、梯度与更新、显存、完整 Val 滑窗融合、真实 Checkpoint 写入和恢复。现有 `test.py`、`eval.py` 仍使用二分类接口，六类别独立测试由 02G 接入。

## 参考实现

- 沿用原有 `train.py` 的 Epoch 循环、冻结模块混合状态、AdamW、余弦调度和固定样本记录，以及 `utils/logging_utils.py` 的运行目录保护和原子保存。[原版 SAM2-UNet train.py](https://github.com/WZH0120/SAM2-UNet/blob/main/train.py)
- PSSAL-DA 的 `tools/train.py`、`tools/test.py` 和 `mmseg/apis/train.py` 提供配置和类别元信息参考。参考损失、累积指标、独立验证、默认运行与调度配置，以及 Checkpoint 空间和恢复校验。[训练入口](https://github.com/Doris208/PSSAL-DA/blob/main/tools/train.py) · [CE](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/models/losses/cross_entropy_loss.py) · [指标](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/core/evaluation/metrics.py) · [评价 Hook](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/core/evaluation/eval_hooks.py) · [Checkpoint 策略](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/utils/checkpoint_policy.py) · [恢复计划](https://github.com/Doris208/PSSAL-DA/blob/main/tools/doris_checkpoint_plan.py)
- 参考 PSSAL-DA 和 HRDA 的 `encoder_decoder.py` 实现窗口边界对齐、Logits 与 `count_mat` 累积。HRDA 的 `tools/train.py`、`mmseg/apis/train.py` 和 `configs/_base_/` 提供配置快照与独立验证结构参考。本项目以原生 PyTorch 实现三头累加及 tile 重建。[PSSAL-DA](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/models/segmentors/encoder_decoder.py) · [HRDA](https://github.com/lhoyer/HRDA/blob/master/mmseg/models/segmentors/encoder_decoder.py)
- GeoSeg 的 `train_supervision.py`、`tools/metric.py` 和 Vaihingen 配置供逐类别报告与最优模型策略参考。Torchvision v0.22.1 的 `references/segmentation/train.py`、`utils.py` 提供 AMP 状态和整数混淆矩阵参考。这里将包括 Clutter 在内的六类用于评价。[GeoSeg](https://github.com/WangLibo1995/GeoSeg/blob/main/train_supervision.py) · [Torchvision](https://github.com/pytorch/vision/tree/v0.22.1/references/segmentation) · [PyTorch 2.7 AMP](https://docs.pytorch.org/docs/2.7/notes/amp_examples.html)
