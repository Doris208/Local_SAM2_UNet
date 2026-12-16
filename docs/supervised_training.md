# SAM2-UNet 全监督多类别训练

`train.py` 读取实验、模型和数据集 JSON，构建 Train、Val Dataset 与 PyTorch DataLoader，再以有效数据配置中的 `num_classes` 构建 SAM2-UNet。Vaihingen 默认使用五类监督，Train、Val、Test 在加载原始索引 GT 时将 Clutter 从 `5` 映射为 `255`。三个预测头各输出五个通道。[数据加载接口](rs_domain_protocol.md) · [模型接口](#模型接口)

## 模型接口

SAM2-UNet 使用 SAM2 Hiera Large 提取四级特征。每个 Hiera Block 前的 Adapter 由 `prompt_learn` 学习特征残差，四个 RFB 统一解码侧的通道数，U-shaped Decoder 通过 `up1`、`up2` 和 `up3` 逐级融合跳跃连接。`up4` 保留注册、权重键和优化器顺序，forward 不调用。模型输入为影像张量，可直接用于无人工提示的分割。[原版 SAM2-UNet](https://github.com/WZH0120/SAM2-UNet)

### 权重和参数

`SAM2UNet(checkpoint_path=None, num_classes=1)` 保留旧的第一个位置参数。指定的 `checkpoint_path` 由 `build_sam2` 按原有流程严格加载，使用 `sam2_hiera_l.yaml` 和原版 SAM2 Hiera Large 预训练文件 `sam2_hiera_large.pt`。构建后保留 Hiera trunk 并先冻结其原始参数，再包装 Adapter，使新增的 `prompt_learn` 可训练。RFB、Decoder 和三个预测头按各自模块定义初始化并参与微调。反向梯度可以穿过原始冻结 Block 传给 Adapter。

原始 SAM2 预训练权重用于初始化 Hiera。默认 Vaihingen 模型的 `head`、`side1` 和 `side2` 各输出五个通道。加载项目多类别 Checkpoint 时，用历史有效配置中的 `num_classes` 构建对应模型并使用 `strict=True`。

### 输入、输出与下游接口

| 接口 | 约定 |
| --- | --- |
| 输入 | 浮点 `[B, 3, H, W]`。Vaihingen 通道依次为 NIR、Red、Green，由调用方完成预处理 |
| 类别数 | 正整数 `num_classes`。旧调用默认 `1`，多类别调用显式传入数据集配置中的类别数 |
| 输出顺序 | `(out, out1, out2)` 对应主头、`side1`、`side2` |
| 输出张量 | 三个 `[B, C, H, W]` 原始浮点 logits，双线性插值到输入尺寸，`align_corners=False` |

现有 Hiera Large 的位置编码要求 `ceil(H/4)` 和 `ceil(W/4)` 都是 8 的倍数。352、512 和 1024 均满足，两轴可分别选取有效尺寸。

监督目标为 `torch.long [B,H,W]`，三头 CE 忽略 255。远端可选 [UDA 短跑](uda_training.md#远端短跑) 在首个成功步检查原 Hiera 冻结与 eval、Adapter 训练状态、三个预测头和解码路径的梯度。

## 配置与训练

路径相对于仓库根目录解析。CLI 显式覆盖实验 JSON，数据路径和 Hiera 权重路径可从实验 JSON 或各自引用的配置继承。输出目录依次采用 CLI `--work-dir`、实验 JSON 的 `work_dir`、`work_dir_root/name`。JSON 中的 `work_dir` 可省略或设为 `null`，`name` 缺省时使用配置文件 stem。Baseline 默认目录为 `/root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512`。目标目录已有内容时，启动会报错并提示选择新目录。`--batch-size` 调整 Train，原始 tile 验证固定使用 Val batch size 1。[实验配置](../configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json)

| 项目 | 默认值 |
| --- | --- |
| 训练 | 200 Epoch，batch size 4，4 workers，pin memory，`drop_last=false` |
| 输入 | Train 512×512 在线增强，Val 1024×1024 原始 Patch |
| 优化器 | AdamW，LR `0.0006`，weight decay `0.01`，betas `(0.9, 0.999)` |
| 调度 | Epoch-based CosineAnnealingLR，`eta_min=1e-7` |
| 深监督 | 主头、side1、side2 的 CE 权重分别为 `1.0`、`0.4`、`0.4` |
| 精度 | CUDA BF16，可显式选择 `fp32` 或 `fp16` |
| 验证 | 每轮完整 Val，batch size 1，BF16 Whole，每张 1024×1024 Patch 一次前向，按 tile mIoU 选 best |
| 随机性 | Seed 2026，Train shuffle，Val 按 tile 分组，cuDNN benchmark 和确定性算法默认关闭 |

原始 Hiera Large 初始化沿用 02B。每轮恢复训练状态时保留原始 Hiera 的 eval 状态，使梯度经冻结 Block 回传到可训练 Adapter。AdamW 接收 `requires_grad=True` 的参数，运行配置记录总参数、可训练与冻结参数，以及保留且未参与前向的 `up4`。BF16 要求显卡原生支持。FP16 使用 GradScaler，并记录梯度溢出跳步。正式入口要求 CUDA。

203 张训练 Patch 每轮组成 51 个 Batch，200 轮共计划 10,200 个 Batch。启动日志与 `run_config.json` 记录 `runner.max_epochs`、`steps_per_epoch` 及按两者乘积计算的 `planned_train_batches`。实际进度与更新次数分别由 `global_iter`、`optimizer_updates` 及跳步字段记录。对比组与消融组按各自数据集的实际 Batch 数统一预算。

Train 按配置执行标签映射、随机缩放、必要补边、SmartCrop、翻转、整数倍旋转、影像亮度与对比度扰动、归一化，输出固定 512×512 张量。正式新 Baseline 从原始 Hiera Large 预训练权重初始化，以 Val mIoU 选 Best，再做独立 Test。[在线增强及坐标说明](rs_domain_protocol.md)

每个分支以 FP32 对有效像元的 CE 求和，使用有效像元数做分母，整轮沿用同一归约。全 ignore Batch 跳过前向和优化器更新。有限 Loss 的 FP16 溢出 Batch 计入像元 Loss 和 crop 指标，并单独计入跳步。整轮无更新时退出。余弦调度在每次成功训练的 Epoch 后更新一次。硬件和 PyTorch 版本的变化可能改变浮点结果。

## 独立验证与指标

验证使用 `eval()`、`inference_mode()` 和配置指定的 CUDA 精度。默认 Whole 将完整的 `[1,3,1024,1024]` 输入送入一次前向，得到三个 `[1,5,1024,1024]` Logits。显式选择 `evaluation.inference_mode: "slide"` 时才使用 `crop_size` 和 `stride`，可通过更小的步长设置重叠窗口，再以 FP32 平均各分支 Logits。验证使用原尺寸 Patch，遇到 Val Resize 配置会报错。三分支 CE 记录为 `val_patch_*`，重叠离线 Patch 会重复贡献 Loss。

按原始 tile ID 排序后，CPU 一次累计一幅 tile 的主头 Logits，重建映射后的索引 GT，检查重叠 GT 逐像元一致以及整幅覆盖，然后对平均 Logits 执行 Argmax。默认混淆矩阵为 5×5，行是 GT，列是预测，每个原始有效像元计一次。GT 为 `255` 的像元从 Loss 和评价中排除。汇总提供 OA（aAcc）、mIoU、mF1、mAcc 和 mPrecision，逐类提供 IoU、F1、Precision、Recall 及 GT 支持像元数。零分母记为 JSON `null` 或 CSV 空值，并从对应宏平均排除。验证没有任何有效像元时 mIoU 为 `null`，无法更新 best。

## Checkpoint 与恢复

- `latest.pth` 在每个完整 Epoch 后原子更新，包含模型、AdamW、Scheduler、适用的 GradScaler、Epoch、全局迭代和更新数、当时最佳状态、有效配置及随机状态。随机状态包含 Python、NumPy、PyTorch CPU、当前 CUDA 设备和两套 DataLoader generator。
- `best_mIoU_epoch_<epoch>.pth` 仅在原始 Val tile mIoU 严格提高时保存，包含模型和训练／数据协议。例如 `best_mIoU_epoch_35.pth` 对应第 35 轮。新权重原子保存并更新元数据后，才移除本次运行管理的上一份 Best。分数相同保留较早的 Epoch。磁盘检查为临时写入保留空间。
- `--resume-from` 接收可信的本项目 `latest.pth` 或旧实验的 `checkpoints/last.pth`，并要求显式指定新 `--work-dir`。恢复前核对原定总 Epoch、优化器和调度、精度、种子、批量配置、模型和类别信息，以及划分清单和 Patch 清单摘要。采用 `weights_only=True` 读取，从下一个完整 Epoch 续训。根据恢复权重记录的最佳 Epoch 查找 `best_mIoU_epoch_<epoch>.pth`，兼容同目录的 `best_mIoU.pth` 和 `best.pth`。继承到新实验时统一按 Epoch 命名。若最佳 Epoch 就是恢复权重的 Epoch，可直接从恢复权重重建 Best。旧实验续训需使用与 Checkpoint 匹配的原配置和验证模式。
- 新五类实验从 `sam2_hiera_large.pt` 初始化。Checkpoint 的 `metadata` 和 `identity` 会记录实际源标签协议及映射。历史六类权重继续使用同协议的历史配置和原数据。

## 实验产物

| 目录 | 内容 |
| --- | --- |
| 实验根目录 | `source_<配置文件名>`、`<配置文件名>`、`YYYYMMDD_HHMMSS.log`、`latest.pth`、`best_mIoU_epoch_<epoch>.pth`、`checkpoint_meta.json` |
| `configs/` | `dataset_config.json`、`model_config.json`、`split_manifest.json` |
| `logs/` | 窗口耗时和跳步 `train_steps.jsonl`、`train_epochs.csv`、`per_class_metrics.csv`、`val_confusion.jsonl`、`run_config.json`、`environment.json`、`summary.json` |
| `visualizations/epoch_NNN/<stem>/` | 固定 Val Patch 的 `input.png`、`gt.png`、`prediction.png` |

完整有效配置直接保存在实验目录，与 `latest.pth` 同级。例如，Vaihingen 默认保存至 `/root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512/vaihingen_irrg_hiera_l_512x512.json`。`work_dir` 表示这个实验目录本身。有效配置包含 CLI 覆盖后的参数，完整内嵌 `dataset_config` 和 `model_config`，包括实际使用的 `data_root` 和 `pretrained_checkpoint`。`source_<配置文件名>` 保留原始输入，`configs/` 仍保存两份子配置和划分清单。日常实验 JSON 可以继续引用仓库子配置。模型配置中的 `num_classes_source` 是来源说明，训练和测试都从有效 Dataset 配置读取类别数量。

重新训练、测试或续训时可直接传入实验根目录下的有效配置。旧版有效配置若仍使用路径引用，会从其所在实验的 `configs/` 读取子快照。识别依据包括同名 `source_` 备份、运行记录，以及有效配置保存的绝对运行路径与当前实验目录的对应关系。缺少所需的子快照时会报告缺失路径。`source_` 文件按原始输入解析。有效配置保存的是参数和路径，仍需提供对应的实际数据、清单和权重。

缺少新增强字段的历史快照沿用原裁剪、翻转及随机数调用顺序。100 Epoch、LR `5e-4` 的历史实验可用其原有效配置执行独立 Test，或在满足原计划剩余 Epoch 和 Checkpoint 协议校验时续训。

`environment.json` 保存实际 Git commit 和关键源码的 SHA-256，Git 信息不可用时记录为 `unavailable`。`checkpoint_meta.json` 和 `summary.json` 用 `best_checkpoint`、`best_checkpoint_epoch` 和 `best_checkpoint_miou` 记录已发布的最佳权重路径、Epoch 及原始精度 mIoU。训练日志在保存或继承 Best 时同时显示这三项。

`run_config.json` 的 `validation_protocol` 记录推理模式、输入尺寸、batch size、精度和 tile 融合开关。`summary.json` 记录 running、completed、failed 或 interrupted。

### 训练与验证日志

主日志同时写入控制台和实验根目录的 `YYYYMMDD_HHMMSS.log`。每隔 `logging.interval` 步（正式配置为 10）及每轮末尾输出一次，即使最后一个区间未满。文本文件的常规迭代行末尾还记录 `global_iter`。全 ignore 和 FP16 梯度溢出跳步以 `WARNING` 提示，NaN、Inf、CUDA OOM 等训练或验证失败以 `ERROR` 记录。

| 字段 | 统计口径 |
| --- | --- |
| `lr` | 当前 Epoch 使用的学习率，以科学计数法显示，尾数保留三位小数。 |
| `eta` | 按已完成迭代和训练耗时估算剩余训练时间，使用 `timedelta` 格式。独立验证及 Checkpoint 写入耗时不计入。 |
| `time` | 迭代行记录最近日志区间内每步平均墙钟耗时，沿用日志边界的 CUDA 同步。Epoch 汇总记录对应训练或验证阶段的总耗时。单位为秒，保留三位小数。 |
| `data_time` | 日志区间内主进程等待 DataLoader 返回 Batch 的平均时间。单位为秒，保留三位小数。 |
| `memory` | 当前训练或独立验证阶段的 PyTorch CUDA 峰值 allocated 显存，单位 MiB，以整数显示。训练迭代显示该阶段截至当前的峰值。 |
| `loss_main`、`loss_aux1`、`loss_aux2`、`loss` | 迭代行将区间内各头 CE sums 除以区间内有效像元总数。训练汇总使用整轮有效像元，验证汇总的 `loss` 使用 `val_patch_loss`。总 Loss 沿用配置中的 `loss.head_weights`。 |
| `train_crop_OA` | 整轮训练 Crop 混淆矩阵的 OA。 |
| `mIoU`、`mF1`、`mAcc`、`OA`、`mPrecision` | 原始 Val tile 融合后的去重指标。验证后同时输出各有效类别的 IoU、F1、Precision、Recall 和 Support 表。 |

文本 Loss 和评价指标保留四位小数，指标沿用 0–1 口径，无定义的指标或无有效像元的 Loss 显示 `N/A`。`Best mIoU` 在原始精度的 Val tile mIoU 严格提高时输出。JSONL、CSV、`summary.json` 和 Checkpoint 元数据保留原始精度，未定义的值写作 JSON `null` 或 CSV 空值。

`train_steps.jsonl` 的 `loss*` 仍为记录点当前 Batch 的 Loss，新增 `window_loss`、`window_loss_main`、`window_loss_aux1`、`window_loss_aux2` 记录区间平均值。已有全局迭代、Batch 大小、有效像元、跳步、耗时和 allocated／reserved 显存诊断字段继续记录。`train_epochs.csv` 保留三个验证分支 Loss、独立验证耗时及显存峰值。`peak_allocated_mib` 和 `peak_reserved_mib` 仍取训练与验证阶段的最大值。

固定样本的 `input.png`、`gt.png` 和 `prediction.png` 共用原始 Patch 的 1024×1024 像元网格。预测图逐像元取主头 Argmax，再用 02A 的 RGB palette 着色。同一次 Whole 前向的输出用于三分支 CE、预测图和原始 tile 融合。

## 远端调用

```bash
cd /root/projects/Local_SAM2_UNet
conda activate doris
python train.py configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json
```

一轮 Smoke Test 使用独立输出目录。

```bash
bash train.sh --epochs 1 --work-dir /root/shared-nvme/experiments/sam2_unet/smoke_vaihingen
```

从历史实验的有效配置重新训练时，用 `--work-dir` 指定新的实验目录。

```bash
experiment=/root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512
python train.py "$experiment/vaihingen_irrg_hiera_l_512x512.json" \
  --work-dir /root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512_repeat
```

`bash train.sh` 使用同一配置，CLI 参数可用于调试或特殊实验。续训示例中的原实验需有尚未完成的 Epoch。Batch size 4 的显存占用和正式训练稳定性需在远端验证。CUDA 显存不足时会报错并记录失败状态。

```bash
python train.py /path/to/parent/experiment.json \
  --resume-from /path/to/parent/latest.pth --work-dir /path/to/new_run
```

## 独立 Test 与 Patch 预测导出

在远端项目目录的 `doris` 环境中，使用训练保存的有效配置和 `checkpoint_meta.json` 记录的最佳权重运行独立 Test。

```bash
experiment=/root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512
best="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$experiment/checkpoint_meta.json")"
bash test.sh "$experiment/vaihingen_irrg_hiera_l_512x512.json" \
  "$best" \
  --eval mIoU \
  --show-dir "$experiment/preds"
```

`test.sh` 将参数传给 `test.py`，一次运行即可输出与 Val 同口径的完整指标和预测图。`--show-dir` 省略时默认使用权重所在实验的 `preds/`，输出目录须为空或尚未创建。若目录已有结果，指定另一目录。`test.py` 接收原 `best_mIoU.pth` 和按 Epoch 命名的项目 Best 权重，以 `weights_only=True` 读取并严格加载 `model_state_dict`。测试会校验 Checkpoint 的模型与数据协议、类别、调色板、归一化、原始切片、划分清单及 Patch 元数据 SHA-256。历史二分类推理使用 `test_binary.py` 或 `test.py --checkpoint ...`，历史二分类评价使用 `eval.py` 或 `eval.sh`。

Test 加载带索引 GT 的 `test` split，按 Tile ID 和 Patch stem 排序。Vaihingen 采用 IRRG、BF16、Batch Size 1，对每个原生 1024×1024 Patch 执行一次 Whole 前向。三个头按配置权重计算 Patch Loss，有效像元来自全部 Patch，重叠像元可以重复贡献 Loss。主头 FP32 Logits 按原始坐标在内存中融合，每个 Tile 经一次 Argmax 后以映射后的原始有效像元累计混淆矩阵。全局指标从所有 Tile 的合计混淆矩阵计算。

每幅 Tile 的最终预测按原始窗口裁回 Patch，文件 stem 与输入和 GT 对应。PNG 为按配置 palette 映射的 RGB 纯色图，TIFF 为单通道 uint8 类别索引。原 GT 中的 ignore 像元仍保存模型预测的类别。每幅 Tile 导出和统计后释放该 Tile 的数组。

```text
preds/
  .sam2unet-run
  YYYYMMDD_HHMMSS.log
  target_prediction/<patch_stem>.png
  target_prediction_index/<patch_stem>.tif
  logs/
    summary.json
    per_class_metrics.csv
    per_tile_metrics.csv
    confusion_matrix.csv
    confusion_matrix.png
    run_config.json
    environment.json
```

每 10 个 Patch 及最后一个短区间记录进度，`time` 和 `data_time` 分别是区间的每 Patch 平均墙钟耗时和主进程平均等待读取耗时，单位为秒。最终 `Test loss` 为 Patch Loss，后续指标为去重后的 Tile 指标。`summary.json` 分别记录 CUDA 前向事件累计时间、含读取和导出的测试墙钟时间、含初始化与指标输出的完整运行时间，以及 CUDA peak allocated 和 reserved 显存（MiB）。CSV 和 JSON 保留原始精度，混淆矩阵以 GT 为行、预测为列。任何样本或导出错误都会终止此次运行，正式结果以 `status=completed` 为准。

`confusion_matrix.png` 使用同一份全局混淆矩阵绘制，格内标注原始像元数和按 GT 行归一化的百分比，无有效 GT 像元的行标为 `N/A`。绘图使用 Matplotlib，无需图形界面。

正式五类 Vaihingen 验收应见 6 幅 Test Tile（Area 8、20、24、32、35、37）、57 个 Patch，两个预测目录分别有 57 个 PNG 和 57 个 TIFF。Val 和 Test 的去重有效像元预期分别为 38,765,405 和 28,143,055。逐 Tile 有效像元数之和应等于全局混淆矩阵计数之和。

## 参考实现

- 训练增强参考 GeoSeg 的离散 RandomScale、SmartCropV1、Vaihingen 上的 RandomRotate90、LoveDA 上的翻转与亮度对比度扰动，以及 UNetFormer 配置中的 AdamW 参数。项目基于现有 Pillow、NumPy 和 PyTorch 独立实现。[GeoSeg 变换](https://github.com/WangLibo1995/GeoSeg/blob/main/geoseg/datasets/transform.py) · [GeoSeg Vaihingen 配置](https://github.com/WangLibo1995/GeoSeg/blob/main/config/vaihingen/unetformer.py) · [UNetFormer](https://arxiv.org/abs/2109.08937)
- PSSAL-DA 和 MMSegmentation 的同步 Resize、RandomCrop 的 `cat_max_ratio` 与 ignore 过滤、PhotoMetricDistortion 的亮度与对比度实现提供算法参考。卫星影像增强、旋转鲁棒性与跨域建筑提取研究提供几何变换、光谱保真和跨任务验证的背景。[PSSAL-DA](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/pipelines/transforms.py) · [MMSegmentation](https://github.com/open-mmlab/mmsegmentation/blob/v0.16.0/mmseg/datasets/pipelines/transforms.py) · [AAAI 2025](https://doi.org/10.1609/aaai.v39i27.35028) · [旋转鲁棒性](https://doi.org/10.3390/s26175674) · [跨域建筑提取](https://doi.org/10.3390/rs18081176)
- 沿用原有 `train.py` 的 Epoch 循环、冻结模块混合状态、AdamW、余弦调度和固定样本记录，以及 `utils/logging_utils.py` 的运行目录保护和原子保存。[原版 SAM2-UNet train.py](https://github.com/WZH0120/SAM2-UNet/blob/main/train.py)
- PSSAL-DA 的 `tools/train.py`、`tools/test.py` 和 `mmseg/apis/train.py` 提供配置和类别元信息参考。参考损失、累积指标、独立验证、默认运行与调度配置，以及 Checkpoint 空间和恢复校验。[训练入口](https://github.com/Doris208/PSSAL-DA/blob/main/tools/train.py) · [CE](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/models/losses/cross_entropy_loss.py) · [指标](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/core/evaluation/metrics.py) · [评价 Hook](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/core/evaluation/eval_hooks.py) · [Checkpoint 策略](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/utils/checkpoint_policy.py) · [恢复计划](https://github.com/Doris208/PSSAL-DA/blob/main/tools/doris_checkpoint_plan.py)
- 独立 Test 的配置与权重入口、`--eval` 与 `--show-dir` 参考 PSSAL-DA 和 HRDA。原尺寸推理及纯色 `target_prediction` 导出参考 PSSAL-DA 的分割器和测试 API。评价借鉴其忽略像元及全数据集累积方式，具体指标复用本项目的 `MulticlassConfusion`。[PSSAL-DA 测试入口](https://github.com/Doris208/PSSAL-DA/blob/main/tools/test.py) · [纯色预测导出](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/apis/test.py) · [独立数据集评价](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/custom.py) · [HRDA 测试入口](https://github.com/lhoyer/HRDA/blob/master/tools/test.py)
- 实验根目录解析、配置快照和时间戳日志借鉴 PSSAL-DA 的 `tools/train.py`、默认运行配置和实际 HRDA 实验配置。滚动 `latest.pth`、按 mIoU 保存 best 及目录和续训校验参考其 Checkpoint 工具，保存周期沿用本项目的 Epoch。[默认运行配置](https://github.com/Doris208/PSSAL-DA/blob/main/configs/_base_/default_runtime.py) · [实验配置](https://github.com/Doris208/PSSAL-DA/blob/main/configs/hrda/goji26IRRG2goji30RGB_hrda_3vi_proto_struct_edge.py) · [滚动与最佳权重](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/utils/doris_checkpoint.py)
- 日志显示参考 `PrecisionLoggerHook` 的进度、学习率、ETA、耗时、allocated 峰值和字段筛选，以及文本与原始精度结构化记录的独立输出。沿用 Python logging 的控制台和文件 Handler，间隔由本项目 JSON 配置指定。[PrecisionLoggerHook](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/utils/precision_logger.py) · [Logger](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/utils/logger.py) · [默认运行配置](https://github.com/Doris208/PSSAL-DA/blob/main/configs/_base_/default_runtime.py)
- 参考 PSSAL-DA 和 HRDA 的 `encoder_decoder.py` 实现窗口边界对齐、Logits 与 `count_mat` 累积。HRDA 的 `tools/train.py`、`mmseg/apis/train.py` 和 `configs/_base_/` 提供配置快照与独立验证结构参考。本项目以原生 PyTorch 实现三头累加及 tile 重建。[PSSAL-DA](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/models/segmentors/encoder_decoder.py) · [HRDA](https://github.com/lhoyer/HRDA/blob/master/mmseg/models/segmentors/encoder_decoder.py)
- GeoSeg 的 `train_supervision.py` 供逐类别报告参考。本项目的五类协议在 Dataset 加载时完成映射，以有效类别数构建输出头和混淆矩阵。Torchvision v0.22.1 的 `references/segmentation/train.py`、`utils.py` 提供 AMP 状态和整数混淆矩阵参考。[GeoSeg](https://github.com/WangLibo1995/GeoSeg/blob/main/train_supervision.py) · [Torchvision](https://github.com/pytorch/vision/tree/v0.22.1/references/segmentation) · [PyTorch 2.7 AMP](https://docs.pytorch.org/docs/2.7/notes/amp_examples.html)
