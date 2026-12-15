# SAM2-UNet 双域数据接口

03-B 只构建数据流。八个方向使用同一套原生 PyTorch 数据接口。默认工程目录为 `/root/projects/Local_SAM2_UNet`，远端环境为 `doris`。02H 的根目录训练、测试入口和原 JSON 继续独立使用。

## 方向配置和命令

遵循 [PSSAL-DA 的配置布局](https://github.com/Doris208/PSSAL-DA/tree/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda)。文件名为 `<源域><大写光谱>2<目标域><大写光谱>_sam2_unet.py`。数字 2 表示从左向右迁移。`goji26` 对应 ZN_26，`goji30` 对应 HN_30。编号只用于论文和日志。每个文件单独定义 `task_id`、`name`、`name_dataset` 和 `data.train.source/target`。

| 编号 | 源域 | 目标域 | 方向文件 |
|---|---|---|---|
| A1 | vaihingen IRRG | potsdam IRRG | [vaihingenIRRG2potsdamIRRG_sam2_unet.py](../configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py) |
| A2 | potsdam IRRG | vaihingen IRRG | [potsdamIRRG2vaihingenIRRG_sam2_unet.py](../configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py) |
| A3 | vaihingen IRRG | potsdam RGB | [vaihingenIRRG2potsdamRGB_sam2_unet.py](../configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py) |
| A4 | potsdam RGB | vaihingen IRRG | [potsdamRGB2vaihingenIRRG_sam2_unet.py](../configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py) |
| C1 | HN_30 IRRG | ZN_26 IRRG | [goji30IRRG2goji26IRRG_sam2_unet.py](../configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py) |
| C2 | ZN_26 IRRG | HN_30 IRRG | [goji26IRRG2goji30IRRG_sam2_unet.py](../configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py) |
| C3 | ZN_26 IRRG | HN_30 RGB | [goji26IRRG2goji30RGB_sam2_unet.py](../configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py) |
| C4 | ZN_26 RGB | HN_30 RGB | [goji26RGB2goji30RGB_sam2_unet.py](../configs/sam2_unet/goji26RGB2goji30RGB_sam2_unet.py) |

`_base_` 只引用同组的 [uda_isprs.py](../configs/_base_/datasets/uda_isprs.py) 或 [uda_goji.py](../configs/_base_/datasets/uda_goji.py)。支持一层 Python 字面量赋值，禁止执行自定义代码。相对配置路径按工程根定位，基文件相对方向文件解析。每条命令只读所指定方向及其基文件。`--list` 才枚举全部基线。

```bash
python tools/inspect_uda.py --list
python tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py --mode ema --plan
python tools/inspect_uda.py configs/sam2_unet/goji26RGB2goji30RGB_sam2_unet.py --mode ema --plan
```

`--plan` 和分组脚本只展示路径、视图、种子和模式，无需数据、PyTorch 或 GPU。组脚本从任意工作目录启动，按文件中列出的顺序运行，失败即止。

```bash
bash scripts/inspect_isprs.sh
bash scripts/inspect_goji.sh
bash scripts/inspect_isprs.sh source_only
bash scripts/inspect_goji.sh source_only
```

## 访问范围

数据挂载默认为 `/root/shared-nvme/datasets`。显式 `--datasets-root` 或 Python 参数 `datasets_root` 同时覆盖两侧，优先于基文件和成品 JSON 的部署根。可改为 `/shared-nvme/datasets`，不混用挂载。相对成品路径如下。

| 域 | 成品根 | 源配置 | 作为目标时的唯一索引来源 |
|---|---|---|---|
| vaihingen | `vaihingen/processed` | 工程内 `configs/datasets/vaihingen.json` | 从 `img_dir/train` 文件名和影像头在内存派生 |
| potsdam | `potsdam/processed` | `metadata/<view>.json` | `metadata/train_images_<view>.jsonl` |
| ZN_26 | `mydataset/processed/26` | `metadata/<view>.json` | `metadata/train_images_<view>.jsonl` |
| HN_30 | `mydataset/processed/30` | `metadata/<view>.json` | `metadata/train_images_<view>.jsonl` |

- IRRG 为 NIR、Red、Green，目录为 `img_dir`。RGB 为 Red、Green、Blue，目录为 `rgb_dir`。保持原始存储顺序。Vaihingen 仅 IRRG。
- ISPRS 五类依次为 impervious_surface、building、low_vegetation、tree、car。NGMSeg 五类依次为 goji、vegetation、building、water、road。各组独立，源监督 ID 为 0–4 或 255。源标签映射和尺寸来自选定配置。NGMSeg 使用成品确认的 raw 或 reduced 编码。
- 源端只构建 Train 和 Val。读取所选影像目录与 `ann_dir` 下的 train、val，使用 `metadata/patch_metadata.csv` 和 `metadata/split_manifest.json`。沿用 02H 监督变换。源 Val 原生大小，按 Tile 和 stem 排序，batch 为 1。
- `source_only` 只保留目标名称和静态路径信息，不访问目标目录。`ema` 的目标只读上表中的清单来源及选中 Train 影像。不会访问标签、统计、监督配置、其他视图、指数、Val、Test 或原始资料。目标缺清单就报错。旧监督 Dataset 的 Train 标签要求保留。
- 每次目标取样解码一次。ISPRS 共享均匀随机 512×512 裁剪，NGMSeg 使用清单原生尺寸。尺寸须满足 Hiera 的 `ceil(H/4)` 和 `ceil(W/4)` 均可被 8 整除。裁剪超过影像范围时只在右下填充，归一化后的填充值为零。真实像元包括黑色均有效，只有填充区为 False。
- `weak` 保持几何结果，`strong` 在归一化前以 0.25 概率对三通道共用一个对比度和亮度。两者幅度均为 0.1。可在公共策略中设 `prob=0` 关闭或设 `prob=1` 强制。两路各除以 255，再以均值 [0.485, 0.456, 0.406] 和标准差 [0.229, 0.224, 0.225] 归一化一次。EMA 教师使用 weak，学生使用 strong。几何掩膜与教师置信度共同筛选像元，类别 0 有效。

## 03-C 与 03-D 共用接口

```python
from uda.config import load_config
from uda.data import build_train_stream

task = load_config("configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py")
options = dict(mode="source_only", seed=2026, source_batch_size=1,
               target_batch_size=1, num_workers=0, pin_memory=False)
stream = build_train_stream(task, **options)
batch = next(stream)
assert batch["target"] is None
source = batch["source"]
source_val_loader = stream.source_val_loader
resume_data = stream.state_dict()  # 加入后续训练 Checkpoint

restored = build_train_stream(task, **options)
restored.load_state_dict(resume_data)
next_batch = next(restored)

options["mode"] = "ema"
dual_stream = build_train_stream(task, **options)
pair = next(dual_stream)
weak, strong, valid = (pair["target"][k] for k in ("weak", "strong", "valid_mask"))
```

| 字段 | 批次内容 |
|---|---|
| `source.image` 和 `source.label` | float32 [Bs,3,Hs,Ws] 和 int64 [Bs,Hs,Ws] |
| `source.meta` | 监督 Dataset 原字段，包括 stem、ignore_pixels、tile_id、tile_shape、window |
| `target` | 仅源模式为 None，双域模式为以下三个张量及 meta |
| `target.weak` 和 `target.strong` | 两个 float32 [Bt,3,Ht,Wt] |
| `target.valid_mask` | bool [Bt,Ht,Wt] |
| `target.meta` | dataset、domain、view、sample_id、tile_id、source_window、crop_bbox、pad_bottom_right 和光度参数 |

两侧分别组批，保留尾批。每次调用各取一批，用尽的一侧独立换轮。排列由角色、种子、轮次决定，按排列位置派生样本随机种子。源 Val 使用独立生成器。worker 返回 CPU 张量，调用端可启用 `pin_memory=True` 并在主进程执行 `.to(device, non_blocking=True)`。

`state_dict()` 返回 identity、delivered 和各角色下一批的 epoch、batch。只记录已交付批数，预取不会提前推进。源身份保留标签映射、输入策略、空间记录哈希、种子、批量和 worker 数。A1/A3、C2/C3 在其余参数相同时分别共享源身份。双域另含排序后的目标纯影像记录哈希与增强策略。完整状态还校验方向与模式，不能把仅源状态直接恢复成双域状态。迁移挂载目录不改变数据身份。03-C 须另存优化器成功步数、模型和训练随机状态。

- 对 `batch["source"]` 调用 02H 的 `batch_valid_pixels`。全 Ignore 时按原协议跳过更新，数据批次仍已消费。
- 用 `DeepSupervisionCE.sums(outputs, source["label"])` 和 `.objective(sums, valid_pixels)` 对接三分支输出，先将源张量放到模型设备。
- 用 `evaluate_tiles(model, stream.source_val_loader, criterion, device, cfg)` 做源 Val 选权。后续如需源侧协议，可使用 `stream.source_config`、`stream.source_train` 和 `stream.source_val`。不对目标调用监督协议函数。

## 可选的远端取批示例

仅在定位接口时使用。以下命令不会实例化模型、更新教师或启动训练。请求 CUDA 时若无法使用就报错。本地可显式用 `--device cpu --datasets-root <本地挂载>`。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
python -B tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode source_only --batches 1 --num-workers 0 --device cuda
python -B tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode ema --batches 2 --num-workers 0 --device cuda
```

## 长期命名与后续入口

- [统一训练入口](uda_training.md) 使用 `python tools/train.py configs/sam2_unet/<方向>_sam2_unet.py`，按需追加 `--mode source_only` 或 `--mode ema`。EMA 的 `stream.target_size` 直接返回已建目标集长度。EMA 八方向独立训练。[独立评价](uda_evaluation.md) 用评价方向配置选择唯一 split，并由[基线管理](uda_baselines.md)核对实际训练来源。保留根目录原有训练与测试入口。
- 03-F 及后续创新消融沿用方向前缀和大写光谱，追加实际方法后缀，独立建配置，不改八份基线，不用隐式开关。
- 组脚本放在 `scripts/`，按小写下划线命名，逐项显式列出配置，失败即止。例如 `train_comparison_<实际预算>.sh` 和 `train_ablation_26irrg2_30rgb_<实际预算>.sh`。只在预算确定后写步数。避免只含任务编号或含义不清的名称。
- 后续实验目录使用 `/root/shared-nvme/experiments/sam2_unet/uda/<name_dataset>/<name>_<mode>/seed_<seed>/`。03-B 仅展示路径。预训练权重保留 `/root/shared-nvme/weights/sam2_hiera_large.pt`，后续训练沿用 CUDA 和 BF16 支持检查。
