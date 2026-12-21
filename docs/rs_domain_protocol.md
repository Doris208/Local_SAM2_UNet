# 遥感数据与八方向协议

默认复用已验收成品。训练和评价在 Linux GPU 环境运行，数据根为 `/root/shared-nvme/datasets`。数据视图和方向由配置选择，禁止根据文件夹名改变标签语义。

本轮只比较 A1、A3、A4、C1、C2、C3，每个方向从相同 Hiera 预训练权重独立训练 Source Only 和 UDA，各 15,000 次成功更新，共 12 组。A2、C4 仅保留方向配置。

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

`_base_` 只引用同组的 [uda_isprs.py](../configs/_base_/datasets/uda_isprs.py) 或 [uda_goji.py](../configs/_base_/datasets/uda_goji.py)。支持一层 Python 字面量赋值，禁止执行自定义代码。相对配置路径按工程根定位，基文件相对方向文件解析。单项检查只解析指定方向。分组计划见[跨域训练](uda_training.md)。

```bash
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode uda --plan
```

## 访问范围

数据挂载默认为 `/root/shared-nvme/datasets`。显式 `--datasets-root` 或 Python 参数 `datasets_root` 同时覆盖两侧，优先于基文件和成品 JSON 的部署根。可改为 `/shared-nvme/datasets`，不混用挂载。相对成品路径如下。

| 域 | 成品根 | 有标签视图配置 | 仅 UDA 目标 Train 的索引来源 |
|---|---|---|---|
| vaihingen | `vaihingen/processed` | 工程内 `configs/datasets/vaihingen.json` | 从 `img_dir/train` 文件名和影像头在内存派生 |
| potsdam | `potsdam/processed` | `metadata/<view>.json` | `metadata/train_images_<view>.jsonl` |
| ZN_26 | `mydataset/processed/26` | `metadata/<view>.json` | `metadata/train_images_<view>.jsonl` |
| HN_30 | `mydataset/processed/30` | `metadata/<view>.json` | `metadata/train_images_<view>.jsonl` |

- IRRG 为 NIR、Red、Green，目录为 `img_dir`。RGB 为 Red、Green、Blue，目录为 `rgb_dir`。解码按成品存储顺序，不做 BGR 转换。Vaihingen 仅 IRRG。
- ISPRS 五类依次为 impervious_surface、building、low_vegetation、tree、car。NGMSeg 五类依次为 goji、vegetation、building、water、road。各组独立，源监督 ID 为 0–4 或 255。源标签映射和尺寸来自选定配置。NGMSeg 使用成品确认的 raw 或 reduced 编码。
- 源域使用有标签 Train。源 Val 可以通过 `source_val` 单独诊断。Source Only 不加载目标 Train，UDA 只用上表的纯影像清单和对应 Train 影像。两种方法均禁止使用目标 Train 人工 GT 做优化、裁剪、筛选或混合。
- 所有方向均单独解析目标有标签视图。A1 读取 Potsdam 的 `metadata/irrg.json`、`img_dir/val` 和 `ann_dir/val`。目标 Val 使用原生窗口，按 tile 和 stem 排序，batch 为 1。仅按该方向 Target Val 全图全局 mIoU 选学生。目标 Val 人工标注参与模型选择。独立 Target Test 仅在完整组锁定后用于最终评价。
- 允许通过公共 patch_metadata、tile_manifest 和 split_manifest 核验 Train、Val、Test 原图或场景互斥。训练与选权不枚举或打开 Test 影像和 GT。验证与测试均不得进入训练统计、伪标签、混合或采样。缺失、跨划分冲突或视图不符时停止，不自动回退或重新划分。
- 目标 Train 每次只生成一个弱视图。ISPRS 复用源端缩放、翻转、旋转、轻光度策略，512×512 均匀随机裁剪，无类别约束。NGMSeg 保持原生几何。用全真足迹同步执行几何变换，填充位置为 False，真实黑色像元有效。
- 各视图按原通道顺序除以 255，以均值 [0.485, 0.456, 0.406] 和标准差 [0.229, 0.224, 0.225] 归一化。教师预测与混合使用同一弱图，强增强只对混合图执行。

### 批次与恢复

`uda.data.build_train_stream` 返回独立采样的训练流，训练器另建 `target_val_loader`。由训练器负责恢复学生、教师、优化器和随机状态。

| 字段 | 批次内容 |
|---|---|
| `source.image` 和 `source.label` | float32 [Bs,3,Hs,Ws] 和 int64 [Bs,Hs,Ws] |
| `source.meta` | 监督 Dataset 原字段，包括 stem、ignore_pixels、tile_id、tile_shape、window |
| `target` | 仅源模式为 None，双域模式为两个张量及 meta |
| `target.image` | float32 [Bs,3,Hs,Ws] |
| `target.valid_mask` | bool [Bt,Ht,Wt] |
| `target.meta` | dataset、domain、view、sample_id、tile_id、source_window、crop_bbox、pad_bottom_right 和光度参数 |

UDA 每轮按 SRCS 有放回抽取与源 Train 等量的样本，保留尾批。目标按独立种子逐轮打乱，每次取满实际 Bs，跨轮接续。源裁剪、目标变换、选类、强增强和可见块由种子与消费位置独立派生。

恢复以已交付源批数和两域样本数为准，保存源 epoch/batch、目标 epoch/offset/cursor 和 SRCS 身份。预取不改变游标。共享源域的不同方向分别选权。

## Vaihingen

本实验使用 33 幅分辨率为 9 cm 的 TOP 正射影像及同一 area 的 33 份 COMPLETE GT。影像 ZIP 的 `top/` 包含 33 幅 IRRG TIFF，`dsm/` 包含 33 幅高程 TIFF，`gts_for_participants/` 包含 16 份参赛标签。COMPLETE GT ZIP 的 33 份 TIFF 位于根目录，覆盖全部 TOP 影像。两份 ZIP 中重合的 16 份标签逐像元一致，统一使用 COMPLETE ZIP 作为标签来源。转换保留原始边界，不做腐蚀。

原始影像的三个 uint8 通道依次为 NIR、Red、Green。影像 TIFF 沿用此顺序及原像元值。`ann_dir/` 的单通道 uint8 TIFF 保存类别索引，供训练、验证与定量评价使用。Dataset 直接读取这些整数值，保持 `reduce_zero_label=false`。`ann_dir_rgb/` 的三通道 uint8 TIFF 用于 Input / GT / Prediction 对比和论文展示，与索引 GT 保持相同尺寸、文件名、裁剪坐标和类别语义。

| ID | 类别 | 官方 RGB |
| --- | --- | --- |
| 0 | impervious_surface | (255, 255, 255) |
| 1 | building | (0, 0, 255) |
| 2 | low_vegetation | (0, 255, 255) |
| 3 | tree | (0, 255, 0) |
| 4 | car | (255, 255, 0) |
| 5 | clutter | (255, 0, 0) |
| 255 | ignore | (0, 0, 0) |

RGB 转换逐色精确匹配，遇到未知颜色会报告 area、RGB 和像元数并终止。离线准备使用 `source_labels` 的官方六类编码，保留 Clutter、原有 ignore 和离线统计。默认五类实验由 Dataset 在线把 Clutter 映射到 `255`，所有输入像元仍参与图像特征提取。[PSSAL-DA 转换脚本](https://github.com/Doris208/PSSAL-DA/blob/main/tools/convert_datasets/vaihingen.py) · [PSSAL-DA ISPRS 数据集](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/isprs.py) · [PSSAL-DA 标签加载](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/pipelines/loading.py)

原始彩色 GT 使用 `source_labels.palette`，五类预测使用目标 `palette`。有效类别 `0–4` 在两套调色板中的颜色一致。验证脚本用源调色板逐像元核对原始 RGB GT，监督预览以黑色标记映射后的 ignore。[PSSAL-DA Goji 彩色标签转换](https://github.com/Doris208/PSSAL-DA/blob/main/tools/convert_goji_labels_to_rgb.py)

| 集合 | Area ID | Tile 数 | Patch 数 |
| --- | --- | ---: | ---: |
| Train | 1, 2, 3, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 26, 27, 28, 30, 31, 33, 34 | 20 | 203 |
| Val | 4, 15, 21, 22, 23, 29, 38 | 7 | 75 |
| Test | 8, 20, 24, 32, 35, 37 | 6 | 57 |

窗口为 1024×1024，常规步长为 768，常规相邻窗口重叠 256 像素。最后一行与最后一列对齐原图边缘，重叠可大于 256。影像与标签共用窗口，无离线缩放、归一化、拉伸或插值。原图任一边短于窗口尺寸时终止。`row` 和 `col` 从 0 开始，坐标 `(x1, y1, x2, y2)` 使用左闭右开区间，`x` 对应列，`y` 对应行。影像与标签由共同的 stem 配对，Vaihingen 的两侧文件均采用 `.tif`，如 `area1_0_0_1024_1024.tif`。

`preserve_source_format` 策略按影像与标签各自的来源后缀保存切片，支持 `.tif`、`.tiff` 和 `.png`。RGB GT 沿用索引 GT 的格式，TIFF 使用 Pillow 无压缩保存。本项目输出的是普通 TIFF，空间拼接依据源 tile 与窗口坐标，GeoTIFF 空间参考需在拼接阶段根据原图处理。TIFF 读写参考 PSSAL-DA 的 Goji 转换器。[PSSAL-DA Goji 转换脚本](https://github.com/Doris208/PSSAL-DA/blob/main/tools/convert_datasets/goji.py)

`datasets.build_dataset` 按配置构建原生 PyTorch Dataset。当前用真实 Vaihingen 数据验证了三通道 `uint8` IRRG 和单通道 `uint8` 索引 TIFF。加载器可配置 `.tif`、`.tiff` 或 `.png`，影像与标签各自指定后缀并按 stem 配对。数据路径、类别信息、同步变换与张量组织参考 PSSAL-DA，以 Pillow、NumPy 和 PyTorch 实现。[Dataset](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/custom.py) · [ISPRS 类别](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/isprs.py) · [同步变换](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/pipelines/transforms.py)

### Vaihingen 变换与张量

| Split | 在线处理 | 单样本 Image | 单样本 Label |
| --- | --- | --- | --- |
| Train | 离散随机缩放、必要补边、512×512 SmartCrop、翻转、旋转及亮度与对比度扰动 | `[3,512,512]` | `[512,512]` |
| Val、Test | 原尺寸、确定性加载 | `[3,1024,1024]` | `[1024,1024]` |

Image 保持 NIR、Red、Green 顺序，按配置将像元除以 255，再使用 ImageNet mean/std 归一化，返回 CPU `torch.float32`。默认 DataLoader 将 Image 组批为 BCHW，将 `torch.int64` Label 组批为 BHW。Val、Test 支持 `with_labels=False`，此时返回 `image` 和 `meta`，无需索引 GT 或 RGB GT 目录。

默认 Train 先校验并映射标签，再等概率选择 `0.75、1.0、1.25、1.5` 倍缩放。影像使用双线性，GT 使用最近邻。补边位于下方及右侧，影像以归一化均值对应的原始像元值填充，GT 以 `ignore_index` 填充。

SmartCrop 在同一 Patch 上检查至多 10 个窗口，优先接受至少有两类有效像元且最大类别占比不超过 `0.75` 的窗口。其余情况采用最后一个含有效像元的窗口。所有候选均为 ignore 时保留最后一个窗口，训练按现有逻辑跳过全 ignore Batch。

水平和垂直翻转各以 `0.5` 的概率执行。旋转以 `0.25` 的概率触发，在 `90°、180°、270°` 中等概率选择，要求输出为方形。光度增强以 `0.25` 的概率触发，三个波段共用同一组 `a∈[0.9,1.1]` 和 `b∈[-0.1,0.1]`。计算 `a×I+255×b` 后裁剪并舍入为 uint8，再归一化。Val、Test 采用原生 Patch。

Vaihingen 从 `patch_metadata.csv` 读取文件名、tile ID、尺寸及坐标，并与 `split_manifest.json` 和固定 area 分组交叉校验。`window`、`tile_shape`、`patch_shape` 保留原始物理坐标和尺寸，`input_shape` 记录模型输入。`crop_bbox` 和 `window` 均用左闭右开的 `[x1,y1,x2,y2]`。开启在线缩放时，`crop_bbox` 位于缩放并补边后的 Patch 坐标系。`meta.augmentation` 记录坐标系、实际尺度、缩放后 H/W、下方及右侧补边量、逆时针旋转角度和光度系数。翻转状态沿用 `horizontal_flip` 与 `vertical_flip`。

## Potsdam 和 NGMSeg 成品

[基础配置](../configs/datasets/)经 [view_config](../datasets/rs_views.py) 展开成六份可直接传入 `build_dataset` 的配置，包含实际数据根、通道、标签协议、归一化和原生尺寸。NGMSeg 必须使用已解析的配置。通用读取示例为 `build_dataset(config_path, split="val", with_labels=True)`。

各成品下 `img_dir`、`rgb_dir`、`ann_dir`、`ann_dir_rgb` 均按 train、val、test 分目录，依次为 IRRG、RGB、索引 GT、原色 GT。统一按 stem 配对，双视图共享 GT。根目录另有每行一个 stem 的 train.txt、val.txt、test.txt。metadata 包括以下记录。

- `split_manifest.json`、`tile_manifest.csv`、`patch_metadata.csv` 记录场景、来源、尺寸及半开坐标。唯一键包含 dataset、domain、tile_id 和窗口。x 是列，y 是行。clip_size 按 W、H，在线 crop_size 按 H、W。
- `files.csv` 记录各模态的相对路径、来源、文件 SHA-256、类型和尺寸。指数另外记录 NaN、Inf 和可读 NoData。侧车单独保存在 `sidecars/<split>/` 并关联原样本。
- `dataset_summary.json` 记录物理与监督协议、划分计数、清单哈希和核查提示。各 split 的 patch_valid_pixels 包含重叠，tile_valid_pixels 按恢复范围去重。`class_statistics.csv` 同时提供物理 ID、监督 ID 和两种计数。少量原窗对照位于 `metadata/previews/`。
- `train_images_irrg.jsonl` 和 `train_images_rgb.jsonl` 仅由各自 Train 影像文件名与头信息生成，不含 GT 路径、统计或筛选条件。Vaihingen 调用 `datasets.rs_views.train_images(config, root)` 在内存派生，不写其目录。该接口仅提供清单。现有监督 Dataset 仍拒绝 `train + with_labels=False`。

## Potsdam

从 `2_Ortho_RGB.zip`、`3_Ortho_IRRG.zip` 和指定 GT 包按整数行列对匹配。三组必须各有相同的 38 幅 6000×6000 TIFF。另需同目录的 `4_Ortho_RGBIR.zip` 和可解码 PackBits 的 tifffile、imagecodecs（只用于离线制备）。[ISPRS 说明](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx)定义 RGBIR 为 R/G/B/NIR。以同坐标四波段原图为参照，逐像元核对 RGB、NIR 及旧三通道包。现有旧包出现 NIR/G/B，缺少 R，不能通过单图换序恢复。只从四波段原图按 4、1、2 提取 IRRG，要求与 RGB 的 R、G 完全一致。未知组合或地理参考不匹配即停止。原图的配对统计保留在 `tile_manifest.csv`，不表示重建后的波段顺序。成品的来源、实际映射及摘要见 `metadata/irrg.json`、`metadata/files.csv` 和 `metadata/dataset_summary.json`。存在 GeoTIFF 或世界文件时记录并比对空间信息。按数值升序后用独立的 `random.Random(2026)` 打乱一次，依次分 23、8、7 幅。复用 Vaihingen 的原生 1024×1024 窗口、步长 768、末窗贴边及 TIFF 回读。每轴 8 个起点，末点 4976。每图 64 窗。按既定协议在分配后整幅排除 6_7、4_12，RGB、IRRG 和 GT 同步排除，其他图幅不重新分配。实际计数以已发布清单为准。源域 Train 使用 512×512 裁剪，Val/Test 为 Whole 原窗。

两城市按完整 GT 处理。Potsdam 的 COMPLETE 源自用户确认，程序单独记录真实文件名、成员、黑色像元、颜色直方图和回读结果。白、蓝、青、绿、黄、红、黑依次是 0–5、255。红色 Clutter 保存在物理 GT，只在读取时把 5 映射到 255。五个有效类别为不透水面、建筑、低矮植被、树、汽车。不做形态学处理或重采样。边界筛查统计每个窗口中宽 1–12 像元、两端为不同类别的水平黑色间隙，达到 100 处列出窗口供复核。该提示不能鉴定 GT 版本。预览并排保存 RGB 影像与原窗 GT，保留黑色不变。

## NGMSeg

只读 `mydataset/26`、`mydataset/30` 的既有 Patch。原 Train 中 26 的 `^2_`、30 的 `^4_` 分别迁入新 Test，其余留在 Train，Val 原样保留。旧 Test 全部排除，单列非 Val 项。公开划分推算 26 为 1/5/8/9、3/7、2，30 为 2/11、3/9、4。实际以源清单和前缀为准，差异报告，跨 split 场景冲突报错。

IRRG、RGB、索引 GT、ndvi_dir、ndre_dir、cire_dir 六模态必须齐全。其他完整配对栅格和已识别侧车随主键重分。可视化派生的 GT 逐像元核对，缺失时从索引精确重建。单通道 GT、影像和指数按字节复制并核对 SHA-256。三通道重复灰度 GT 仅在三个通道完全一致时提取。输入影像和监督索引遵守当前 uint8 接口，指数保留源类型和元数据。超出 Pillow 支持的科学 TIFF 仅在环境已有 tifffile 时尝试读取，否则明确报错。混合 TIFF 扩展名在共享影像文件名列中统一为 .tif，保留来源记录。

原始编码从 void 开始，0、255 对应黑色 Ignore，1–5 在线一次映射到 0–4，顺序为枸杞、其他植被、建筑、水体、道路。已经是 0–4、255 的数据使用独立恒等配置。原始值 5 可排除已减一协议，仅见 0–4 或 255 且无可信颜色证据时须人工确认。只有数值分布时无法发现所有可能的混编，编码有疑问时须回查来源。

以文件名原始窗口和已有清单校验真实宽高，不改尺寸、配准或重算指数。没有可靠原图尺寸时记录覆盖矩形推断及偏移；source_x1 等字段保留原坐标，x1 等字段相对该矩形左上角。逐带核查影像和 GT 覆盖及重叠。场景 ID 互斥不能证明地理范围互斥。每域仅有一个独立测试场景，解释结果时需注明局限。

## 按需检查成品

`tools/prepare_rs_datasets.py --verify-loader` 为独立只读模式，选项放在该标记之后。核对代表样本的原图、索引、RGB 标签和变换，检查 CPU 批次。非 Train 另查无标签批次。`--check-train-images` 比较纯影像清单，`--audit-datasets-root` 需显式指定 `--data-root` 和零 worker，在独立进程限制访问。可选 `--report`、`--preview` 指向成品外新文件。

```bash
python -B tools/prepare_rs_datasets.py --verify-loader --help
```

Potsdam 旧版 `processed.zip` 含错误的 IRRG，不能覆盖已修复的 `processed` 目录。同步时将修复的 `img_dir` 子目录与 `metadata/irrg.json`、`metadata/files.csv`、`metadata/dataset_summary.json` 配套使用。`band_source.splits` 仅列出已重建的划分，其他划分的 IRRG 将被拒绝加载。另行授权准备数据时，Vaihingen 使用 `tools/prepare_vaihingen.py` 和固定 area 清单。Potsdam 与 NGMSeg 使用 `tools/prepare_rs_datasets.py --datasets-root ROOT`，默认 `--inspect-only`，显式 `--prepare` 在同一文件系统暂存核对后发布，`--verify-only` 从原始输入独立复验。Potsdam 按实际完整标签包传 `--potsdam-label-zip`，各阶段保持 `--potsdam-exclude-tiles 6_7 4_12`。NGMSeg 保持原编码，必要时明确 `--ngmseg-label-encoding`。仅用 `--training-datasets-root` 传入部署挂载前缀，禁止覆盖已有成品。

## 参考与差异

- [PSSAL-DA 5207da9](https://github.com/Doris208/PSSAL-DA/tree/5207da941d0781b24525f129ee25b9d9b8aa7a94) 的 `tools/convert_datasets/goji.py`、`mmseg/datasets/goji_meta.py`、`goji.py`、`pipelines/loading.py`、`tools/convert_goji_labels_to_rgb.py` 和 `configs/hrda/pssalda_26irrg2_30rgb_ablation_common.py` 用于核对目录、命名、两种编码及颜色。这里独立留出 Test，目标影像清单不读 GT。
- [SSRS GLGAN](https://github.com/sstary/SSRS/tree/main/GLGAN) 的 `utils.py`、`GLGAN_PIRRG2VIRRG.py`、`GLGAN_PRGB2VIRRG.py`、`GLGAN_VIRRG2PRGB.py` 用于核对颜色和方向。本项目以 RGBIR 实测配对为准。
- [ISPRS 影像说明](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) 与 [评价说明](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx) 供查阅。
