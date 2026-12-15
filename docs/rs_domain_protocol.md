# 03-A　Potsdam、NGMSeg 数据准备与域协议

Vaihingen 使用已验收的 IRRG 成品，只读。新数据仅在远端处理。工具不下载数据，不准备第三个数据集，也不启动训练。每个域每次只选择一种三通道 uint8 影像，IRRG 为 NIR、Red、Green，RGB 为 Red、Green、Blue。TIFF 的 RGB 存储模式不指定光谱含义。基础实验不拼接视图，不使用 DSM 和植被指数作为输入。

## 远端顺序

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/datasets
# 如果实际挂载在另一处，只把上一行改为 ROOT=/shared-nvme/datasets
python tools/prepare_rs_datasets.py --datasets-root "$ROOT" --dataset all --inspect-only
```

预检默认只读，打印解析后的绝对路径、磁盘余量和估算。它完整读取三个 ZIP 并检查 CRC、图幅、共用波段和原色分布。NGMSeg 遍历原 Train、Val 全部受控模态，校验源清单、窗口覆盖、标签与已有彩色 GT。原 Test 仅盘点。预检不写成品，不做落盘解压，耗时取决于数据量。检查所有 FAILED 和 REVIEW 信息后再逐条执行。

```bash
python tools/prepare_rs_datasets.py --datasets-root "$ROOT" --dataset potsdam --prepare
python tools/prepare_rs_datasets.py --datasets-root "$ROOT" --dataset ngmseg --prepare
python tools/prepare_rs_datasets.py --datasets-root "$ROOT" --dataset all --verify-only
python tools/verify_rs_dataloader.py --dataset-config configs/datasets/vaihingen.json --data-root "$ROOT/vaihingen/processed" --split all --check-train-images
```

所有步骤均使用同一个 ROOT 和相同的来源参数。默认 GT 为 `potsdam/5_Labels_all_noBoundary.zip`，可用 `--potsdam-label-zip` 指定绝对路径或相对 `$ROOT/potsdam` 的路径。默认文件缺失时列候选，不自动改选。NGMSeg 默认逐区域判断。证据不足时人工确认后在相关命令加 `--ngmseg-label-encoding raw` 或 `--ngmseg-label-encoding reduced`。区域编码不同时可用 `26=raw,30=reduced` 或 `26=reduced,30=raw`。显式选项仍须通过 ID 范围与彩色 GT 检查。缺失模态、坐标不可恢复、空洞、重叠不一致或未知编码时保留现场，依据报错核对输入。

一个数据集一处同文件系统暂存，全部检查成功才发布。Potsdam 和 NGMSeg 互相独立，26 与 30 作为一个整体发布。已有 processed（包括空目录）一律拒绝替换。只读复验需要保留源数据，逐文件重新对照原窗或源文件哈希，并重建预期清单与统计进行比较。只有完全相同的影像像元才报告 SHA-256 重复线索，常量标签相同不作为泄漏证据。REVIEW 需要人工判断，工具不据此删样本。

## 物理成品与数据视图

| 成品根目录（相对 ROOT） | 域 | 影像配置（相对成品根） |
| --- | --- | --- |
| `potsdam/processed` | Potsdam | `metadata/irrg.json`、`metadata/rgb.json` |
| `mydataset/processed/26` | ZN_26 | `metadata/irrg.json`、`metadata/rgb.json` |
| `mydataset/processed/30` | HN_30 | `metadata/irrg.json`、`metadata/rgb.json` |

[基础配置](../configs/datasets/)经 [view_config](../datasets/rs_views.py) 展开成六份可直接传入 `build_dataset` 的配置，包含实际数据根、通道、标签协议、归一化和原生尺寸。NGMSeg 必须使用已解析的配置。通用读取示例为 `build_dataset(config_path, split="val", with_labels=True)`。

各成品下 `img_dir`、`rgb_dir`、`ann_dir`、`ann_dir_rgb` 均按 train、val、test 分目录，依次为 IRRG、RGB、索引 GT、原色 GT。统一按 stem 配对，双视图共享 GT。根目录另有每行一个 stem 的 train.txt、val.txt、test.txt。metadata 包括以下记录。

- `split_manifest.json`、`tile_manifest.csv`、`patch_metadata.csv` 记录场景、来源、尺寸及半开坐标。唯一键包含 dataset、domain、tile_id 和窗口。x 是列，y 是行。clip_size 按 W、H，在线 crop_size 按 H、W。
- `files.csv` 记录各模态的相对路径、来源、文件 SHA-256、类型和尺寸。指数另外记录 NaN、Inf 和可读 NoData。侧车单独保存在 `sidecars/<split>/` 并关联原样本。
- `dataset_summary.json` 记录物理与监督协议、划分计数、清单哈希和核查提示。各 split 的 patch_valid_pixels 包含重叠，tile_valid_pixels 按恢复范围去重。`class_statistics.csv` 同时提供物理 ID、监督 ID 和两种计数。少量原窗对照位于 `metadata/previews/`。
- `train_images_irrg.jsonl` 和 `train_images_rgb.jsonl` 仅由各自 Train 影像文件名与头信息生成，不含 GT 路径、统计或筛选条件。Vaihingen 调用 `datasets.rs_views.train_images(config, root)` 在内存派生，不写其目录。该接口仅提供清单。现有监督 Dataset 仍拒绝 `train + with_labels=False`。

准备与独立复验均覆盖每个物理样本。另对每视图、每 split 的首、中、末样本执行 CPU 逐像元参考复核，并用真实 DataLoader 检查一批 `[B,3,H,W]` 和 `[B,H,W]`。所有 Test 都检查真实 GT。需要单独定位一个视图时，可运行 `python tools/verify_rs_dataloader.py --dataset-config "$ROOT/mydataset/processed/26/metadata/rgb.json" --split all`。

## Potsdam

从 `2_Ortho_RGB.zip`、`3_Ortho_IRRG.zip` 和指定 GT 包按整数行列对匹配。三组必须各有相同的 38 幅 6000×6000 TIFF。共用 R、G 波段分别统计逐像元绝对误差均值、最大值和变化数。任一均值超过 5 个灰度级即暂停检查。存在 GeoTIFF 或世界文件时记录并比对空间信息。按数值升序后用独立的 `random.Random(2026)` 打乱一次，依次分 23、8、7 幅。复用 [Vaihingen](vaihingen_data_protocol.md) 的原生 1024×1024 窗口、步长 768、末窗贴边及 TIFF 回读。每轴 8 个起点，末点 4976。每图 64 窗，三集合应为 1472、512、448，共 2432 个样本。双影像与两种标签仅像素约 23.75 GiB，另需元数据和暂存余量。监督 Train 保留 02H 的 512 裁剪，Val/Test 为 Whole 原窗。

两城市按完整 GT 处理。Potsdam 的 COMPLETE 源自用户确认，程序单独记录真实文件名、成员、黑色像元、颜色直方图和回读结果。白、蓝、青、绿、黄、红、黑依次是 0–5、255。红色 Clutter 保存在物理 GT，只在读取时把 5 映射到 255。五个有效类别为不透水面、建筑、低矮植被、树、汽车。不做形态学处理或重采样。边界筛查统计每个窗口中宽 1–12 像元、两端为不同类别的水平黑色间隙，达到 100 处列出窗口供复核。该提示不能鉴定 GT 版本。预览并排保存 RGB 影像与原窗 GT，保留黑色不变。

## NGMSeg

只读 `mydataset/26`、`mydataset/30` 的既有 Patch。原 Train 中 26 的 `^2_`、30 的 `^4_` 分别迁入新 Test，其余留在 Train，Val 原样保留。旧 Test 全部排除，单列非 Val 项。公开划分推算 26 为 1/5/8/9、3/7、2，30 为 2/11、3/9、4。实际以源清单和前缀为准，差异报告，跨 split 场景冲突报错。

IRRG、RGB、索引 GT、ndvi_dir、ndre_dir、cire_dir 六模态必须齐全。其他完整配对栅格和已识别侧车随主键重分。可视化派生的 GT 逐像元核对，缺失时从索引精确重建。单通道 GT、影像和指数按字节复制并核对 SHA-256。三通道重复灰度 GT 仅在三个通道完全一致时提取。输入影像和监督索引遵守当前 uint8 接口，指数保留源类型和元数据。超出 Pillow 支持的科学 TIFF 仅在环境已有 tifffile 时尝试读取，否则明确报错。混合 TIFF 扩展名在共享影像文件名列中统一为 .tif，保留来源记录。

原始编码从 void 开始，0、255 对应黑色 Ignore，1–5 在线一次映射到 0–4，顺序为枸杞、其他植被、建筑、水体、道路。已经是 0–4、255 的数据使用独立恒等配置。原始值 5 可排除已减一协议，仅见 0–4 或 255 且无可信颜色证据时须人工确认。只有数值分布时无法发现所有可能的混编，编码有疑问时须回查来源。

以文件名原始窗口和已有清单校验真实宽高，不改尺寸、配准或重算指数。没有可靠原图尺寸时记录覆盖矩形推断及偏移；source_x1 等字段保留原坐标，x1 等字段相对该矩形左上角。逐带核查影像和 GT 覆盖及重叠。场景 ID 互斥不能证明地理范围互斥。每域仅有一个独立测试场景，解释结果时需注明局限。

## 后续实验登记

| 编号 | 源域有标注 Train | 目标域无标注 Train | 用途 |
| --- | --- | --- | --- |
| A1 | Vaihingen IRRG | Potsdam IRRG | 同波段主实验 |
| A2 | Potsdam IRRG | Vaihingen IRRG | 同波段反向 |
| A3 | Vaihingen IRRG | Potsdam RGB | 相对 A1 改目标视图 |
| A4 | Potsdam RGB | Vaihingen IRRG | 相对 A2 改源视图 |
| C1 | HN_30 IRRG | ZN_26 IRRG | 同波段主实验，按新划分重跑 T1 |
| C2 | ZN_26 IRRG | HN_30 IRRG | 同波段反向 |
| C3 | ZN_26 IRRG | HN_30 RGB | 相对 C2 改目标视图，新划分 T2 |
| C4 | ZN_26 RGB | HN_30 RGB | 相对 C3 改源视图，新划分 T3 |

只有源 Train 使用 GT。目标 Train 仅允许指定影像视图，禁止目标 GT 影响窗口、筛选、类别统计采样、有效掩膜、损失、调参和选权。源 Val mIoU 选权，冻结后才用目标 Val 分析及目标 Test 独立评价。沿用原始场景重叠 logits 平均后 argmax。03-A 未实现双域训练。

## 参考与差异

- [PSSAL-DA 5207da9](https://github.com/Doris208/PSSAL-DA/tree/5207da941d0781b24525f129ee25b9d9b8aa7a94) 的 `tools/convert_datasets/goji.py`、`mmseg/datasets/goji_meta.py`、`goji.py`、`pipelines/loading.py`、`tools/convert_goji_labels_to_rgb.py` 和 `configs/hrda/pssalda_26irrg2_30rgb_ablation_common.py` 用于核对目录、命名、两种编码及颜色。这里独立留出 Test，目标影像清单不读 GT。
- [SSRS GLGAN](https://github.com/sstary/SSRS/tree/main/GLGAN) 的 `utils.py`、`GLGAN_PIRRG2VIRRG.py`、`GLGAN_PRGB2VIRRG.py`、`GLGAN_VIRRG2PRGB.py` 用于核对颜色和方向。直接读取两个三通道包，不沿用四通道重排、旧划分和边界标签规则。
- [ISPRS 影像说明](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) 与 [评价说明](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx) 为待核对链接。本次无法读取官网，规格依据 03-A，实际情况以远端检查为准。
