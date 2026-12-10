# ISPRS Vaihingen 数据准备与实验协议

## 数据来源与标签

本实验使用 33 幅分辨率为 9 cm 的 TOP 正射影像及同一 area 的 33 份 COMPLETE GT。影像 ZIP 的 `top/` 包含 33 幅 IRRG TIFF，`dsm/` 包含 33 幅高程 TIFF，`gts_for_participants/` 包含 16 份参赛标签。COMPLETE GT ZIP 的 33 份 TIFF 位于根目录，覆盖全部 TOP 影像。两份 ZIP 中重合的 16 份标签逐像元一致，统一使用 COMPLETE ZIP 作为标签来源。转换保留原始边界，不做腐蚀。

原始影像的三个 uint8 通道依次为 NIR、Red、Green。影像 TIFF 沿用此顺序及原像元值。`ann_dir/` 的单通道 uint8 TIFF 保存类别索引，供训练、验证与定量评价使用。02C 的 Dataset 应直接读取这些整数值，保持 `reduce_zero_label=false`。`ann_dir_rgb/` 的三通道 uint8 TIFF 用于 Input / GT / Prediction 对比和论文展示，与索引 GT 保持相同尺寸、文件名、裁剪坐标和类别语义。

| ID | 类别 | 官方 RGB |
| --- | --- | --- |
| 0 | impervious_surface | (255, 255, 255) |
| 1 | building | (0, 0, 255) |
| 2 | low_vegetation | (0, 255, 255) |
| 3 | tree | (0, 255, 0) |
| 4 | car | (255, 255, 0) |
| 5 | clutter | (255, 0, 0) |
| 255 | ignore | (0, 0, 0) |

RGB 转换逐色精确匹配，遇到未知颜色会报告 area、RGB 和像元数并终止。Clutter 参与训练与评估。类别顺序沿用 PSSAL-DA，采用 Pillow 的 RGB 读取顺序，直接写入最终 ID。旧转换器的滑窗与元数据思路用于参考，数据准备脚本独立实现，仅依赖 Pillow、NumPy 和 Python 标准库。[PSSAL-DA 转换脚本](https://github.com/Doris208/PSSAL-DA/blob/main/tools/convert_datasets/vaihingen.py) · [PSSAL-DA ISPRS 数据集](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/isprs.py) · [PSSAL-DA 标签加载](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/pipelines/loading.py)

彩色 GT 和预览共用配置的 `palette`、`ignore_index` 与 `ignore_color`，通过 NumPy 查找表把索引转为 RGB。遇到未知 ID 时终止并报告对应文件。后续彩色 Prediction Mask 应复用同一配置，保持 GT 与预测配色一致。[PSSAL-DA Goji 彩色标签转换](https://github.com/Doris208/PSSAL-DA/blob/main/tools/convert_goji_labels_to_rgb.py)

## 原始 tile 划分

首次划分按 `area` 数值排序，再用随机种子 `2026` 依次分配 20、7、6 幅。原 `metadata/split_manifest.json` 中的 area ID 已固化到数据集配置。每次转换直接读取这组 ID 并校验它们覆盖全部原始 tile。各集合实际比例为 60.6%、21.2% 和 18.2%。

| 集合 | Area ID | Tile 数 | Patch 数 |
| --- | --- | ---: | ---: |
| Train | 1, 2, 3, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 26, 27, 28, 30, 31, 33, 34 | 20 | 203 |
| Val | 4, 15, 21, 22, 23, 29, 38 | 7 | 75 |
| Test | 8, 20, 24, 32, 35, 37 | 6 | 57 |

Train 用于参数学习。Val 用于每个 epoch 的验证、超参数选择及最佳 Checkpoint 选择。Test 独立留出用于正式评价。02G 应将重叠预测融合回原始 tile，或明确每个窗口的非重叠有效区，再累计评价像元。[PSSAL-DA 像元累计与忽略标签逻辑](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/core/evaluation/metrics.py)

## 滑窗和产物

窗口为 1024×1024，常规步长为 768，常规相邻窗口重叠 256 像素。最后一行与最后一列对齐原图边缘，重叠可大于 256。影像与标签共用窗口，无离线缩放、归一化、拉伸或插值。原图任一边短于窗口尺寸时终止。`row` 和 `col` 从 0 开始，坐标 `(x1, y1, x2, y2)` 使用左闭右开区间，`x` 对应列，`y` 对应行。影像与标签由共同的 stem 配对，Vaihingen 的两侧文件均采用 `.tif`，如 `area1_0_0_1024_1024.tif`。

`preserve_source_format` 策略按影像与标签各自的来源后缀保存切片，支持 `.tif`、`.tiff` 和 `.png`。RGB GT 沿用索引 GT 的格式，TIFF 使用 Pillow 无压缩保存。本项目输出的是普通 TIFF，空间拼接依据源 tile 与窗口坐标，GeoTIFF 空间参考需在拼接阶段根据原图处理。TIFF 读写参考 PSSAL-DA 的 Goji 转换器。[PSSAL-DA Goji 转换脚本](https://github.com/Doris208/PSSAL-DA/blob/main/tools/convert_datasets/goji.py)

```text
processed/
├── img_dir/{train,val,test}/
├── ann_dir/{train,val,test}/
├── ann_dir_rgb/{train,val,test}/
└── metadata/
    ├── split_manifest.json
    ├── tile_manifest.csv
    ├── patch_metadata.csv
    ├── class_statistics.csv
    ├── dataset_summary.json
    └── previews/
```

`tile_manifest.csv` 提供原始 ZIP 成员、集合、尺寸、通道、dtype、Patch 数和两侧后缀。`patch_metadata.csv` 记录原图尺寸、窗口尺寸、行列、坐标、影像文件名 `filename`、标签文件名 `label_filename` 及窗口位置类型。两种 GT 都使用各自目录下的 `label_filename`。`class_statistics.csv` 的 `tile_pixels` 按原始 tile 去重计数，`patch_pixels` 按切片计数，重叠区域会重复出现。两列都单独记录 ID 255。`dataset_summary.json` 同时记录各集合 RGB GT 数量和逆向映射检查结果。每个集合有一张同坐标的 IRRG 与彩色 GT 并排 PNG 预览，存放于 `metadata/previews/`。

## 运行与验收

优先在本地生成并验收完整数据，再手动上传 `processed/` 到远端共享存储。只有原始 ZIP 时，将两个 ZIP 放在 `/root/shared-nvme/datasets/vaihingen/`，在远端 `doris` 环境的项目根目录执行完整准备命令。默认输出到 `/root/shared-nvme/datasets/vaihingen/processed/` 并生成两种 GT，配置项 `export_rgb_gt` 控制完整流程是否导出彩色标签。[数据集配置](../configs/datasets/vaihingen.json)

```bash
python tools/prepare_vaihingen.py
```

已有索引标签时，用以下命令补齐 RGB GT。脚本读取已有索引 TIFF 和切片清单，先验证现有 RGB GT，再补齐缺少的文件。正确文件会复用，发现不一致时报告对应路径并中止。已有影像、索引标签、划分清单及切片坐标保留原样。

```bash
python tools/prepare_vaihingen.py --rgb-only
```

本地或自定义目录使用 `--output-dir` 指定数据根目录。完整转换还支持 `--image-zip`、`--label-zip`、`--inspect-only` 和 `--split-manifest`，输出目录须为空或尚未创建。完整重建时可用同级暂存目录验证新产物，再将原 `processed/` 重命名为备份并切换目录。

```bash
python -B -m unittest discover -s tests -p test_vaihingen_preparation.py -v
```

正式转换要求 CRC 通过、33 对原始 TIFF 唯一匹配、源标签颜色合法、划分互斥且为 20／7／6。每个切片都会重新打开，检查实际格式、通道、dtype 和尺寸，并逐像元对照原窗口。RGB GT 须与影像及索引 GT 一一配对，转回索引后逐像元一致。验收时核对 335 个切片及 `dataset_summary.json` 中的 `rgb_gt.split_counts` 和 `rgb_gt.all_round_trips_verified`。数据 ZIP、切片和元数据产物保留在数据目录。
