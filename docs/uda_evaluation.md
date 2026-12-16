# 03-E 独立学生评价

[训练与恢复](uda_training.md) · [基线管理](uda_baselines.md) · [04 扩展契约](uda_extensions.md)

入口遵循 [PSSAL-DA tools/test.py](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/tools/test.py) 的配置、权重位置参数及 `--eval mIoU`、`--show-dir` 习惯。运行端使用现有 PyTorch、NumPy、Pillow 和 Matplotlib，无需 MMSeg。请在 Linux GPU 工程根操作。

## 1. 先看计划

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
C1=configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py
ROOT=/root/shared-nvme/experiments/sam2_unet/uda
P="$ROOT/baselines/seed_2026"
python tools/test.py "$CFG" --mode ema --split target_test --plan
python tools/test.py "$CFG" --mode source_only --split source_val --plan
```

计划只解析项目静态配置，不检查挂载、模型、清单、权重或 CUDA。target.active 描述训练开关，selected 描述本次实际选择。两个模式均需显式声明 split 和 mode。只有真实评价会使用 CUDA，精度跟随学生，BF16 需要原生支持。可选 `--datasets-root /shared-nvme/datasets` 只重定位挂载前缀，`--num-workers 0` 仅覆盖评价 worker 数。

## 2. 只回放完整源 Val

回放不需要协议锁，也不受正式 EMA 准入限制。已知普通 smoke 可以回放，probe 禁止。即使最终训练有目标贡献，若源 Val 最佳步及以前没有目标贡献，该 best 仍只可用于工程核查。不要改选其他迭代。

已有正式运行时使用真实目录。以下三条互相独立。

```bash
A="$ROOT/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet"
C="$ROOT/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet"
bash scripts/test_uda_smoke.sh "$CFG" "${A}_source_only/seed_2026" --mode source_only
bash scripts/test_uda_smoke.sh "$CFG" "${A}_ema/seed_2026" --mode ema
bash scripts/test_uda_smoke.sh "$C1" "${C}_ema/seed_2026" --mode ema
```

**没有 best 时才需要先短跑。** 按需要选择以下一条。每次会打印不同的父目录，保留控制台输出。

```bash
bash scripts/train_source_only_smoke.sh
bash scripts/train_ema_smoke.sh
bash scripts/train_ema_smoke.sh "$C1"
```

指定刚才对应的实际路径，选择 continuous 或 part2，不扫描最近目录。举例为 EMA A1。

```bash
read -r -p 'EMA A1 短跑父目录绝对路径 ' SMOKE
RUN="$SMOKE/continuous"
bash scripts/test_uda_smoke.sh "$CFG" "$RUN" --mode ema
```

短跑脚本只读源 Val，使用 run_state.json.best.path 和父链已提交记录。严格加载后，在固定首批输入上额外比较关闭 M1 和恒等回调的三头 logits，绝对容差 1e-6。随后只跑一次完整融合，检查历史最佳步的图幅数、有效像元数和混淆矩阵精确一致、mIoU 绝对误差不超过 1e-5，并回读每幅索引、预测色表、GT 彩图和回裁切片。出现任何差异保留 traceback 并退出。成功时查看 source_audit 事件。此流程不能验证目标泛化或 M2，后者另见 EMA 短跑和轻量测试。禁止使用 probe。

仅需技术加载时可传独立文件。旧 Source Only v1 单文件没有训练方向和用途，工程回放不据此认定正式来源。传运行目录才能比对历史得分。新目录自动打印，默认位于 `$ROOT/replays/<随机ID>/evaluations/...`。

```bash
BEST=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["path"])' "$RUN/run_state.json")
python tools/test.py "$CFG" "$RUN/$BEST" --mode ema --split source_val --eval mIoU
```

## 3. 锁定后显式读取目标 Test

此阶段可暂缓。手动指定 `--manifest` 时必须指向通过核验的新 v2 锁。使用补证目录时先设置 `P="$ROOT/baselines/seed_2026_best_audit"`。旧锁保留原处，按[旧实验重新核验流程](uda_baselines.md#从旧实验重新核验)另立版本。

单项与批量在首项派发或构造目标数据前核验整份清单。即使只要求 A1 仅源，也不能绕过其他 EMA 学生的最佳步资格或训练条件冲突。若报错，按方向、方法、seed、best 来源和最佳步/全程计数检查 `logs/events.jsonl`、`run_state.json`、`configs/` 和父段 checkpoint 记录。缺失跨视图清单时仅允许已核验的单项及方法对照，不能据此发布对应光谱差值。正式输入、映射后 GT、空间及产物摘要仍须核对。

先按[基线手册](uda_baselines.md)生成锁。下面两种写法选择一种，同一个目标项只发布一次。第二种使用正式 A1 运行路径，也可显式传 `--run-dir` 替代文件。传入文件需与锁中 SHA-256 相符。支持续训继承的 best，来源 run_id 可与最终运行不同。

```bash
python tools/test.py "$CFG" --mode ema --split target_test --seed 2026 \
    --manifest "$P/protocol.lock.json" --eval mIoU
```

```bash
RUN="${A}_ema/seed_2026"
BEST=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["path"])' "$RUN/run_state.json")
python tools/test.py "$CFG" "$RUN/$BEST" --mode ema --split target_test --seed 2026 \
    --manifest "$P/protocol.lock.json" --eval mIoU --export-patches
```

正式输出为 `$P/evaluations/<isprs或ngmseg>/<name_dataset>/<mode>/seed_<seed>/target_test/`。配置决定目标，A3 即使复用 A1 学生也测试 Potsdam RGB。指定 `--show-dir` 时请给协议目录外的新目录，产物独立且不纳入汇总。权重选择和身份核验在读取目标前完成，只构建对应 Test。无需重新打开父运行、源 Train、目标 Train 或原始 Hiera 文件。

## 4. 交付物和口径

| 路径 | 内容 |
|---|---|
| run_state.json、logs/test.log、logs/events.jsonl | 逐图计数、错误、状态和文件摘要 |
| configs/ | 有效参数、数据配置、环境和可获得的 Git 版本 |
| metrics.json | 训练及评价方向、权重来源、协议和数据摘要、全局及逐图指标、patch CE、耗时和显存 |
| per_class_metrics.csv、per_tile_metrics.csv | 逐类和逐图原始分数，0–1 |
| confusion_matrix.csv、confusion_matrix.png | 原始计数和 GT 行归一化百分图 |
| tile_prediction_index/、tile_prediction/、tile_gt/ | 原像素网格的 0–4 单通道 uint8 TIFF、彩色预测和 GT PNG |
| comparisons/、previews/ | 输入、GT、学生、错误四联图和同尺度预览。错误红色，Ignore 灰色 |
| prediction_index.json | tile、stem、原窗和后缀。可选 target_prediction_index/、target_prediction/ 从融合预测回裁 |

训练、独立评价都按 tile 和 stem 排序。batch 1，原生尺寸 whole，无 TTA 或 BN 自适应。主头 FP32 logits 按窗口累加，除以覆盖次数后一次 argmax。越界、缺口、重复、回流、重叠 GT 或输入不一致直接失败。显示图使用同配置反归一化、round、clip，IRRG 为 NIR/Red/Green 假彩色，RGB 为真彩色。全景缩略图采用最近邻。无定位依据时不写 CRS。NGMSeg 26 测 2_，30 测 4_。拼接和回裁均按 Loader 已平移的 window，保留 origin_x、origin_y 和 extent_source。inferred_covered_rectangle 只说明恢复了已覆盖范围。

五类顺序见[数据协议](uda_data.md)。ISPRS clutter 和 NGMSeg raw/reduced 在 Loader 映射一次，类别 0 合法。全图排除 GT 255，混淆矩阵行 GT、列预测。汇总全部图幅计数后计算 OA、mIoU、mF1、mAcc、mPrecision 和逐类统计。无支持但有误预测时 IoU 为 0，两边均缺时为 null。均值跳过未定义项并记录 included_classes 和 included_count。NGMSeg 的 Goji_IoU 对应第 0 类，Veg_mIoU 取前两类 IoU 均值，NonVeg_mIoU 取后三类均值。patch CE 重复计算重叠区，仅供诊断。

forward_s 为 CUDA 计时的模型前向累计秒数，data_wait_s 为取批等待。end_to_end_s 从运行时学生构造到导出完成，包括输入摘要与导出，不含前置权重文件核验与末尾产物校验。显存为 MiB。源审计另有固定批次对照。设备、输入尺寸、精度、预热与导出设置不一致时不比较速度。
