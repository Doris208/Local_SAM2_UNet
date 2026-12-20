# 四 RFB 学生的六对跨域实验

## 只读核验和计划

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/experiments/sam2_unet
A1=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
C3=configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py
bash scripts/train_comparison_sam2_unet.sh --plan
python tools/run_uda_baselines.py plan --group comparison
python tools/run_uda_baselines.py verify-source --group comparison
```

[历史清单](../configs/source_only_comparison.json)固定 seed 2026 的方向、运行、日志、最佳步、原精度 Target Val mIoU 与摘要，仅供核对。先查 `$ROOT/work_dirs/<方向>/<方向>_sam2_unet_source_only`，再查 `$ROOT/work_dirs/<方向>_sam2_unet_source_only`。两处都有时必须指定。允许移动目录。使用 `--run-map FILE.json`，例如 `{"A1/source_only/seed_2026":"/mnt/experiments/A1"}`。续训用同格式的 `A1/uda/seed_2026` 指向子运行，诊断和锁定都传相同映射。

只读核验逐项重放已提交验证事件，重算权重 SHA-256，按键名、形状与 dtype 严格加载学生。缺项写入新报告并返回失败。历史日志可单独查看，缺权重时不可锁定。核验无需新 UDA，也不读取目标训练影像。历史运行始终只读。

## 远端短跑与恢复

```bash
S="$ROOT/smoke/li_uda_$(date +%Y%m%d_%H%M%S)"
opts=(--mode uda --run-purpose smoke --trace-batches --max-iters 4 --val-interval 2 --checkpoint-interval 2)
python -u tools/train.py "$A1" "${opts[@]}" --work-dir "$S/A1"
python -u tools/train.py "$C3" "${opts[@]}" --work-dir "$S/C3"
python -u tools/train.py "$A1" "${opts[@]}" --stop-after-iters 2 --work-dir "$S/A1_pause"
python -u tools/train.py "$A1" "${opts[@]}" --resume-from "$S/A1_pause/latest.pth" --work-dir "$S/A1_resume"
python tools/run_uda_baselines.py verify-resume --direct-run "$S/A1" --resumed-run "$S/A1_resume"
python tools/test.py "$A1" --mode uda --split target_val --run-dir "$S/A1_resume"
```

短跑沿用 4 步总预算，第二步保留未满的日志窗口。检查尾批和标签访问保护、师生独立性、四级输入与梯度、两次反传、教师更新及遮挡区监督。前两个成功批次的可视化在 vis/mix_1、vis/mix_2，C 白色取源，K 白色可见。对照按事件比较样本 ID、掩膜、学生、教师、AdamW 状态摘要、学习率和验证记录。原配方不强制确定性内核，若有数值差异需检查报告。回放要求全图混淆矩阵完全相同，mIoU 绝对差不超过 1e-5。短跑不参与锁定。

## 方法和预算

按 [Li 等，TGRS 2025](https://doi.org/10.1109/TGRS.2025.3529028) 图 2 和式 (1)–(16) 实现，未使用作者源码。表 IV 为消融依据，表 V 的 p=0.70、t=0.75、r=0.15 来自 Potsdam IRRG 到 Vaihingen。下述温度、频率聚合、网格、重试与增强是[本项目约定](../configs/_base_/uda/uda.py)，尚未验证最优性。

- 只在 UDA 启动时扫描映射后的源 Train GT。忽略 255，全域像元频率用于 softmax((1-f)/0.10)。每类按像元数、stem 升序移除像元数最少的 floor(0.15n) 张，再取最大类占比 ≤0.75 的切片。空池先放宽 r，再恢复该类正样本。缺失类概率为零。先抽类再均匀抽片。A 组同片最多尝试 10 次原增强，优先保留含所抽类且至少两类的裁片。C 组保持原生几何。
- 教师从完整学生深拷贝，eval 无梯度。弱图主头 FP32 softmax 和 argmax 给出硬标签。q 为每图有效目标中置信度严格大于 0.968 的比例，只作诊断。每张源图独立无放回抽 ceil(k/2) 个有效类，用同一个 C 混合影像、标签和有效性。无有效目标剩余或源不足两类时剔除该对。有效源仍参与源项。
- 混合图反归一化后以 0.8 概率施加共享通道的独立亮度和对比度倍率 [0.75,1.25]，以 0.5 概率做 5×5 逐通道高斯模糊，σ 在 [0.15,1.15]。截断并重新归一化。8×8 块独立均匀采样，U>0.70 可见，最近邻扩展。遮挡和无效输入填归一化零，遮挡区域完整监督。
- 源三头 CE 权重 1、0.4、0.4。混合主头 CE 按全部有效混合像元等权平均。两项相加，分两次反传，一次 AdamW。成功后教师按固定 EMA 0.999 更新可训练参数，复制全部学生 buffers。全忽略、整批无有效配对或溢出只消费数据，连续跳过 100 批停止。
- 两组共享四 RFB 学生、同一 Hiera Large 预训练摘要和冻结策略、BF16、AdamW 6e-4、betas (0.9, 0.999)、weight decay 0.01、余弦到 1e-7，源批量 4，UDA 目标批量 4。10000 成功步，每 10 步记录，每 500 步及末步验证。基于独立 Target Val 标签融合后的未舍入全局 mIoU 严格提升选学生，平分保留早者。报告只解释整个策略的差异。
- 新运行使用 sam2_unet.uda v3，Source Only 保留 v2。latest.pth 保存师生、AdamW、调度、AMP、随机状态、流位置、SRCS 摘要、窗口和最佳记录。同方向同预算显式恢复到新目录，保留父链。best 仅含学生和选权证据。config.json 保存索引与有效配方，.log.json 的 mix_train 窗口按成功步汇总损失，另记每类统计和遮挡分区 CE 分子分母。

- 每次验证提交后，终端与同时间戳的日志显示 `Iter(val) [k/10000] | Target Val | Potsdam IRRG | Student`（A1）、五类 IoU、F1、Precision、Recall 和 Support、整体指标与保存状态。切片损失仅作诊断。默认将前 4 个样本的 input.png、gt.png、prediction.png 保存到 `vis/target_val/iter_<步>/<样本>/`。仅保存断点时不重复打印。
- `val_history.csv` 是唯一主历史表，UTF-8 BOM，默认 20 行。每行来自同一运行同一步的 target_val 与已提交 checkpoint。先列 iter、mIoU_pct、best_mIoU_pct、best_iter、is_best 和五类 IoU，再列 mF1、OA、mAcc、mPrecision 及划分、域、视图、模式、方向、种子、运行和数量。NGMSeg 追加三个分组 IoU。百分数保留两位，未定义留空，零分记 0.00。is_best=1 表示当次刷新，最终最佳看末行 best_iter。选权仅使用原精度事件。
- 选权身份记录于 config.json 的 resume_identity.selection_identity 和 checkpoint，包含方向、目标视图、映射、归一化、划分、原图范围、窗口及影像和标签摘要。启动时计算一次。运行状态和事件关联身份摘要与最佳学生文件摘要。相同方向两种方法必须完全一致。对于仅目标光谱不同的方向，核对场景、窗口和标签，允许 RGB 与 IRRG 影像摘要不同。

### 单次运行历史导出

```bash
SO="$ROOT/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_source_only"
python -B tools/run_uda_baselines.py val-history --run-dir "$SO"
python -B tools/run_uda_baselines.py val-history --run-dir "$SO" --out-dir "$ROOT/validation_exports/A1_source_only_seed_2026"
```

第一条只读显示紧凑历史和最近一轮逐类表。第二条在父链及本次运行之外的空目录生成 val_history.csv 和 val_history.log。加 `--full` 可另存八位小数的 val_history_full.csv。Excel 占用时关闭文件后下一次验证自动补写，末次失败可重新导出。按 run_state.json 精确选择事件文件，续训只合并各段截至恢复点已提交的记录。运行中可忽略未写完的末行并提示。正在运行的旧进程不会热更新。

## 正式训练和独立测试

```bash
bash scripts/train_comparison_sam2_unet.sh
python tools/run_uda_baselines.py diagnose --group comparison
```

顺序为 A1、A3、A4、C1、C2、C3。可用 `--from 2 --to 4` 选择闭区间。ISPRS、Goji 脚本各运行三项。所有选中目录预检通过才会启动。已完成目录不能重复使用。每个方向在 `$ROOT/work_dirs/<方向>/` 下并排保留已有的 `<方向>_sam2_unet_source_only` 和新建的 `<方向>_sam2_unet_uda`。正式恢复使用原方向和配方，追加 `--resume-from 原目录/latest.pth --work-dir 新目录`。

审计、诊断及锁定写入 `$ROOT/results/li_uda/comparison/seed_2026`。target_val_pairs.csv 列出每对来源、最佳步、分数、逐类 IoU 和百分点差。确认六对证据后分别执行以下独立操作。Test 不用于选权。

```bash
python tools/run_uda_baselines.py lock --group comparison
python tools/run_uda_baselines.py test --group comparison
python tools/run_uda_baselines.py summarize --group comparison
```

v4 锁要求六对十二份完整来源。对齐源身份、验证身份和预训练摘要，核对最佳步及全程的实际目标混合像元、成功步和教师计数。A3 与 A1、C3 与 C2 仅允许目标视图变化。显式 Test 严格加载各方向学生，输出独立指标。跨方法增益为同方向 UDA 减 Source Only 的百分点差，允许负值。

### 评价口径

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

五类顺序见[数据协议](rs_domain_protocol.md)。ISPRS clutter 和 NGMSeg raw/reduced 在 Loader 映射一次，类别 0 合法。全图排除 GT 255，混淆矩阵行 GT、列预测。汇总全部图幅计数后计算 OA、mIoU、mF1、mAcc、mPrecision 和逐类统计。无支持但有误预测时 IoU 为 0，两边均缺时为 null。均值跳过未定义项并记录 included_classes 和 included_count。NGMSeg 的 Goji_IoU 对应第 0 类，Veg_mIoU 取前两类 IoU 均值，NonVeg_mIoU 取后三类均值。patch CE 重复计算重叠区，仅供诊断。

forward_s 为 CUDA 计时的模型前向累计秒数，data_wait_s 为取批等待。end_to_end_s 从运行时学生构造到导出完成，包括输入摘要与导出，不含前置权重文件核验与末尾产物校验。显存为 MiB。源审计另有固定批次对照。设备、输入尺寸、精度、预热与导出设置不一致时不比较速度。
