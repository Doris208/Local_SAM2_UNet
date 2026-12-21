# 四 RFB 学生的 UDA 基线

## 首轮只运行 A3

先确认远端没有仍在引用本目录的旧队列，再同步代码。历史结果和正在运行的任务保持原样。正式训练、短跑和只读计划分别执行。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/experiments/sam2_unet
bash scripts/train_uda_validation.sh --plan
```

完成下方短跑检查后，只执行一次 `bash scripts/train_uda_validation.sh`。默认 15K，不在 5K 暂停。所有输出目录必须为空且不能含符号链接。需要主动暂停时，新训显式加 `--stop-after-iters 5000`，目录后缀为 `_pause_5000`，总预算保持 15K。续训用 `--resume-from /绝对路径/父目录/latest.pth`，默认新建带 `_resume` 后缀的并列目录。也可用 `--work-dir` 指定同一目录名前缀加独立后缀。不能重复传 Hiera。A4 由用户另行选择，不会自动接续。

```bash
P="$ROOT/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet"
python -B tools/summarize_uda.py --run-dir "${P}_uda_targetbn_warm_15k"
```

汇总时缺少可选历史文件会提示并跳过该参照。已有文件的身份、评分或验证记录不一致时会报错。显式指定旧协议锁时必须同时提供完整的历史证据。

仅复制了新版单次运行日志时，可将 `--run-dir` 换为 `--run-log 新版.log.json`，同目录需有 `val_history.csv`。续训请使用保留父链的 `--run-dir`。历史数据可选。加 `--history-log "${P}_uda_15k/20261221_022004.log.json"` 读取指定旧 UDA 事件及同目录 CSV。旧协议另可加 `--history-lock 旧目录/protocol.lock.json` 核验摘要与运行身份。加 `--source-dir "${P}_source_only"` 读取历史 SO，可另传一次指定 15K 对照。训练日程不匹配，只作整体方案参照。历史日志的原始精度缺失时只展示已有精度。两项训练行为同时改变，新旧 UDA 比较只能反映整体差异。5K 起逐验证点提示 Tree IoU ≤ 1% 或最近 500 步有效目标权重为零。只做观察，不调整训练。同期和累计目标 CE 占比按窗口的 `Σtarget_loss_sum / Σtotal_sum` 计算，不能解释成梯度占比。

## 后续完整矩阵的只读计划

`bash scripts/train_comparison_sam2_unet_absolute.sh --plan` 和 `python -B tools/run_uda_baselines.py plan --group comparison` 用于未来的六对核对。首轮不使用批量脚本。

正式矩阵包含 12 个独立训练任务，6 对学生均从同一 Hiera 权重开始。计划应显示 `train_count=12`、`reuse_count=0`、`pairs=6`、`evaluation_count=12`。登记和回放使用完整方向名，训练日志另记 `experiment_id`，例如 `A1_source_only_warm_15k` 和 `A1_uda_targetbn_warm_15k`。原方向编号和种子键保持不变。恢复后可用 `--run-map FILE.json` 映射新运行目录，例如 `{"A1/uda/seed_2026":"/mnt/experiments/A1_uda_targetbn_warm_15k_resumed"}`，诊断与锁定传入相同映射。

[历史清单](../configs/source_only_comparison.json)仅供原始 10K Source Only 只读核验。需要核对旧结果时显式运行 `python -B tools/run_uda_baselines.py verify-source --group comparison --historical`，支持原嵌套或平铺目录和 `--run-map`。历史核验不参与 15K 训练或锁定。不要在新训练前用默认 `verify-source` 检查旧文件，它核验的是已完成的六组 15K Source Only。

## 远端短跑与恢复

```bash
(
  set -euo pipefail
  cd /root/projects/Local_SAM2_UNet
  S=/root/shared-nvme/experiments/sam2_unet/smoke/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_uda_targetbn_warm_4steps
  bash scripts/train_uda_validation.sh --smoke
  bash scripts/train_uda_validation.sh --smoke --stop-after-iters 2
  bash scripts/train_uda_validation.sh --smoke --resume-from "${S}_pause_2/latest.pth"
  python -B tools/run_uda_baselines.py verify-resume --direct-run "$S" --resumed-run "${S}_pause_2_resume"
  python -B tools/test.py configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py --mode uda --split target_val --run-dir "${S}_pause_2_resume"
)
```

短跑余弦周期和总预算均为 4 步，仍按 1500 步预热，日志间隔 10 步，第 2 步断点保留未满窗口。检查尾批与标签访问保护、师生独立性、四个 RFB、分区权重、归一化、梯度及教师更新。临时前向钩子将学生第二次前向输入与独立保存的强增强图逐元素比较。连续和恢复运行核对样本、C 与有效区摘要、批级权重、累计量、未满窗口、师生和 AdamW 摘要、学习率与验证记录。原配方不强制确定性内核，出现差异时先排查首个不一致事件。回放只加载最佳学生，要求全图混淆矩阵完全相同，mIoU 绝对差不超过 1e-5。短跑权重全零允许通过，不参与正式锁定。

前两个成功批次各保存同一合格配对的 9 张图，位于 `vis/mix_1` 和 `vis/mix_2`。依次为 `source`、`source_gt`、`target_weak`、`teacher_pseudo`、`C_1_source`（白色取源）、`mix`（增强前）、`strong_mix_input`（实际学生输入）、`full_Ym`、`student_prediction`。从第 2 步断点续训时，这两组图保存在父运行中。

## 方法和预算

本项目借鉴 [Li 等，TGRS 2025](https://doi.org/10.1109/TGRS.2025.3529028) 图 2 的教师学生、SRCS、ClassMix 和强增强，移除随机块遮挡。动态教师和批级可靠性参考 [PSSAL-DA/DACS](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/mmseg/models/uda/dacs.py)。[唯一 UDA 配方](../configs/_base_/uda/uda.py) 按本项目的有效区、配对和尾批适配。

- 只在 UDA 启动时扫描映射后的源 Train GT。忽略 255，全域像元频率用于 softmax((1-f)/0.10)。每类按像元数、stem 升序移除像元数最少的 floor(0.15n) 张，再取最大类占比 ≤0.75 的切片。空池先放宽 r，再恢复该类正样本。缺失类概率为零。先抽类再均匀抽片。A 组同片最多尝试 10 次原增强，优先保留含所抽类且至少两类的裁片。C 组保持原生几何。
- 教师由完整学生深拷贝，常态 eval，全程无梯度。弱目标前向只让学生实际训练的 rfb1–4、up1–3 中的 BN2d 使用目标批次统计，关闭运行统计写入并在退出时恢复。整图无效样本先剔除再按原索引回填。学生源图及混合图均正常训练，验证和独立测试使用学生固定统计。弱图主头 FP32 softmax 取最大概率和硬标签，只有几何无效处标 255。每张源图独立无放回抽 ceil(k/2) 个有效类，同一个 C 决定影像、标签和权重归属。源不足两类、目标无效或被完全覆盖时剔除该配对，有效源仍参与源项。
- 在源类别覆盖前，对合格配对的有效弱目标像元统计 `q_B = count(conf >= 0.968) / count(valid_target)`。低置信像元仍保留伪标签。q_B 反映教师置信度，不能解释为伪标签准确率。目标 Train GT 不参与优化。
- 整批混合图反归一化后以 0.8 概率施加共享通道的独立亮度和对比度倍率 [0.75,1.25]，以 0.5 概率做 5×5 逐通道高斯模糊，σ 在 [0.15,1.15]。截断并重新归一化后筛选合格配对。只将几何无效输入填归一化零，完整强增强图直接送入学生。
- 源三头 CE 权重 1、0.4、0.4。混合主头用 FP32 计算 `L_mix = (Σ源 CE + q_B × Σ目标 CE) / 全部有效混合像元数`。总损失为源项加混合项，分两次反传，一次 AdamW。q_B=0 时源监督和教师更新继续，目标图像仍可通过上下文和 BN 影响网络。
- 初始化教师衰减为 null。第 n 次成功更新后，按 `α = min(0.999, 1 - 1/(n+1))` 对可训练参数执行 `教师 ← α × 教师 + (1-α) × 学生`，直接复制学生 buffers。源全忽略、整批无有效配对或溢出只消费数据，连续跳过 100 批停止。
- 两组共享四 RFB 学生、同一 Hiera Large 预训练摘要和冻结策略、BF16、AdamW 6e-4、betas (0.9, 0.999)、weight decay 0.01、余弦到 1e-7，源批量 4，UDA 目标批量 4。15,000 次成功更新，余弦周期 T_max=15000，前 1500 步乘线性倍率（从 1e-6 至 1），首步 6e-10，此后接回同一全局余弦位置。DAFormer、BLDA、DFUDA 等以 poly 为基础，此处保留原余弦。独立 SO 默认纯余弦，正式配对显式使用 `--warm-source`。每 10 步记录，每 500 步及末步验证。基于独立 Target Val 标签融合后的未舍入全局 mIoU 严格提升选学生，平分保留早者。报告只解释整个策略的差异。
- UDA 使用 `uda-classmix-targetbn-warm-v1` 和 `sam2_unet.uda` v5，Source Only 保留 v2。旧 UDA 和中间版本不能续训或注册，须从 Hiera 重新开始。latest.pth 保存师生、AdamW、调度、AMP、随机状态、双域流位置、SRCS 摘要、成功步、实际衰减、累计量和未满窗口以及最佳记录。同方向同预算显式恢复到新目录，父链只读。best 仅含学生和选权证据。config.json 保存索引、配置文本、有效配方和关键实现摘要。

公共配方 `common_recipe` 独立于方向、挂载点和时间，`recipe_sha256` 与方向身份、`ablation=baseline` 分开记录。启动显示通道声明。Potsdam 的 RGB 保持原图，IRRG 使用 RGBIR 第 4、1、2 波段。读取 IRRG 时按 split 核对来源标记，历史 NIR/G/B 不可当作 IRRG 复用。

### 如何阅读训练日志

- `teacher_class_fraction` 是有效弱图预测分布，`high_fraction_by_class` 是每个预测类别中的高置信比例，`source_class_fraction` 是有效源裁片 GT 分布。`effective_target_class_fraction` 是各类累计有效目标权重的份额。分母为零时记 null。这些统计均不代表准确率。
- `loss`、`loss_src`、`loss_mix` 是窗口内每次成功更新的平均损失。`loss_mix_target` 是混合项中来自目标区域的加权 CE 贡献，已经包含在 `loss_mix` 内。`teacher_decay` 为本步实际衰减。
- `q_mean` 对成功批次中原始全批的逐图高置信比例求均值，含被剔除配对，无有效区的图按 0 计。`batch_q_mean` 是每步 q_B 的算术均值。结构化事件保留 `batch_q_sum`、`high_conf_pixels`、`reliability_pixels`，后两者累计比值可能与步均值不同。
- `positive_target_updates` 显示窗口内正权重步数与成功步数。`effective_target_pixels` 累计每步 q_B 乘实际混入目标像元数，除以累计混入目标像元数得到 `effective_target_fraction`。`effective_tgt_hist` 按五类累计同样的权重。`target_loss_sum` 是目标贡献之和。
- 时间戳对应的 .log.json 中，`mix_train.window` 记录窗口，`checkpoint.mix_totals` 记录累计量，`pending_mix` 记录未满窗口。跳步记录原因和实际投递量，不计入成功更新。
- UDA 验证历史表的 `cumulative_` 列从同一步的已提交断点提取，表示自训练开始至该步的批级 q 均值、正权重步数、有效目标像元、有效比例与平均目标 CE 贡献。

- 每次验证提交后，终端与同时间戳的日志显示 `Iter(val) [k/15000] | Target Val | Potsdam IRRG | Student`（A1）、五类 IoU、F1、Precision、Recall 和 Support、整体指标与保存状态。切片损失仅作诊断。默认将前 4 个样本的 input.png、gt.png、prediction.png 保存到 `vis/target_val/iter_<步>/<样本>/`。仅保存断点时不重复打印。
- `val_history.csv` 是唯一主历史表，UTF-8 BOM，默认 30 行。每行来自同一运行同一步的 target_val 与已提交 checkpoint。先列 iter、mIoU_pct、best_mIoU_pct、best_iter、is_best 和五类 IoU，再列 mF1、OA、mAcc、mPrecision 及划分、域、视图、模式、方向、种子、运行和数量。NGMSeg 追加三个分组 IoU。百分数保留两位，未定义留空，零分记 0.00。is_best=1 表示当次刷新，最终最佳看末行 best_iter。选权仅使用原精度事件。
- 选权身份记录于 config.json 的 resume_identity.selection_identity 和 checkpoint，包含方向、目标视图、映射、归一化、划分、原图范围、窗口及影像和标签摘要。启动时计算一次。运行状态和事件关联身份摘要与最佳学生文件摘要。相同方向两种方法必须完全一致。对于仅目标光谱不同的方向，核对场景、窗口和标签，允许 RGB 与 IRRG 影像摘要不同。

### 单次运行历史导出

```bash
SO="$ROOT/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_source_only_warm_15k"
python -B tools/run_uda_baselines.py val-history --run-dir "$SO"
python -B tools/run_uda_baselines.py val-history --run-dir "$SO" --out-dir "$ROOT/validation_exports/A1_source_only_warm_15k_seed_2026"
```

第一条只读显示紧凑历史和最近一轮逐类表。第二条在父链及本次运行之外的空目录生成 val_history.csv 和 val_history.log。加 `--full` 可另存八位小数的 val_history_full.csv。Excel 占用时关闭文件后下一次验证自动补写，末次失败可重新导出。按 run_state.json 精确选择事件文件，续训只合并各段截至恢复点已提交的记录。运行中可忽略未写完的末行并提示。正在运行的旧进程不会热更新。

## 后续六对训练和独立测试（本轮不执行）

绝对路径脚本按序号串行训练，先执行全部 6 项 UDA，再执行全部 6 项 Source Only。两批均按 A1、A3、A4、C1、C2、C3 排列。每项在命令中显式传入 `--max-iters 15000`。

| 方向 | UDA 序号 | Source Only 序号 |
|---|---:|---:|
| A1 | 1 | 7 |
| A3 | 2 | 8 |
| A4 | 3 | 9 |
| C1 | 4 | 10 |
| C2 | 5 | 11 |
| C3 | 6 | 12 |

```bash
bash scripts/train_comparison_sam2_unet_absolute.sh
```

也可以分段执行同一套任务。与上方整批方式二选一。先运行六组 UDA，在 A1 第 500、1000、1500、2500 步观察批级 q、正权重更新、目标 CE、加权类别分布、Target Val 混淆矩阵的预测占比和 mIoU。保持 15,000 步预算，以免改变余弦调度。若长期零贡献或单类偏置，记录并排查。

```bash
bash scripts/train_comparison_sam2_unet_absolute.sh --from 1 --to 6
```

六组 UDA 完成后，再运行六组 Source Only。

```bash
bash scripts/train_comparison_sam2_unet_absolute.sh --from 7 --to 12
```

单独执行某项可令 `--from` 和 `--to` 相同。以上编号只适用于绝对路径脚本。普通比较脚本和 Python 比较入口仍按方向依次运行 Source Only、UDA。ISPRS、Goji 比较脚本各运行 6 项，子组内编号为 1–6。独立 Source Only 脚本覆盖各自全部四个方向，使用同一 15K 预算，默认纯余弦，不能替代带预热配对。

所有选中目录预检通过才会启动。每个方向在 `$ROOT/work_dirs/<方向>/` 下并排保存 `<方向>_sam2_unet_source_only_warm_15k` 和 `<方向>_sam2_unet_uda_targetbn_warm_15k`，不覆盖原目录。正式恢复须使用同方向、同配方、同 15K 预算的 latest，向单项训练命令传入 `--resume-from 原目录/latest.pth --work-dir 新目录`，移除初始权重参数。旧 10K 断点的余弦周期不同，不能接续到 15K。

审计、诊断及锁定写入 `$ROOT/results/uda_targetbn_warm/15k/comparison/seed_2026`。target_val_pairs.csv 列出每对来源、最佳步、分数、逐类 IoU 和百分点差。确认六对证据后分别执行以下独立操作。Test 不用于选权。

```bash
python -B tools/run_uda_baselines.py verify-source --group comparison
python -B tools/run_uda_baselines.py diagnose --group comparison --plots
python -B tools/run_uda_baselines.py lock --group comparison
```

v7 锁要求六对十二份完整的 15K 训练记录。每项必须完成 15,000 次成功更新且余弦周期一致。对齐源身份、验证身份和预训练摘要。UDA 还会核对最佳步及全程的目标混合像元、成功步和教师计数。UDA 最佳步对应的已提交断点须同时满足 `positive_target_updates > 0` 和 `effective_target_pixels > 0`。若未满足，保留真实最佳步并发出诊断，禁止用后续贡献补证或更换最佳学生。A3 与 A1、C3 与 C2 仅允许目标视图变化。

完整锁定后才可单独显式执行 `python -B tools/run_uda_baselines.py test --group comparison`。只加载各方向最佳学生。评测完成后通过 `python -B tools/run_uda_baselines.py summarize --group comparison` 汇总结果。跨方法增益为同方向 UDA 减 Source Only 的百分点差，允许负值。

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
