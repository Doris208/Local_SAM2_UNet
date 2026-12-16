# Source Only 与 EMA 跨域训练

[数据与方向](rs_domain_protocol.md) · [02H 监督入口](supervised_training.md) · [模型接入边界](#扩展接口)

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/experiments/sam2_unet/uda
A1=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
C3=configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py
python tools/train.py "$A1" --mode ema --plan
python tools/test.py "$C3" --mode source_only --split target_test --plan
```

计划只解析配置，不访问数据、学生或清单。实际运行需现有 PyTorch、NumPy、Pillow、Matplotlib 和支持 BF16 的 GPU。数据与预训练权重分别在 `/root/shared-nvme/datasets`、`/root/shared-nvme/weights/sam2_hiera_large.pt`。

## 远端短跑

```bash
S="$ROOT/smoke/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/smoke"
mkdir "$S"
SMOKE_DIR="$S/source" bash scripts/train_source_only_smoke.sh "$A1"
SMOKE_DIR="$S/ema" bash scripts/train_ema_smoke.sh "$A1"
SMOKE_DIR="$S/c3" bash scripts/train_ema_smoke.sh "$C3"
SMOKE_DIR="$S/probe" bash scripts/train_ema_smoke.sh "$A1" --probe-target
cat "$S/ema/part2/val_history.csv"
bash scripts/test_uda_smoke.sh "$A1" "$S/ema/part2" --mode ema
```

未指定 SMOKE_DIR 时脚本创建独立临时命名目录并打印路径。每次短跑对照连续 4 步、暂停 2 步和恢复到 4 步，边界使用 part1/latest.pth。核对批次、调度、随机状态、父段最佳及 CSV，损失绝对容差 1e-4、源 mIoU 1e-5、EMA 学生和教师末状态浮点容差 1e-5，整数精确匹配。仅短预算且打开 trace 时检查首个成功步的 Hiera、Adapter、三头、RFB 和解码器梯度，不增加训练前向。教师保持 eval、无梯度且与学生独立。短跑记录主头目标梯度，0.968 下无接收须核对跳过行为。单步 probe 置阈值 0，仅验证目标反传，禁止登记。回放脚本额外比较三头和切片导出，普通回放无需该审计。

## 单方向与续训

```bash
RUN="$ROOT/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_ema"
python tools/train.py "$A1" --mode source_only
python tools/train.py "$A1" --mode ema --stop-after-iters 1000
python tools/train.py "$A1" --mode ema --resume-from "$RUN/latest.pth" --work-dir "${RUN}_resume"
python tools/test.py "$A1" --mode ema --split source_val --run-dir "${RUN}_resume"
```

完整直跑去掉暂停参数并跳过恢复行，回放使用原运行目录。恢复必须另指定新目录和父 latest，不能更换方向、模式、种子、预算、批量、精度、策略、workers 或调度。恢复学生、教师、优化器、调度、scaler、未满窗口、两域交付位置和随机状态。允许只变更数据挂载前缀。源回放可改传明确的最佳学生位置参数，使用 `--run-dir` 才会自动对照原选权事件、像元数、图数和混淆矩阵。

### 训练与输出

- [公共配方](../configs/_base_/schedules/adamw_cosine_iter.py) 默认 BF16、批量 4、AdamW 6e-4、余弦调度、10000 成功步。每 10 步统计，每 500 步及末步验证源域。源三头 CE 权重 1、0.4、0.4。仅源不建目标流。
- [EMA 配方](../configs/_base_/uda/ema.py) 从学生独立复制教师。在共享几何的 weak 上做主头 FP32 softmax，valid 且置信度 ≥ 0.968 才接受，其他置 255。学生 strong 仅主头计算 CE，除以整批接受数，目标系数 1。零接受跳过学生目标分支。两次反传共用一次 AdamW。成功步 k 后按 `min(0.999,1-1/(k+1))` 平均可训练参数，复制所有学生缓冲区含 BN。源全 Ignore 或溢出只消费数据，不推进 EMA 或调度。
- 目录为 `$ROOT/work_dirs/<方向>/<配置名>_<方法>`，非默认种子加 `_seed_N`。可传 `--work-dir`。不覆盖已有运行，不猜最新。配置与身份在 config.json，进度、父链与实际日志名在 run_state.json。可视化在 vis/。
- 同前缀 .log 和逐行 .log.json 分别保存短文本和原精度事件。Iter 使用窗口末次实际 lr，time 为每成功步秒数，memory 为峰值 MiB。两模式按成功步平均。EMA 总损失和源损失分别用 total_sum、source_sum 除以更新数，目标贡献为两者之差，keep 为总接受数除以总有效数，不代表正确率。原按像元加权损失单列于事件。逐批轨迹需 `--trace-batches`。
- 只用源 Val 融合原图的未舍入 mIoU 严格提升选学生，首个有效零分可选，平分保留较早者。先发布 best_mIoU_iter_实际步.pth 和 latest.pth，再仅清理当前运行管理的旧 best。父目录只读，子目录独立继承。无有效验证前不生成 best。
- val_history.csv 在 checkpoint 提交后原子更新，UTF-8 BOM。默认 20 行，非整周期末步另计。is_best 表示当次刷新，最终赢家看末行 best_iter，来源看对应行 run_id。百分数列保留八位小数，缺类未定义留空，零分保留。NGMSeg 另记三个分组 IoU 及实际有效类。val_patch_loss 仅作诊断。EMA 的 target_updates 是该步累计贡献，仅源留空。表格占用时先关闭 Excel，下一次提交补写，也可在新诊断目录重建。续训只接入父链各恢复点前已提交的记录，表不参与选权。

## 分组与正式测试

```bash
G=isprs  # 另一组为 goji，合并批次为 all
B="$ROOT/results/$G/seed_2026"
python tools/run_uda_baselines.py plan --group "$G"
bash "scripts/train_comparison_${G}.sh"
python tools/run_uda_baselines.py diagnose --group "$G" --export-val-history
```

分组脚本适用于 isprs、goji。合并批次用 `python tools/run_uda_baselines.py train --group all`。单方法脚本为 `scripts/train_{source_only,ema}_{isprs,goji}.sh`。任选一种方式，不重复启动。仅源 A1→A3、C2→C3 默认复用，EMA 各自独立。全组默认 14 训、16 测、8 对，加 `--all-directions` 独立训练 16 次。多种子传 `--seed 2026 2027`，批次末级为 seed_2026_2027。计划、训练、诊断和锁定保持同组、种子和配置。额外诊断图用 `diagnose --plots`。

正式目标 Test 须单独决定。以下步骤在诊断和整批准入通过后才使用，锁定本身不启动测试。

```bash
python tools/run_uda_baselines.py lock --group "$G"
bash "scripts/test_comparison_${G}.sh"
python tools/run_uda_baselines.py summarize --group "$G"
python tools/run_uda_baselines.py freeze --group "$G"
```

单项示例适用已锁定的 ISPRS 批次，使用评价方向配置。单项与批量共用输出，批量会复核已完成项。单项可显式指定注册权重和 `--show-dir`，自选目录不自动纳入汇总。

```bash
python tools/test.py "$A1" --mode ema --split target_test --manifest "$B/protocol.lock.json" --eval mIoU
```

### 历史运行与登记

保留旧 `$ROOT/<方向>/<配置名>_<方法>/seed_N` 和 logs、configs 只读入口。按状态中布局选择唯一事件文件，禁止混读。旧锁 v1 或代码摘要不匹配的 v2 使用匹配源码查看，或以新 `--protocol-dir` 和 `--revision-note` 重新锁定原始证据。保留旧冻结目录，不替换学生，不复制成绩，不默认重训。

```bash
P="$ROOT/results/isprs/audit_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/results/isprs"
mkdir "$P"
python tools/run_uda_baselines.py plan --group isprs --protocol-dir "$P" --write-run-map "$P/runs.json"
# 仅将需要改用旧目录或续训子目录的条目指向实际绝对路径，例如 A1/ema/seed_2026
python tools/run_uda_baselines.py diagnose --group isprs --protocol-dir "$P" --run-map "$P/runs.json" --export-val-history
python tools/run_uda_baselines.py lock --group isprs --protocol-dir "$P" --run-map "$P/runs.json" --revision-note "复核原始训练证据"
```

后续动作沿用同一协议目录。若已查看测试成绩，需在修订说明披露用途。用于设计时锁定加 `--test-informed-design`，汇总和冻结继承。仅在汇总时披露的，冻结也要传入。重新锁定不会恢复盲测资格。

### EMA 最佳学生准入

- `target_updates`、`effective_ema` 仍为全程窗口诊断。另查 `best_run_id`、`best_iter`、`best_target_updates`、`best_effective_ema`、`best_ema_reason`。仅源的 EMA 资格为 null，原因是 not_applicable。
- 严格按源 Val 原图 mIoU 选权，平分取最早。继承 best 使用父段原 source_val 事件，只保留父运行至恢复点。每步累计数与窗口、断点和最终进度交叉核验。资格要求目标损失系数大于零，且截至最佳步（含本步）至少一次成功更新包含目标反传。最佳步为 0、全程为 3 仍不合格。无 best、缺字段或计数冲突时资格未知，按原因核对原始日志。
- 锁定和重读都检查完整矩阵，绑定最佳来源、选权分数、累计数、学生摘要和来源日志摘要。任一 EMA 不合格，整份清单不能进入单项或批量目标测试、正式增益汇总或冻结。仍可诊断和回放。不得改取次高、教师或 latest。若原始最佳学生确无贡献，补元数据不能改变结论。保留失败证据，另行决定是否预注册新实验。
- 有贡献仅说明目标损失参加过更新。梯度非零另看 `hook_confirmed_steps`，未开 trace 不影响准入。伪标签正确性和性能提升需独立证据，负迁移可正常报告。

### 训练条件与光谱补证

所有训练的 Hiera 原始文件 SHA-256 必须一致。每方向跨 seed 比较源配方、Train/Val 空间摘要、数量、策略和标签语义，另比较 EMA 的目标训练清单与策略。源空间摘要按 Train、Val 顺序绑定各自的 patch_metadata，包含文件基名与窗口，不含视图目录。A4−A2 和 C4−C3 只允许源光谱及其通道顺序和派生模型标识改变，目标训练记录须一致。

新 EMA 运行从内存中的无标签清单写入 `config.json` 的 `comparison_identity`，随日志纳入证据校验。A3−A1 和 C3−C2 改变目标视图。原始 records_sha256 含 view 和 image，因此另按固定顺序对数据集、域、Train、规范化样本 ID、tile、source_window、宽高计算 `target_train_space_v1` 摘要。它验证清单和空间关系，不能证明逐像元内容相同。

旧运行缺旁路文件时，lock 仅按需读取以下文件，先按训练时的排序规则匹配原 records_sha256 和样本数。可用 `--datasets-root` 重定位挂载。无需打开训练影像、标签或目标 Test。

- `potsdam/processed/metadata/train_images_{irrg,rgb}.jsonl`
- `mydataset/processed/30/metadata/train_images_{irrg,rgb}.jsonl`

原始摘要、空间、标签或策略存在实质冲突时拒绝锁定。若仅缺跨视图证据，锁中 `not_verified` 标明受影响对照。已核验的方法配对仍可汇总，相应光谱差值留空，汇总状态为 incomplete，禁止完整冻结。恢复原始匹配索引后换新目录重新锁定，不修改历史日志或 processed。建议在正式目标测试前解决缺证。

### 批次产物

批次目录为 `$ROOT/results/<组别>/seed_<种子列表>`。资源表的组织参考 PSSAL-DA 的[清单式开销分析](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/tools/analysis/benchmark_external_methods.py)。

| 位置 | 用途 |
|---|---|
| training_plan.json、registered/ | 仅编排训练时写入，按真实训练去重。单独手动训练可直接进入 lock 核验 |
| diagnostics/ | diagnostics.json、training_diagnostics.csv、training_resources.csv、可选的损失、源 Val、接受率与类别曲线 |
| protocol.lock.json、protocol.sha256.json、protocol.md | 实际预算、方向、身份、映射、源选权、父链、配置、代码和权重 SHA-256。只接受完整源验证和已提交的训练记录 |
| 方向/方法_seed_N/ | 每项独立结果。批量重启只跳过身份、输入文件和产物均完整匹配的项 |
| summary/ | summary.md、summary.json、isprs.md、ngmseg.md、baseline_results.csv、per_class_results.csv、paired_gains.csv、spectral_comparison.csv、training_diagnostics.csv、training_resources.csv、inference_resources.csv、增益图与 comparisons/ |
| frozen/ | 完整复核后的同套表图、baseline_snapshot.json、protocol.md、checksums.sha256、handover_04.md。引用证据，不复制大权重和数据 |

重复诊断与汇总使用短时间后缀避让。先对同方向同 seed 计算 EMA 减仅源的百分点变化，再汇总种子。报告负迁移。A3、C3 使用各自 RGB 目标。源回放另存 `$ROOT/replays/<方向>/<方法>_<运行标识>`。默认只导出原图，另用 `--export-patches` 回裁。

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

## 扩展接口

当前只交付默认关闭的函数契约。现有八份配置不增加开关，无新增参数、优化器组、状态键、损失、前向或随机操作。两个钩子都通过调用参数注入，不注册可训练对象。

### M1 四尺度特征

[SAM2UNet.forward](../SAM2UNet.py) 在 encoder 返回后、rfb1…rfb4 前调用 [feature_levels](../uda/extensions.py)。缺省 feature_hook=None 直接走旧路径。可调用 `student(image, feature_hook=observe, role='student')`。observe(levels, context) 接收四个按原顺序排列的浮点 BCHW 张量及 role、training。role 为 student 或 teacher，training 是当前模型训练状态。回调返回 None 作只读观察，或返回同形、同类型、同设备的四尺度结果。不得原地修改、detach、重建无关叶张量或留存训练图。接口检查 requires_grad 和明显断开的叶张量，真实梯度到达仍须在 04 单独验收。教师 eval/no_grad，学生源和目标前向各自遵循原 AMP 上下文。

### M2 在线伪监督

[uda.ema.predict](../uda/ema.py) 接受关键字 feature_hook 和 mask_hook。教师预测显式传入 feature_hook 时将 role 设为 teacher。select_pixels 在阈值与 valid_mask 相交后、写 255 前调用 [filter_pixels](../uda/extensions.py)。以下是无状态观察方式。

```python
def observe_features(levels, context):
    return levels

def observe_mask(confidence, classes, valid_mask, default_keep, counts):
    return default_keep

pseudo, stats = predict(teacher, weak, valid_mask, threshold, precision,
                        feature_hook=observe_features, mask_hook=observe_mask)
```

confidence 为 FP32，classes 为未屏蔽的 long 0–4，valid_mask 和 default_keep 为 bool，均为同设备、无梯度的 BHW。counts 提供默认 n_valid、n_keep。回调只读输入，返回 None 或同规格 bool 掩膜。最终再次与原 valid_mask 相交，拒绝位置写 255。按最终接受像元重算统计及整个批次 CE 分母。零接受沿用 03-D 跳过学生目标前向规则。本轮没有连续权重接口。M2 仅供 EMA 训练的目标 weak 预测，禁止在 Source Only、独立评价或目标真值路径接入。

### 04 的开发边界

- baseline 保持原身份。M1、M2、M1+M2 后续各自增加可追溯方法配置与消融登记，固定方向、seed、源协议、预算、融合及评价口径。
- 若引入可学习参数，需要同步修改模型构造和初始化、教师独立复制与 EMA/BN 策略、学生 AdamW 分组、断点参数顺序与 moment 校验、方法和续训身份、版本、独立最佳学生构造及严格加载。不得在教师和学生之间共享可训练实例。

训练路径不自动注入可学习模块。后续需明确学生源、学生目标与教师各自的调用，独立验收梯度和严格重建。开发只使用源 Val 和无标签目标 Train，保留原始基线及回放证据，不提前打开目标 Test。

## 公开实现与本项目边界

| 环节 | 核对的公开实现 | 本项目处理 |
|---|---|---|
| 实际 UDA 路径 | [3VI](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda/goji26IRRG2goji30RGB_hrda_3vi.py) 继承[同向公共配置](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda/pssalda_26irrg2_30rgb_ablation_common.py)，使用[消融工具](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda/pssalda_26rgb2_30rgb_ablation_utils.py)关闭四个可选项并启用 UDA，[ResNet101](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda/baseline_resnet/goji26IRRG2goji30RGB_baseline_resnet101.py) 继承该方向。[不带 3vi](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/configs/hrda/goji26IRRG2goji30RGB_hrda.py) 关闭 UDA，[train.py](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/tools/train.py) 拆回仅源 | 区分显式方法和真实数据流。本文只按源 Val 选权 |
| 多尺度 | [HRDA 论文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1999_ECCV_2022_paper.php)、PSSAL-DA [分割器](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/mmseg/models/segmentors/hrda_encoder_decoder.py)与[解码头](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/mmseg/models/decode_heads/hrda_head.py)、HRDA [分割器](https://github.com/lhoyer/HRDA/blob/c370b5b0fe3c6238993435819f9a8f1518c413b5/mmseg/models/segmentors/hrda_encoder_decoder.py)与[解码头](https://github.com/lhoyer/HRDA/blob/c370b5b0fe3c6238993435819f9a8f1518c413b5/mmseg/models/decode_heads/hrda_head.py)使用双分辨率、局部高分裁剪和学习式尺度注意力 | Hiera 四层来自一次输入。未复现 HRDA，不能把两者差异全部归因于骨干 |
| 模型 | [原版 SAM2-UNet](https://github.com/WZH0120/SAM2-UNet/blob/01598e5e9912ffb23f965ecbebf4d1dfecbaa56e/SAM2UNet.py) 冻结 Hiera 后加 Adapter，四个 RFB，三次上采样，三头回原尺寸 | [模型](../SAM2UNet.py) 保留未参与 forward 的 up4 键与优化器顺序。五类 [CE 及头权重](../utils/losses.py) 为本项目选择 |
| 教师与优化 | [PSSAL-DA DACS](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/mmseg/models/uda/dacs.py) 和 [HRDA DACS](https://github.com/lhoyer/HRDA/blob/c370b5b0fe3c6238993435819f9a8f1518c413b5/mmseg/models/uda/dacs.py) 的初始化、动态平均和多次反传一次优化，[PyTorch AveragedModel](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/optim/swa_utils.py) 的非平均缓冲区策略 | [训练器](../uda/runner.py) 成功更新后才做 [EMA](../uda/ema.py)，仅平均可训练参数并复制 buffers。不加 ClassMix 或 DACS 高置信比例赋权 |
| 目标监督 | [UniMatch](https://github.com/LiheYoung/UniMatch/blob/0324f3dd4a22128105a5eb135d2586c0bb3cc647/unimatch.py) 的弱强一致性按非忽略数归一，[MIC](https://arxiv.org/abs/2212.01322) 用 EMA 完整视图监督遮挡视图 | 按实际接受数归一，损失尺度不同。沿用同几何弱强视图，不引入遮挡或其他增强 |
| 研究边界 | [LFMDA 论文](https://pubmed.ncbi.nlm.nih.gov/40668721/) 与[实现](https://github.com/StuLiu/LFMDA/blob/88d9f2cda2e0c666611a0a8857240aaeb39a972b/tools/train_ssl_lfmda.py)使用基础模型蒸馏和伪标签改进，[DFUDA](https://github.com/ycheon1101/DFUDA) 提供特征对齐和伪标签改进先例 | 这些先例不能证明当前组合有效。比较同一 SAM2-UNet 下 EMA 相对仅源的变化 |
| 运行方式 | [PrecisionLoggerHook](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/mmseg/utils/precision_logger.py)、[独立测试](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/tools/test.py)、[分组脚本](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/scripts/train_comparison_20k.sh) | 原生 PyTorch，沿用路径启动、Iter 顺序和同前缀日志。默认种子折叠与 CSV 是本项目约定 |
