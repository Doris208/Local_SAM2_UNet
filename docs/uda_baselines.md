# 03-F 基线实验与归档

入口为 `tools/run_uda_baselines.py`。参考 [PSSAL-DA 分组脚本](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/scripts/train_comparison_20k.sh) 和[清单式开销分析](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/tools/analysis/benchmark_external_methods.py)，使用本项目现有原生训练配方和源 Val 最佳学生。训练、锁定、目标测试分别显式执行。

## 最短流程

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/experiments/sam2_unet/uda
P="$ROOT/baselines/seed_2026"
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
COMMON=(--group all --seed 2026 --protocol-dir "$P")
python tools/run_uda_baselines.py plan "${COMMON[@]}"
python tools/test.py "$CFG" --mode ema --split target_test --plan
```

默认每个 seed 有 6 个仅源、8 个 EMA 训练，16 项正式评价，8 个同种子配对。仅源 A3 固定取 A1、C3 固定取 C2，完整源身份必须与该评价方向 EMA 的源身份一致。EMA 不复用。用 `--all-directions` 可在训练前指定 8+8，train、diagnose、lock 保持该选项。锁定后动作直接使用清单。多个种子显式指定 `--seed 2026 2027` 和新目录，两种子默认 28 次训练、32 项评价、16 对。计划不读取任何实际运行或数据。

已有结果先做[源回放](uda_evaluation.md)，并检查训练记录。缺项时仍可诊断。

```bash
RUN="$ROOT/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_ema/seed_2026"
bash scripts/test_uda_smoke.sh "$CFG" "$RUN" --mode ema
python tools/run_uda_baselines.py diagnose "${COMMON[@]}"
```

**只有需要补训练才运行下一条。** 每项在独立进程中按原 CLI 串行训练，失败即止，完成后不打开目标 Test。已完成且相符的默认目录只登记。已齐全可跳到锁定。

```bash
python tools/run_uda_baselines.py train "${COMMON[@]}"
```

按需再运行 diagnose。确认真实训练、日志和协议后执行锁定，锁定不打开目标 Test 或目标 GT。

```bash
python tools/run_uda_baselines.py lock "${COMMON[@]}"
```

**目标 Test 属于正式报告数据。** 若还要进行 04 设计，可停在锁定阶段。确认允许查看目标结果后再分开执行以下命令。单项命令见[独立评价手册](uda_evaluation.md)，使用同一个输出索引。

```bash
python tools/run_uda_baselines.py test "${COMMON[@]}"
python tools/run_uda_baselines.py summarize "${COMMON[@]}"
python tools/run_uda_baselines.py freeze "${COMMON[@]}"
```

## 分组、重定位与续训

单组独立运行时，以下为只读计划。去掉 --plan 才会执行对应动作。默认单组目录分别为 `$ROOT/baselines/isprs/seed_2026` 和 `$ROOT/baselines/goji/seed_2026`。每组独立 7 个训练、8 个测试、4 对。goji 对应内部 ngmseg。

```bash
bash scripts/train_comparison_isprs.sh --plan
bash scripts/train_comparison_goji.sh --plan
bash scripts/test_comparison_isprs.sh --plan
bash scripts/test_comparison_goji.sh --plan
```

实际单组示例，已训练时省略第一条。另一组把 isprs 换成 goji。

```bash
bash scripts/train_comparison_isprs.sh
python tools/run_uda_baselines.py diagnose --group isprs
python tools/run_uda_baselines.py lock --group isprs
bash scripts/test_comparison_isprs.sh
python tools/run_uda_baselines.py summarize --group isprs
python tools/run_uda_baselines.py freeze --group isprs
```

两组已完成训练时，全组锁定按精确默认训练目录重新核验证据，无需重训。自定义运行用同一映射合并，不复制权重。独立锁的目标评价不可混入另一协议。

- 训练前按需统一传 `--source-batch-size 2 --target-batch-size 2 --precision bf16 --max-iters 10000 --val-interval 500 --checkpoint-interval 500 --log-interval 10 --num-workers 4`。EMA 可显式设置 `--ema-alpha-max`、`--pseudo-threshold`、`--lambda-target`。train、diagnose、lock 使用相同设置，精度或显存问题请另立协议并同步调整两方法。默认值来自[共用配方](../configs/_base_/schedules/adamw_cosine_iter.py)和 [EMA 配方](../configs/_base_/uda/ema.py)。
- 可用 `--datasets-root` 指定数据挂载和 `--hiera-checkpoint` 指定原始权重。锁定后 test 只允许重定位相同数据和设置评价 worker 或导出切片。使用不同配置或种子时指定新的 `--protocol-dir` 与新训练路径，锁定时以 `--revision-note` 写清变更。
- 生成可编辑模板为显式写入动作，不会覆盖已有文件。映射键格式为 `A1/ema/seed_2026`，值为绝对运行目录。保留需要修改的键即可。运行中、暂停、失败或不兼容目录均不会覆盖。

```bash
MAP="$P/run_map.json"
python tools/run_uda_baselines.py plan "${COMMON[@]}" --write-run-map "$MAP"
```

中断后仅在确认父运行、原命令及预算后执行以下示例。另有手动覆盖时在命令中复用。将映射中的 A1/ema/seed_2026 指向新目录，再诊断并锁定。禁止使用 best 续训或在父目录继续写入。

```bash
python tools/train.py "$CFG" --mode ema --resume-from "$RUN/latest.pth" --work-dir "$ROOT/a1_ema_resume_01"
python tools/run_uda_baselines.py diagnose "${COMMON[@]}" --run-map "$MAP"
python tools/run_uda_baselines.py lock "${COMMON[@]}" --run-map "$MAP"
```

## 证据与产物

| 位置 | 用途 |
|---|---|
| training_plan.json、registered/ | 仅编排训练时写入，按真实训练去重。单独手动训练可直接进入 lock 核验 |
| diagnostics/唯一ID/ | diagnostics.json、training_diagnostics.csv、training_resources.csv、各训练的损失、源 Val、接受率与类别曲线 |
| protocol.lock.json、protocol.sha256.json、protocol.md | 实际预算、方向、身份、映射、源选权、父链、配置、代码和权重 SHA-256。只接受完整源验证和已提交的训练记录 |
| evaluations/ | 每项独立结果。批量重启只跳过身份、输入文件和产物均完整匹配的项 |
| summaries/唯一ID/ | summary.md、summary.json、isprs.md、ngmseg.md、baseline_results.csv、per_class_results.csv、paired_gains.csv、spectral_comparison.csv、training_diagnostics.csv、training_resources.csv、inference_resources.csv、增益图与 comparisons/ |
| frozen/ | 完整复核后的同套表图、baseline_snapshot.json、protocol.md、checksums.sha256、handover_04.md。引用证据，不复制大权重和数据 |

读日志时逐段核实 run_id、parent、resume、checkpoint 和继承 best，只保留父运行至实际恢复点。旧 Source Only v1 的用途依赖预登记正式预算与完整运行证据，四步短跑和诊断目录不能登记。真实运行仍须能访问原有日志。损坏 JSON 行、缺失更新、错误选权和身份冲突均需回到原始运行定位，不修改旧权重。独立目标评价读取锁定证据，不重建父链。冻结前后复核原日志、权重、评价摘要和全局矩阵。已冻结目录受程序写入保护。任何变更另建版本。

诊断按成功窗口汇总。覆盖率为总接受数除总有效数，零接受率为零接受批数除成功批数。类别占比、有效区和接受区置信度按像元加权，目标 CE 按实际损失像元加权，联合损失逐成功步平均。target_updates 与 hook_confirmed_steps 分开，后者为追踪中确证的步数，未追踪时 0 不能推断没有梯度。覆盖率不代表正确率。全程零贡献或 lambda 为 0 时标为 ineffective_ema，保留失败证据，不能冻结为有效 EMA 基线。

训练窗口秒数含取批，data_wait_s 是其中等待时间。source_samples_per_s 按完成窗口实际消费源样本计算。wall_span_s 来自首末事件时间戳，含跨段停顿，不包括首次日志前初始化。旧日志没有记录的字段或无有效分母记录 null，原因见 diagnostics.json。显存单位 MiB。速度比较需同设备、尺寸、精度、热身和导出设置。

JSON 和 CSV 保留原始分数，论文表乘 100。配对先验证协议、方向、seed、输入、GT、类别与窗口身份。增益为 100 × (EMA − Source Only)，单位百分点。负值按未舍入值判为负迁移，允许冻结。光谱差异分方法报告 A3−A1、A4−A2、C3−C2、C4−C3，依次改变目标、源、目标、源光谱。各组单独汇总，先逐种子配对再计算均值、样本标准差、n，并对方向等权平均。只有一个种子时样本标准差为 null。比较图覆盖全部匹配图幅，图例在同一目录。NGMSeg 场景数按实际测试 tile 去重，同一场景不同切片或种子不增加地理独立性。

同方向各方法与各种子都必须使用相同的测试输入。汇总目录下的 `comparisons/<方向编号>/seed_<种子>/` 包含图例、同坐标四联图以及两种方法分别按 GT 行归一化的混淆矩阵。阶段分别为 planned、locked、evaluated、frozen，缺项为 incomplete。若测试结果参与了后续设计，summarize 与 freeze 都附加 `--test-informed-design`，保留披露。后续证据要求见[04 交接](uda_extensions.md)。

出错请保留命令、traceback、对应 run_state.json、logs、configs 和控制台摘要。已占用或损坏的评价目录不会自动清理，保留原目录并用新协议目录重新登记同一合规权重。不得根据目标成绩选择另一学生、修改阈值或筛选种子。
