# DINOv2-L/14 加四级特征适配的同协议对照

## 保护 SAM2 结果

本次本地基线是 `doris` 的 `9d51221670e83879bcab856c614fc09a03677caf`，修改前工作区干净。保留远端原项目和全部原实验，尤其是运行中或已有锁的版本。将下列文件按相对路径上传到同一版项目的**独立代码副本**，例如 `/root/projects/Local_SAM2_UNet_dinov2`。原项目请勿覆盖。

旧锁逐文件核对 SHA-256。回放旧实验时进入与旧锁匹配的原目录，使用原环境、原命令和原锁。若需从 Git 还原，另取原提交并恢复锁定时的本地差异和行尾，确认与锁中各文件摘要一致。即使计划相同，共享代码更新也会使旧锁拒绝复测。不要重签旧锁或改写旧记录。

### 增量上传清单

```text
DINOv2UNet.py
configs/models/dinov2_vitl14_unet.json
datasets/uda_dataset.py
uda/baselines.py
uda/checkpoint.py
uda/config.py
uda/data.py
uda/diagnostics.py
uda/evaluation.py
uda/models.py
uda/protocol.py
uda/reports.py
uda/runner.py
uda/runtime.py
uda/train_config.py
scripts/train_baselines_dinov2.sh
scripts/smoke_baselines_dinov2.sh
third_party/dinov2/LICENSE
third_party/dinov2/__init__.py
third_party/dinov2/models/vision_transformer.py
third_party/dinov2/layers/attention.py
third_party/dinov2/layers/block.py
third_party/dinov2/layers/drop_path.py
third_party/dinov2/layers/layer_scale.py
third_party/dinov2/layers/mlp.py
third_party/dinov2/layers/patch_embed.py
docs/dinov2_baselines.md
```

沿用 doris、PyTorch 原生 SDPA、NumPy 和原工程依赖（含 Hydra）。无 Hub、xFormers、MMCV 或联网安装要求。保留脚本 LF 行尾，首次运行后保持代码字节不变。用户单独下载 [Meta 普通版权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) 至 `/root/shared-nvme/weights/dinov2_vitl14_pretrain.pth`，与 Hiera 权重并列。新训记录实测 SHA-256，严格加载无 register 的原始字典。独立评价及续训只加载完整实验状态。

## 训练顺序

| UDA | 预热 SO | 方向 | 数据定义 |
|---|---|---|---|
| 01 | 07 | A1 | vaihingenIRRG2potsdamIRRG |
| 02 | 08 | A3 | vaihingenIRRG2potsdamRGB |
| 03 | 09 | A4 | potsdamRGB2vaihingenIRRG |
| 04 | 10 | C1 | goji30IRRG2goji26IRRG |
| 05 | 11 | C2 | goji26IRRG2goji30IRRG |
| 06 | 12 | C3 | goji26IRRG2goji30RGB |

12 次分别从官方权重初始化。方向文件名沿用 `_sam2_unet.py`。运行目录在 `/root/shared-nvme/experiments/sam2_unet/work_dirs/<方向>/<方向>_dinov2_vitl14_unet_{uda_targetbn_warm,source_only_warm}_15k`。短跑在同根的 `smoke/<方向>/`。协议在 `results/dinov2_vitl14_unet/uda_targetbn_warm/15k/comparison/seed_2026`。脚本按自身位置定位项目，只需调整 cd 行。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet_dinov2
bash scripts/train_baselines_dinov2.sh --plan
python -B tools/run_uda_baselines.py plan --group comparison --backbone dinov2_vitl14
bash scripts/smoke_baselines_dinov2.sh --plan
bash scripts/smoke_baselines_dinov2.sh
```

短跑依次执行 A3 UDA、A3 SO、C3 UDA，各 4 步，验证和断点在 2、4 步。再独立执行 A3 UDA 的 2+2 步，比较直跑和续训的事件、权重与优化器摘要，回放续训选中的 Target Val 最佳学生。已有输出会终止脚本，不自动覆盖。确认下列证据后再启动正式批次。

- `config.json` 的 initialization、environment 和时间戳日志记录权重摘要、SDPA、总参数、分组和扣除未调用 up4 的实际训练参数。核对 512→518→37，四级通道 144/288/576/1152，空间 128/64/32/16。1024 原生验证对应 1036→74，三头始终恢复输入尺寸。C 组按实际 native 尺寸。
- 时间戳 `.log.json` 的 model_check、teacher_check、tail_check、batch、target_val、checkpoint 核对冻结与梯度、师生独立、EMA、目标 BN 恢复、有效区、每步秒数、训练与验证峰值显存。短跑含审计开销。q_B 为零照实记录，正式锁定要求截至最佳步已有正权重目标贡献。严格恢复核验若失败，检查首个不同的事件、GPU 算子和随机状态。
- 重点看 ISPRS 1024 验证峰值。若显存不足，按报错区分前向、反传和验证，检查 SDPA 内核，必要时评估仅对学生 Transformer block 启用非重入激活检查点。本版未自动开启，也不会改变批量、分辨率或整图评价。

若旧版短跑停在 `verify-resume`，先复用原始 A3 UDA 的 `_4steps`、`_4steps_pause`、`_4steps_resume` 三个目录。通过后才回放 Target Val，回放结果写入独立的 `results/dinov2_vitl14_unet/uda_targetbn_warm/15k/replays` 目录。原短跑目录只读，不启动训练或 Test。

```bash
bash scripts/smoke_baselines_dinov2.sh --verify-only
```

若旧记录缺失或需要排查非确定性，以下命令只重做 A3 UDA 的 4 步直跑与 2+2 步分段训练，再核验并回放 Target Val。新目录以 `_4steps_deterministic`、`_4steps_deterministic_pause`、`_4steps_deterministic_resume` 结尾。若新目录已有完整结果，使用 `--verify-only --deterministic` 复查。

```bash
bash scripts/smoke_baselines_dinov2.sh --resume-check-only --plan
bash scripts/smoke_baselines_dinov2.sh --resume-check-only
```

只有脚本内的 A3 UDA 恢复对照启用 `--deterministic-smoke` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。独立回放继承检查点中的确定性设置，正式训练保留原配方。

DINOv2 跨运行比较仅对列入白名单的浮点损失、置信度和分支损失统计使用 `rtol=1e-5`、`atol=1e-7`。数据顺序、掩膜、类别统计、q_B、调度、状态摘要和 Target Val 选权证据仍须严格一致。日志按暂停时已消费的批次数区分 `pre-resume` 和 `post-resume`。若第 2 步摘要已不同，先排查两次独立启动的输入和计算环境。若第 2 步相同而第 4 步不同，优先检查恢复后首批、数据流位置、教师更新和优化器状态。

正式训练在以下两种方式中选一种。单项可用相同起止编号，如 `--from 02 --to 02`。若部分任务已经启动，请只指定剩余范围。

```bash
bash scripts/train_baselines_dinov2.sh
# 分段执行时，用下面两行替代上面一行
# bash scripts/train_baselines_dinov2.sh --from 1 --to 6
# bash scripts/train_baselines_dinov2.sh --from 7 --to 12
```

## 中断恢复示例

仅当 A3 UDA 有未满 15000 步的有效 latest 时执行。保留父目录，只写入新的同级目录。若 SO 恢复，保留 `--mode source_only --warm-source`。不要传预训练参数。下例创建一个新映射文件，拒绝覆盖已有文件。

```bash
d=vaihingenIRRG2potsdamRGB
p=/root/shared-nvme/experiments/sam2_unet/work_dirs/$d/${d}_dinov2_vitl14_unet_uda_targetbn_warm_15k
python -u tools/train.py configs/sam2_unet/${d}_sam2_unet.py \
  --backbone dinov2_vitl14 --mode uda --seed 2026 --max-iters 15000 \
  --datasets-root /root/shared-nvme/datasets --resume-from "$p/latest.pth" --work-dir "${p}_resume1"
map=/root/shared-nvme/experiments/sam2_unet/dinov2_vitl14_unet_a3_resume1.json
( set -C; printf '{"A3/uda/seed_2026":"%s"}\n' "${p}_resume1" > "$map" )
```

恢复后在下列 verify-source、diagnose、lock 三个命令末尾都加 `--run-map "$map"`。多次恢复需在同一映射中登记各项最后的目录。Test 与汇总直接读取锁。

## 完成六对后

先核实 Source Only 和诊断。检查通过再单独锁定，确认锁后才可显式启动独立 Target Test。训练、诊断和锁定均不启动 Test。

```bash
python -B tools/run_uda_baselines.py verify-source --group comparison --backbone dinov2_vitl14
python -B tools/run_uda_baselines.py diagnose --group comparison --backbone dinov2_vitl14 --plots
```

```bash
python -B tools/run_uda_baselines.py lock --group comparison --backbone dinov2_vitl14 --preds-in-run
```

```bash
python -B tools/run_uda_baselines.py test --group comparison --backbone dinov2_vitl14
python -B tools/run_uda_baselines.py summarize --group comparison --backbone dinov2_vitl14
```

## 论文口径

采用 [Meta DINOv2 固定版本](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) 的普通 ViT-L/14，源码裁剪和相对导入见 `third_party/dinov2/__init__.py`，许可为 Apache-2.0。取层参考 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/depth_anything_v2/dpt.py) 的零基 4/11/17/23。仅模型内部右下补零。按原图范围分轴计算 FP32 双线性采样权重，使用边界复制，保留特征梯度。DINOv2 有 24 个 Adapter，另有 4 个无偏置 1×1 投影，共增加 2,211,840 个投影参数。Hiera Large 有 48 个 Adapter，无上述投影。两者共享四 RFB、三头及 warm_15k 配方，按独立 Target Val 全图全局 mIoU 严格提升选学生，平分取早。后续分别报告每种主干内「加入创新后的 UDA − 该主干 UDA 基线」。
