# SAM2-Hiera Large 跨域分割消融

## 问题与方法

同一组局部关系能否在下采样前帮助区分易混地物，并在自训练时削弱缺少依据的高置信错误？先看同波段 C2 的 Goji / Vegetation，再看相同方向的 C3 和城市跨波段 A3 的 Tree / Low Vegetation，最后看 A1、A4、C1。Potsdam 转换代码按 RGBIR 的 1/2/3 与 4/1/2 对应 RGB 与 IRRG，原始产品与实际挂载成品仍须独立核实。A1/A3 不能单独证明光谱因果。

|组|配置末段|教师结构|混合目标权重|
|---|---|---|---|
|00 只读 UDA|_sam2_unet.py|无|q_B|
|M1|_sam2_unet_M1.py|仅调制 Adapter|q_B|
|M2|_sam2_unet_M2.py|raw_hiera|q_B r|
|联合|_sam2_unet_M1_M2.py|m1_shared|q_B r|

配置仅继承原数据集基文件。共享参数在 `configs/_base_/uda/structure.py`，模型和启用项、配置、实现摘要参与身份校验。保留原 UDA 容器版本，新增变体身份 `hiera-transition-evidence-v1`。新增层在原权重初始化之后使用隔离的分模块种子。四 RFB、up1–3、主头和两辅助头不变，up4 仍未调用。参数量增量见 config.json 的 environment。

**M1** 在索引 2、8、44 的冻结块前，取输入分辨率 1/4、1/8、1/16 和 144、288、576 通道。F1 去有效 3×3 局部均值后与 F1 分别面积池化、归一化，再等权拼接归一化为 U。浅层残差和当前特征各投影 16 通道，经 GN、GELU 拼接为 P，深度卷积与逐点卷积得到归一化 Z。令 d0、d1 为 U、Z 的余弦距离，b 为 |P_i−P_j| 经线性映射后的 sigmoid。八邻域亲和度 a=exp(−((1−b)d0+b d1)/0.2)，无效 Z 回退 d0，越界、填充、自环、无参考的边为零。对称边只算一次。

令 A=Σa，δ=Σa(h_j−h_i)/max(A,ε)，h 是原降维后的 GELU 输出。将 h+λ min(1,A/4) sigmoid(W[h,P,|δ|]) Vδ 经原升维和 GELU 加回块输入，V 初始单位阵，λ 初始 0.1。无邻居退回原 prompt。教师与学生按相同路径前向。第一阶段输出保留，后续三阶段在单次编码中传播调整。

**M2** 源图 up3 特征 detach 后由 1×1 卷积读出五类证据 e=softplus(z)，α=1+e，S=Σα。源损失为主 CE + 0.4×两辅助 CE 之和 + 0.1×有效 GT 上的 mean[ψ(S)−ψ(α_gt)]。255 在索引前过滤。证据层单独接收证据梯度，随学生参加 EMA。混合及正式推理不执行此头。

教师弱图仅由主头产生 y。E=1−5/S，D=max(0,e_y−max_{k≠y}e_k)/(Σe+ε)。原概率在第一阶段网格按有效面积平均，按未归一化 a 聚合邻居、除以 max(A,ε)，最近单元映射后取原像素 y 的支持度 R_str。至少两个 a≥0.5，单元主导伪类比例≥0.75 且等于 y 时 g=min(1,A/4)，否则 g=0。M2 单组用 exp(−d0/0.2)，联合组直接用教师首个动态瓶颈聚合的 affinity_s1.detach()。R=(1−0.5g)ED+0.5g R_str，r=1−0.5(1−R)。整个核查先于 ClassMix 且无梯度。

q_B 在符合混合条件的弱目标有效像素上、源覆盖前统计 conf≥0.968 的比例。教师 BN 的 keep 与配对 ok 分开。混合主头损失为 (Σ源区 CE + Σ目标区 q_B r CE)/有效混合像素数，忽略及填充权重 0。q_B=0 不补权。源与混合顺序反传，累计到同一次 AdamW 更新，成功步后 EMA 更新教师。只有源 Train GT 和目标 Train 无标签影像参与优化。

**依据与限制**　[Bridge，TGRS 2026](https://doi.org/10.1109/TGRS.2026.3673710) 提供空间先验适配思路。[HESS，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Mai_From_Softmax_to_Dirichlet_Evidential_Learning_for_Semi-supervised_Semantic_Segmentation_CVPR_2026_paper.pdf) 式（8）（11）（13）启发证据分析。将共享证据等分给相关类别保持总量，固定 S 时 u=K/S 无法单独刻画类别竞争，故另算针对 y 的 D。这里独立实现，不引入完整 SPM、DITA、DAI 或超证据子集映射。语义与证据共享特征，源证据可能跨域失效，整块一致错分也可能被邻域支持。高置信错误是否突出、结构是否稳定、联合是否有增益均待验证。联合与 M2 的结构来源不同，精度最高也不能单独证明协同或跨骨干普适性。

## 远端操作

在已有项目目录覆盖文末清单。先检查计划和原 C2 教师，再单独验收。所有训练从相同 sam2_hiera_large.pt 初始化。正式单项 15000 成功步，seed 2026，Bs=Bt=4，BF16，AdamW 6e−4，1500 步预热乘全局余弦，每 500 步按独立 Target Val 全图全局 mIoU 严格提高选学生，平分保留较早步骤。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
python -B tools/check_sam2_structure.py
bash scripts/train_sam2_ablation.sh --plan
bash scripts/train_sam2_ablation.sh --plan --task C2 --variant M1_M2 --smoke
python -B tools/sam2_ablation.py teacher --task C2 --variant baseline
python -B tools/sam2_ablation.py accept --plan --tag pilot01
python -B tools/sam2_ablation.py accept --run --tag pilot01
```

验收只用真实数据和预训练权重。独立进程先查公共初值、置零等价、48 块执行次数、输入与 X2–X4 差异、非方形与填充、无绕回、梯度隔离。随后 C2 三组各 4 步，第 2/4 步验证与保存，联合另做 2+2、严格比较样本、掩膜、权重、模型与 EMA、优化器、调度、随机流和统计，回放恢复组最佳学生，再做 A3 联合 4 步。结果在 `/root/shared-nvme/experiments/sam2_unet/smoke/pilot01`，重跑换 tag。变体短跑单独启用确定性算法和 CUBLAS 工作区，正式配方不变。若当前 PyTorch/CUDA 不支持某确定性算子，保留报错，不能据此认定恢复一致。出现 UNVERIFIED 时，核对后续真实正贡献步、门控回退和权重变化，不调整阈值。显存和耗时含审计开销。

确认短跑后，首轮和余下 15 项按以下顺序分段执行。队列为 C2、C3、A3、A1、A4、C1，每方向 M1、M2、M1_M2。无参数只展示计划，--from/--to 在过滤后按 1 起算，含两端。

```bash
bash scripts/train_sam2_ablation.sh --run --task C2 --variant all
python -B tools/sam2_ablation.py diagnose --plots
for v in M1 M2 M1_M2; do python -B tools/sam2_ablation.py teacher --task C2 --variant "$v"; done
# 查看 C2 结果后再执行
bash scripts/train_sam2_ablation.sh --run --task all --variant all --from 4 --to 18
python -B tools/sam2_ablation.py diagnose --plots
```

以下是互斥替代场景。已有目录会拒绝覆盖，不能将单项、分段和全量依次运行。

```bash
bash scripts/train_sam2_ablation.sh --run --task C2 --variant M1_M2 --smoke --tag single01
bash scripts/train_sam2_ablation.sh --run --task C2 --variant M1_M2
bash scripts/train_sam2_ablation.sh --run --task all --variant all
```

C2 联合组另选暂停、续训与独立 Val 回放时，用下面的命令替代该项直接训练。注册默认引用每个方向原 15K UDA 的标准目录。若有续训目录，可在 teacher、diagnose、lock 加 `--run-map /绝对路径/runs.json`，JSON 键为 C2/baseline、C2/M1_M2 等，仅指定改变的项，值为同级运行目录的绝对路径。不要指向 latest.pth、SO、DINO 或短跑目录。

```bash
d=goji26IRRG2goji30IRRG
cfg="configs/sam2_unet/${d}_sam2_unet_M1_M2.py"
root=/root/shared-nvme/experiments/sam2_unet
work="$root/work_dirs/$d/${d}_sam2_unet_M1_M2_uda_targetbn_warm_15k"
python -B tools/train.py "$cfg" --mode uda --stop-after-iters 7500
python -B tools/train.py "$cfg" --mode uda --resume-from "$work/latest.pth" --work-dir "${work}_resume"
python -B tools/test.py "$cfg" --mode uda --split target_val --run-dir "${work}_resume"
printf '{"C2/M1_M2":"%s"}\n' "${work}_resume" > runs.json
python -B tools/sam2_ablation.py diagnose --run-map "$PWD/runs.json"
```

**完整锁定与独立 Test**　先核实六方向各四组，缺项只报告。lock 校验同方向训练与选择身份、同一预训练摘要、完整事件与恢复链、best/latest、最佳步前累计正贡献及代码摘要。不读取 Test 影像或标签。若采用续训，在 lock 同样提供 run-map。只有手动执行 test 才启动 Test。summary 只复核已导出的结果。

```bash
python -B tools/sam2_ablation.py lock --tag study01
lock=/root/shared-nvme/experiments/sam2_unet/results/sam2_ablation/study01/ablation.lock.json
# 研究方案与 24 项记录全部锁定后，再单独手动执行
python -B tools/sam2_ablation.py test --manifest "$lock"
python -B tools/sam2_ablation.py summary --manifest "$lock"
```

保留原 12 项 baseline 注册、命令和严格校验。历史锁逐文件校验当时的公共源码，若已锁定则须使用与其代码清单匹配的原版本复验该旧锁。新登记只读核查原 UDA 训练产物，无需重训，也不改写旧锁。新组开始后不要混用不同实现摘要的权重。

## 如何读诊断

- 训练事件的 source_train 为有效源像素聚合的分割 CE。mix_train 中 source_seg、evidence_raw、evidence_weighted、source_total、loss_mix_source、loss_mix_target、loss_total 为窗口内成功步均值。有效目标量按混合后目标权重 FP64 求和，effective_target_fraction 为该量除以混合目标有效数。E、D 各十个等宽箱，冲突率、r 和结构有效比例按有效弱目标像素统计，support_mean 仅计门有效像素。教师三处 transitions 依次给出残差范数和与瓶颈范数和之比、活跃格通道门均值、有效边比例、归一化核平方和均值、λ。首个成功步在 vis/weak_support 保存同一弱图的支持、有效门和覆盖前目标权重。
- 诊断与汇总写在 `results/sam2_ablation`。diagnose 的 comparison.csv 按 A1、A3、A4、C1、C2、C3 给出四组最佳学生 mIoU 百分数与联合减各组的百分点，保留负值。details.csv 的逐类 IoU 和类别对误判率用 0–1，按各自 GT 行有效数为分母，顺序为 Goji→Vegetation 及反向，或 Tree→Low Vegetation 及反向。缺项留空。
- teacher 默认读取同方向 15000 步 latest EMA，固定 eval BN、batch 1，与训练目标批统计不同。仅有学生 best 时显式加 --student-proxy，并单列实际步数。每个原像素只用按 tile、stem 固定顺序首次覆盖的原生窗口，先预测再对照 GT，排除 255。此口径与正式选权的重叠 logits 均值不同。coverage.csv 给出 ≥0.968 的数量、覆盖率、错误率、混淆矩阵和类别对率，每 tile 对有效像素按置信度、E、ED、R 降序稳定排序，平分按原图行列顺序，取 floor(80%/95% × 有效数)，逐 tile 汇总混淆计数，报告实际覆盖。边界为整 tile 四邻接有效异类两侧，Car / Road 仅作小目标敏感类代理，IoU 限于保留区域。空分母为 null 或 CSV 空值。
- summary.json 报告原始与学习关系在相同有效有向邻居对上的同类和异类均值，排除混杂及无有效 GT 单元，contact 只统计接触异类的中心。联合组的 R_raw 使用同次 F1、相同 y 与证据重算无参数关系。比较 Σ(r×错)/Σr 与同总量均匀权重错误率，仅能作为离线筛选诊断，不能替代等权重重训。先检查高置信错误、边界损伤和同向错分，再解释跨组变化。

## 覆盖上传清单

从本地项目根目录按相对路径覆盖到 `/root/projects/Local_SAM2_UNet`，包含 11 个修改文件和 28 个新增文件，无删除项。保持脚本 LF，不上传实验、数据、权重或缓存。

```text
configs/_base_/uda/structure.py
configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet_M1.py
configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet_M1_M2.py
configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet_M2.py
configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet_M1.py
configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet_M1_M2.py
configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet_M2.py
configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet_M1.py
configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet_M1_M2.py
configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet_M2.py
configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet_M1.py
configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet_M1_M2.py
configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet_M2.py
configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet_M1.py
configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet_M1_M2.py
configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet_M2.py
configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet_M1.py
configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet_M1_M2.py
configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet_M2.py
docs/SAM2_Hiera_M1_M2.md
scripts/train_sam2_ablation.sh
tools/check_sam2_structure.py
tools/sam2_ablation.py
uda/ablation_protocol.py
uda/checkpoint.py
uda/config.py
uda/diagnostics.py
uda/evaluation.py
uda/mecm.py
uda/protocol.py
uda/reliability.py
uda/run_io.py
uda/runner.py
uda/runtime.py
uda/structure.py
uda/teacher.py
uda/teacher_diagnostic.py
uda/train_config.py
uda/variants.py
```
