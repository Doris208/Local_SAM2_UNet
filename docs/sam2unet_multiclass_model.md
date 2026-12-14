# SAM2-UNet 多类别模型接口

SAM2-UNet 使用 SAM2 Hiera Large 提取四级特征。每个 Hiera Block 前的 Adapter 由 `prompt_learn` 学习特征残差，四个 RFB 统一解码侧的通道数，U-shaped Decoder 通过 `up1`、`up2` 和 `up3` 逐级融合跳跃连接。`up4` 保留在模型结构和 `state_dict` 中。模型输入为影像张量，可直接用于无人工提示的分割。[原版 SAM2-UNet](https://github.com/WZH0120/SAM2-UNet)

## 权重和参数

`SAM2UNet(checkpoint_path=None, num_classes=1)` 保留旧的第一个位置参数。指定的 `checkpoint_path` 由 `build_sam2` 按原有流程严格加载，使用 `sam2_hiera_l.yaml` 和原版 SAM2 Hiera Large 预训练文件 `sam2_hiera_large.pt`。构建后保留 Hiera trunk 并先冻结其原始参数，再包装 Adapter，使新增的 `prompt_learn` 可训练。RFB、Decoder 和三个预测头按各自模块定义初始化并参与微调。反向梯度可以穿过原始冻结 Block 传给 Adapter。

原始 SAM2 预训练权重用于初始化 Hiera。默认 Vaihingen 模型的 `head`、`side1` 和 `side2` 各输出五个通道。加载项目多类别 Checkpoint 时，用历史有效配置中的 `num_classes` 构建对应模型并使用 `strict=True`。

## 输入、输出与下游接口

| 接口 | 约定 |
| --- | --- |
| 输入 | 浮点 `[B, 3, H, W]`。Vaihingen 通道依次为 NIR、Red、Green，由调用方完成预处理 |
| 类别数 | 正整数 `num_classes`。旧调用默认 `1`，多类别调用显式传入数据集配置中的类别数 |
| 输出顺序 | `(out, out1, out2)` 对应主头、`side1`、`side2` |
| 输出张量 | 三个 `[B, C, H, W]` 原始浮点 logits，双线性插值到输入尺寸，`align_corners=False` |

现有 Hiera Large 的位置编码要求 `ceil(H/4)` 和 `ceil(W/4)` 都是 8 的倍数。352、512 和 1024 均满足，两轴可分别选取有效尺寸。

02C 提供预处理后的 IRRG 张量及索引 GT。02D 从数据集配置读取 `num_classes` 和 `ignore_index`，对各分支的原始 logits 使用 `CrossEntropyLoss`，目标形状为 `[B, H, W]`、类型为 `torch.long`。02G 使用主分支 `argmax(dim=1)` 得到类别图，彩色预测复用数据集的 RGB 调色板。[Vaihingen 数据集配置](../configs/datasets/vaihingen.json)

```python
import json
from pathlib import Path

from SAM2UNet import SAM2UNet

model_config = json.loads(Path("configs/models/sam2_unet_hiera_large.json").read_text(encoding="utf-8"))
dataset_config = json.loads(Path("configs/datasets/vaihingen.json").read_text(encoding="utf-8"))
model = SAM2UNet(
    checkpoint_path=model_config["pretrained_checkpoint"],
    num_classes=dataset_config["num_classes"],
).to(image.device)

logits, aux1, aux2 = model(image)
prediction = logits.argmax(dim=1)
```

## 远端结构验证

在远端 `doris` 环境中运行。默认验证使用一个 `512×512` 的随机样本，对三个分支分别计算 CrossEntropy，并检查 Adapter、RFB、Decoder 和输出头的梯度。一次 SGD 更新后逐值检查参数。冻结的原始 Hiera 保持 eval，Adapter 保持 train。`up4` 作为未调用模块应无梯度且参数保持一致。五类配置的理论参数量为 216,530,671，其中可训练参数为 4,381,375，实际值以远端报告为准。

```bash
cd /root/projects/Local_SAM2_UNet
conda activate doris
python tools/verify_sam2unet_multiclass.py --input-size 512
python tools/verify_sam2unet_multiclass.py --input-size 1024 --forward-only
```

运行时可用 `--hiera-checkpoint`、`--dataset-config` 和 `--num-classes` 覆盖相应配置。单通道接口可用 `--num-classes 1 --forward-only` 验证。`--report` 将报告写入一个新 JSON 文件，例如 `/root/shared-nvme/experiments/sam2_unet/model_checks/vaihingen_512.json`。报告包含 CUDA 设备、权重加载状态、三个输出形状、参数量、梯度、更新结果及峰值 CUDA 分配显存。结构验证使用随机张量，无需上传 Vaihingen 切片。
