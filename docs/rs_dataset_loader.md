# 遥感语义分割数据加载

`datasets.build_dataset` 按配置构建原生 PyTorch Dataset。当前用真实 Vaihingen 数据验证了三通道 `uint8` IRRG 和单通道 `uint8` 索引 TIFF。加载器可配置 `.tif`、`.tiff` 或 `.png`，影像与标签各自指定后缀并按 stem 配对。数据路径、类别信息、同步变换与张量组织参考 PSSAL-DA，以 Pillow、NumPy 和 PyTorch 实现。[Dataset](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/custom.py) · [ISPRS 类别](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/isprs.py) · [同步变换](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/pipelines/transforms.py)

远端使用手动上传的 `/root/shared-nvme/datasets/vaihingen/processed/`。加载器读取 `img_dir/{split}` 的影像和 `ann_dir/{split}` 的源六类索引 GT，`ann_dir_rgb/{split}` 的原始彩色 GT 用于展示。Train、Val、Test 统一先校验源 ID，再按 `loader.label_remap` 把 Clutter 从 `5` 映射到 `255`。目标类别为 `0–4`，`ignore_index=255`，`reduce_zero_label=false`。标签在空间变换后转为 `torch.int64`，元数据按实际监督标签统计 ignore 像元。[数据配置](../configs/datasets/vaihingen.json)

## 变换与张量

| Split | 在线处理 | 单样本 Image | 单样本 Label |
| --- | --- | --- | --- |
| Train | 离散随机缩放、必要补边、512×512 SmartCrop、翻转、旋转及亮度与对比度扰动 | `[3,512,512]` | `[512,512]` |
| Val、Test | 原尺寸、确定性加载 | `[3,1024,1024]` | `[1024,1024]` |

Image 保持 NIR、Red、Green 顺序，按配置将像元除以 255，再使用 ImageNet mean/std 归一化，返回 CPU `torch.float32`。默认 DataLoader 将 Image 组批为 BCHW，将 `torch.int64` Label 组批为 BHW。Val、Test 支持 `with_labels=False`，此时返回 `image` 和 `meta`，无需索引 GT 或 RGB GT 目录。

默认 Train 先校验并映射标签，再等概率选择 `0.75、1.0、1.25、1.5` 倍缩放。影像使用双线性，GT 使用最近邻。补边位于下方及右侧，影像以归一化均值对应的原始像元值填充，GT 以 `ignore_index` 填充。

SmartCrop 在同一 Patch 上检查至多 10 个窗口，优先接受至少有两类有效像元且最大类别占比不超过 `0.75` 的窗口。其余情况采用最后一个含有效像元的窗口。所有候选均为 ignore 时保留最后一个窗口，训练按现有逻辑跳过全 ignore Batch。

水平和垂直翻转各以 `0.5` 的概率执行。旋转以 `0.25` 的概率触发，在 `90°、180°、270°` 中等概率选择，要求输出为方形。光度增强以 `0.25` 的概率触发，三个波段共用同一组 `a∈[0.9,1.1]` 和 `b∈[-0.1,0.1]`。计算 `a×I+255×b` 后裁剪并舍入为 uint8，再归一化。Val、Test 采用原生 Patch。

`loader` 可显式设定 `spatial_mode: "resize"` 与 `resize_size: [H, W]`。影像用双线性，标签用最近邻。Val、Test 有标签且开启 Resize 时，`original_label` 保留缩放前的尺寸和映射后的监督 ID。配置中的在线尺寸使用 H、W 顺序，02A 的 `clip_size` 使用 W、H 顺序。正式训练输入尺寸及 batch size 由远端显存验证决定。

## 元数据与 02B 接口

Vaihingen 从 `patch_metadata.csv` 读取文件名、tile ID、尺寸及坐标，并与 `split_manifest.json` 和固定 area 分组交叉校验。`window`、`tile_shape`、`patch_shape` 保留原始物理坐标和尺寸，`input_shape` 记录模型输入。`crop_bbox` 和 `window` 均用左闭右开的 `[x1,y1,x2,y2]`。开启在线缩放时，`crop_bbox` 位于缩放并补边后的 Patch 坐标系。`meta.augmentation` 记录坐标系、实际尺度、缩放后 H/W、下方及右侧补边量、逆时针旋转角度和光度系数。翻转状态沿用 `horizontal_flip` 与 `vertical_flip`。

在远端项目根目录中可按下面的方式创建数据加载器。默认 Vaihingen 模型接收 `[B,3,H,W]` 并返回三个 `[B,5,H,W]` logits，索引 GT 的形状为 `[B,H,W]`。重叠 Patch 由 Val 或 Test 按原始 Tile 融合后评价。[模型接口](sam2unet_multiclass_model.md)

```python
from torch.utils.data import DataLoader
from datasets import build_dataset

train = build_dataset("configs/datasets/vaihingen.json", split="train")
loader = DataLoader(train, batch_size=2, shuffle=True, num_workers=0)
images_only = build_dataset("configs/datasets/vaihingen.json", split="test", with_labels=False)
```

## CPU 验证

从项目根目录执行，`--data-root` 可覆盖为本地已准备好的 `processed/`。远端加载复核可省略该参数并使用配置路径。

```powershell
python -B tools/verify_rs_dataloader.py --data-root "D:\Local_SAM2_UNet\shared-nvme\datasets\vaihingen\processed" --batch-size 2 --num-workers 0 --seed 2031
python -B -m unittest discover -s tests -p test_rs_dataset.py -v
```

脚本核对全部路径与清单，逐像元比对各集合代表样本的源六类 RGB GT，并按记录参数独立重建增强后的图像与监督标签。`--report` 和 `--preview` 可分别写一份新 JSON 和 PNG 到 Git 忽略的输出目录。预览使用源调色板展示原始 GT，并用目标调色板展示模型输入 GT。
