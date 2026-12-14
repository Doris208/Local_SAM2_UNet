# 遥感语义分割数据加载

`datasets.build_dataset` 按配置构建原生 PyTorch Dataset。当前用真实 Vaihingen 数据验证了三通道 `uint8` IRRG 和单通道 `uint8` 索引 TIFF。加载器可配置 `.tif`、`.tiff` 或 `.png`，影像与标签各自指定后缀并按 stem 配对。数据路径、类别信息、同步变换与张量组织参考 PSSAL-DA，以 Pillow、NumPy 和 PyTorch 实现。[Dataset](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/custom.py) · [ISPRS 类别](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/isprs.py) · [同步变换](https://github.com/Doris208/PSSAL-DA/blob/main/mmseg/datasets/pipelines/transforms.py)

远端使用手动上传的 `/root/shared-nvme/datasets/vaihingen/processed/`。加载器读取 `img_dir/{split}` 的影像和 `ann_dir/{split}` 的源六类索引 GT，`ann_dir_rgb/{split}` 的原始彩色 GT 用于展示。Train、Val、Test 统一先校验源 ID，再按 `loader.label_remap` 把 Clutter 从 `5` 映射到 `255`。目标类别为 `0–4`，`ignore_index=255`，`reduce_zero_label=false`。标签在空间变换后转为 `torch.int64`，元数据按实际监督标签统计 ignore 像元。[数据配置](../configs/datasets/vaihingen.json)

## 变换与张量

| Split | 在线处理 | 单样本 Image | 单样本 Label |
| --- | --- | --- | --- |
| Train | 在离线 1024×1024 Patch 中随机裁 512×512，分别以 0.5 的概率同步水平、垂直翻转 | `[3,512,512]` | `[512,512]` |
| Val、Test | 原尺寸、确定性加载 | `[3,1024,1024]` | `[1024,1024]` |

Image 保持 NIR、Red、Green 顺序，按配置将像元除以 255，再使用 ImageNet mean/std 归一化，返回 CPU `torch.float32`。默认 DataLoader 将 Image 组批为 BCHW，将 `torch.int64` Label 组批为 BHW。Val、Test 支持 `with_labels=False`，此时返回 `image` 和 `meta`，无需索引 GT 或 RGB GT 目录。

`loader` 可显式设定 `spatial_mode: "resize"` 与 `resize_size: [H, W]`。影像用双线性，标签用最近邻。Val、Test 有标签且开启 Resize 时，`original_label` 保留缩放前的尺寸和映射后的监督 ID。配置中的在线尺寸使用 H、W 顺序，02A 的 `clip_size` 使用 W、H 顺序。正式训练输入尺寸及 batch size 由远端显存验证决定。

## 元数据与 02B 接口

Vaihingen 从 `patch_metadata.csv` 读取文件名、tile ID、尺寸及坐标，并与 `split_manifest.json` 和固定 area 分组交叉校验。`meta` 中的 `tile_shape`、`patch_shape`、`input_shape` 使用 H、W 顺序，`tile_id` 保留为字符串。`window` 是原始 tile 中的离线 Patch 坐标，`crop_bbox` 是离线 Patch 中的在线裁剪坐标，均采用左闭右开的 `[x1,y1,x2,y2]`。翻转和 Resize 模式独立记录，坐标不受在线变换覆盖。整数尺寸、坐标使用张量，批量形状分别为 `[B,2]`、`[B,4]`。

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

脚本核对全部路径与清单，逐像元比对每个集合代表性样本的源六类 RGB GT 和映射后的监督标签，并读取监督及仅影像 Batch。`--report` 和 `--preview` 可分别写一份新 JSON 和 PNG 到 Git 忽略的输出目录。预览使用源调色板展示原始 GT，并用目标调色板展示模型输入 GT。种子 2031 使首个训练预览样本同时经历水平和垂直翻转。
