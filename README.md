# SAM2-UNet 遥感跨域分割

Vaihingen、Potsdam 和 NGMSeg 共八个方向，统一使用源域 Val 原图 mIoU 选择学生。Source Only 仅训练源域。EMA 额外使用目标 Train 无标签影像。独立目标 Test 只用于已锁定协议的报告。

[八方向与数据协议](docs/rs_domain_protocol.md) · [训练、恢复与基线管理](docs/uda_training.md)

## 训练和源验证

以下命令在 Linux GPU 环境执行。复用已验收数据和预训练权重。每个训练目录只能用于一个运行。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/experiments/sam2_unet/uda
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
RUN="$ROOT/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_ema"
python tools/train.py "$CFG" --mode source_only
python tools/train.py "$CFG" --mode ema
cat "$RUN/val_history.csv"
python tools/test.py "$CFG" --mode ema --split source_val --run-dir "$RUN"
```

默认每 500 成功步验证一次。训练目录内有同时间戳的短文本和逐行 JSON 日志、单份配置、状态、验证表、当前最佳学生与滚动断点。续训仅在预算尚未完成时执行，指定原 latest 和新目录。

```bash
python tools/train.py "$CFG" --mode ema --resume-from "$RUN/latest.pth" --work-dir "${RUN}_resume"
```

## 分组和独立测试

```bash
python tools/run_uda_baselines.py plan --group isprs
python tools/run_uda_baselines.py plan --group goji
```

分组训练、资格检查和锁定见[操作手册](docs/uda_training.md#分组与正式测试)。已锁定 ISPRS 且决定打开正式 Test 时，才执行下列单项。默认输出在同批次的评价方向下。

```bash
python tools/test.py "$CFG" --mode ema --split target_test --manifest "$ROOT/results/isprs/seed_2026/protocol.lock.json"
```

## 跨域入口与来源

Source Only 和 EMA 共用 [tools/train.py](tools/train.py) 和 [tools/test.py](tools/test.py)。工程沿用 [SAM2-UNet](https://github.com/WZH0120/SAM2-UNet) 与 [PSSAL-DA](https://github.com/Doris208/PSSAL-DA) 的相关实现习惯，环境依赖见 [requirements.txt](requirements.txt)，许可见 [LICENSE](LICENSE)。

## [SAM2-UNet: Segment Anything 2 Makes Strong Encoder for Natural and Medical Image Segmentation](https://arxiv.org/abs/2408.08870)
Xinyu Xiong, Zihuang Wu, Shuangyi Tan, Wenxue Li, Feilong Tang, Ying Chen, Siying Li, Jie Ma, Guanbin Li

Doris

## Citation and Star
Please cite the following paper and star this project if you use this repository in your research. Thank you!
```
@article{xiong2026sam2,
  title={Sam2-unet: Segment anything 2 makes strong encoder for natural and medical image segmentation},
  author={Xiong, Xinyu and Wu, Zihuang and Tan, Shuangyi and Li, Wenxue and Tang, Feilong and Chen, Ying and Li, Siying and Ma, Jie and Li, Guanbin},
  journal={Visual Intelligence},
  volume={4},
  number={1},
  pages={2},
  year={2026},
  publisher={Springer}
}
```

## Acknowledgement
[segment anything 2](https://github.com/facebookresearch/segment-anything-2)
