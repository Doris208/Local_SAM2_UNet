# SAM2-UNet 遥感跨域分割

首轮只验证 A3（Vaihingen IRRG → Potsdam RGB），A4 后续手动启动。保留六对 15K 正式比较工具。两组共用冻结的 Hiera Large、Adapter、四个 RFB、原解码器和三头。目标 Train 无标签，独立 Target Val 人工标签参与选权，独立 Target Test 只在六对锁定后显式执行。

[八方向与数据协议](docs/rs_domain_protocol.md) · [训练、恢复与基线管理](docs/uda_training.md)

## 训练和目标验证

以下命令在 Linux GPU 环境执行。复用已验收数据和预训练权重。每个训练目录只能用于一个运行。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
bash scripts/train_uda_validation.sh --plan
```

先按[训练说明](docs/uda_training.md)完成短跑、断点对照和验证回放。A3 正式训练执行 `bash scripts/train_uda_validation.sh`。已有结果保持原样。后续六对比较需要带相同预热的 Source Only，历史纯余弦运行不能用于配对锁定。12 项完成后运行 `python -B tools/run_uda_baselines.py diagnose --group comparison --plots`。锁定、独立测试、汇总分别执行。

本项目借鉴 [Li 等，TGRS 2025，图 2](https://doi.org/10.1109/TGRS.2025.3529028) 的师生框架，保留 SRCS、ClassMix 和强增强，移除随机块遮挡，采用 [PSSAL-DA/DACS](https://github.com/Doris208/PSSAL-DA/blob/5207da941d0781b24525f129ee25b9d9b8aa7a94/mmseg/models/uda/dacs.py) 的动态教师更新和批级伪标签加权。唯一 UDA 配方为 `uda-classmix-targetbn-warm-v1`，教师仅在弱目标前向临时使用分割路径批统计，学习率在全局余弦曲线上线性预热 `1500 步`。

Source Only 和 UDA 共用 [tools/train.py](tools/train.py) 和 [tools/test.py](tools/test.py)。工程沿用 [SAM2-UNet](https://github.com/WZH0120/SAM2-UNet) 与 [PSSAL-DA](https://github.com/Doris208/PSSAL-DA) 的相关实现习惯，环境依赖见 [requirements.txt](requirements.txt)，许可见 [LICENSE](LICENSE)。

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
