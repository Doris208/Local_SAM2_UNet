# SAM2-UNet 遥感跨域分割

本轮只在 A1、A3、A4、C1、C2、C3 上训练 Li-UDA，复用六个已有 Source Only 学生。两组共用冻结的 Hiera Large、Adapter、四个 RFB、原解码器和三头。目标 Train 无标签，独立 Target Val 人工标签参与选权，独立 Target Test 只在六对锁定后显式执行。

[八方向与数据协议](docs/rs_domain_protocol.md) · [训练、恢复与基线管理](docs/uda_training.md)

## 训练和目标验证

以下命令在 Linux GPU 环境执行。复用已验收数据和预训练权重。每个训练目录只能用于一个运行。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
bash scripts/train_comparison_sam2_unet.sh --plan
python tools/run_uda_baselines.py plan --group comparison
python tools/run_uda_baselines.py verify-source --group comparison
```

先按[训练说明](docs/uda_training.md)完成短跑、断点对照和验证回放。正式训练只执行一次 `bash scripts/train_comparison_sam2_unet.sh`。每个方向独立使用原预训练权重，任何非空输出都会阻止本批启动。历史资料缺失不触发补训。六项完成后运行 `python tools/run_uda_baselines.py diagnose --group comparison`。锁定、独立测试、汇总分别执行。

方法依据为 [Li 等，TGRS 2025，图 2](https://doi.org/10.1109/TGRS.2025.3529028)。仅比较包含 SRCS、ClassMix、MECM 与教师更新的完整策略。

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
