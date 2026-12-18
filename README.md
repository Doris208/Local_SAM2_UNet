# SAM2-UNet 遥感跨域分割

Vaihingen、Potsdam 和 NGMSeg 共八个方向，每个方向单独训练，按同方向、同目标视图的独立 Target Val 全图全局 mIoU 选择最佳学生。Source Only 仅用源域监督优化，EMA 额外使用目标 Train 无标签影像。目标 Train 人工标签不参与优化，目标 Val 人工标签用于模型选择。论文主表报告完整组锁定后的独立 Target Test 结果。

[八方向与数据协议](docs/rs_domain_protocol.md) · [训练、恢复与基线管理](docs/uda_training.md)

## 训练和目标验证

以下命令在 Linux GPU 环境执行。复用已验收数据和预训练权重。每个训练目录只能用于一个运行。

```bash
conda activate doris
cd /root/projects/Local_SAM2_UNet
ROOT=/root/shared-nvme/experiments/sam2_unet/uda/target_val
CFG=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
BASE="$ROOT/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet"
python tools/train.py "$CFG" --mode source_only --plan
python tools/train.py "$CFG" --mode ema --plan
python tools/train.py "$CFG" --mode source_only
python tools/test.py "$CFG" --mode source_only --split target_val --run-dir "${BASE}_source_only"
cat "${BASE}_source_only/val_history.csv"
python tools/train.py "$CFG" --mode ema
RUN="${BASE}_ema"
cat "$RUN/val_history.csv"
python tools/test.py "$CFG" --mode ema --split target_val --run-dir "$RUN"
```

默认每 10 个成功步打印一行训练统计，每 500 步及末步在终端和同时间戳的 `.log` 展示学生在 Target Val 上的五类指标、支持像素、汇总与保存状态。`.log.json` 保留原精度事件，`val_history.csv` 记录整体指标、分类 IoU、最佳记录及验证来源，EMA 贡献计数见事件或详细导出。只读查看已有训练可用 `python -B tools/run_uda_baselines.py val-history --run-dir "${BASE}_source_only"`，自定义目录以启动日志 Init 行的 output 为准。详见[单次运行历史导出](docs/uda_training.md#单次运行历史导出)。

旧源域选权运行仅供历史查看，不能用其 best 或 latest 开始新协议。正式基线从相同 SAM2 预训练初始化。新协议内仅在预算尚未完成时续训，指定原 latest 和新目录。

```bash
python tools/train.py "$CFG" --mode ema --resume-from "$RUN/latest.pth" --work-dir "${RUN}_resume"
```

## 分组和独立测试

```bash
python tools/run_uda_baselines.py plan --group isprs
python tools/run_uda_baselines.py plan --group goji
```

每种子全组 16 训、16 测、8 对，ISPRS 组 8 训、8 测、4 对。仅完成 A1 时不能锁定 ISPRS。分组训练、资格检查和锁定见[操作手册](docs/uda_training.md#分组与正式测试)。已锁定 ISPRS 且决定打开正式 Test 时，才执行下列单项。默认输出在同批次的评价方向下。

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
