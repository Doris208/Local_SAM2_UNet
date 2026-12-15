
## [SAM2-UNet: Segment Anything 2 Makes Strong Encoder for Natural and Medical Image Segmentation](https://arxiv.org/abs/2408.08870)
Xinyu Xiong, Zihuang Wu, Shuangyi Tan, Wenxue Li, Feilong Tang, Ying Chen, Siying Li, Jie Ma, Guanbin Li
Doris
## Introduction
![framework](./sam2unet.jpg)Image segmentation plays an important role in vision understanding. Recently, the emerging vision foundation models continuously achieved superior performance on various tasks. Following such success, in this paper, we prove that the Segment Anything Model 2 (SAM2) can be a strong encoder for U-shaped segmentation models. We propose a simple but effective framework, termed SAM2-UNet, for versatile image segmentation. Specifically, SAM2-UNet adopts the Hiera backbone of SAM2 as the encoder, while the decoder uses the classic U-shaped design. Additionally, adapters are inserted into the encoder to allow parameter-efficient fine-tuning. Preliminary experiments on various downstream tasks, such as camouflaged object detection, salient object detection, marine animal segmentation, mirror detection, and polyp segmentation, demonstrate that our SAM2-UNet can simply beat existing specialized state-of-the-art methods without bells and whistles.

[微信交流群](./wechat.jpg)&emsp;

## Clone Repository
```shell
git clone --branch doris-01 https://github.com/Doris208/Local_SAM2_UNet.git
cd Local_SAM2_UNet
```

This project builds on the [original SAM2-UNet repository](https://github.com/WZH0120/SAM2-UNet).

## Prepare Datasets
For the remote-sensing study, see [03-A 数据准备与域协议](docs/rs_domain_protocol.md). Reuse the accepted Vaihingen product. Prepare Potsdam and NGMSeg only on the data host.

The original binary benchmarks used the following dataset preparation guides.

- Camouflaged Object Detection. Please refer to [FEDER](https://github.com/ChunmingHe/FEDER). [#issue [#13](https://github.com/WZH0120/SAM2-UNet/issues/13), [#44](https://github.com/WZH0120/SAM2-UNet/issues/44)]
- Salient Object Detection. Please refer to [SALOD](https://github.com/moothes/SALOD).
- Marine Animal Segmentation. Please refer to [MASNet](https://github.com/zhenqifu/MASNet).
- Mirror Detection. Please refer to [HetNet](https://github.com/Catherine-R-He/HetNet).
- Polyp Segmentation. Please refer to [PraNet](https://github.com/DengPingFan/PraNet).

For ISPRS Vaihingen, run `python tools/prepare_vaihingen.py` from the repository root to prepare IRRG tiles, single-channel class masks, and RGB masks as TIFFs using the fixed Train/Val/Test split. Use `--rgb-only` to export RGB masks from an existing prepared dataset. See the [Vaihingen data protocol](docs/vaihingen_data_protocol.md).

Load prepared Vaihingen patches with `datasets.build_dataset` and validate CPU batches with `python tools/verify_rs_dataloader.py`. See the [remote-sensing data loader](docs/rs_dataset_loader.md).

## Requirements
Our project does not depend on installing SAM2. If you have already configured an environment for SAM2, then directly using this environment should also be fine. You may also create a new conda environment:

```shell
conda create -n sam2-unet python=3.10
conda activate sam2-unet
pip install -r requirements.txt
```

## Multiclass Model Check

In the remote CUDA environment, run `python tools/verify_sam2unet_multiclass.py` to check the Vaihingen model's five-channel logits, gradients, and one optimizer step. See the [multiclass model interface](docs/sam2unet_multiclass_model.md).

## Training
In the remote `doris` CUDA environment, use the prepared Vaihingen dataset and original SAM2 Hiera Large weights. The five-class baseline runs 200 epochs with batch size 4, AdamW at `6e-4` with weight decay `0.01`, and BF16 Whole validation. Training uses synchronized random scaling, class-ratio-aware cropping, flips and 90-degree rotations, followed by shared-band brightness and contrast. The default experiment directory is `/root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512`.

```bash
python train.py configs/sam2_unet/vaihingen_irrg_hiera_l_512x512.json
```

Use `--work-dir` to choose a separate experiment directory. The experiment root holds the config snapshots, timestamped training log, `latest.pth`, and `best_mIoU_epoch_<epoch>.pth`. Structured metrics and fixed validation images are saved under `logs/` and `visualizations/`. `bash train.sh` wraps the same entry point. See the [supervised training guide](docs/supervised_training.md).

## UDA data

See the [eight direction configs and dual-domain data interface](docs/uda_data.md). Preview a direction without reading the datasets or loading a model.

```bash
python tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode ema --plan
```

## Source Only and EMA training

See the [training guide](docs/uda_training.md) for group scripts, CUDA smoke and gradient checks, resume commands and student checkpoint formats. Both modes select the student on source validation. EMA also uses unlabeled target Train images. Preview either plan without loading data or models.

```bash
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode source_only --plan
python tools/train.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode ema --plan
```

## Independent UDA evaluation and baseline management

See [student replay and target Test](docs/uda_evaluation.md), [baseline registration and reports](docs/uda_baselines.md) and [optional feature and mask hooks](docs/uda_extensions.md). Target Test requires a locked protocol. Both commands below are static previews.

```bash
python tools/test.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode ema --split target_test --plan
python tools/run_uda_baselines.py plan --group all --seed 2026
```

## Independent Test for the supervised baseline

Use the saved experiment config and its best checkpoint after training.

```bash
experiment=/root/shared-nvme/experiments/sam2_unet/vaihingen_irrg_hiera_l_512x512
best="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$experiment/checkpoint_meta.json")"
bash test.sh "$experiment/vaihingen_irrg_hiera_l_512x512.json" "$best" \
  --eval mIoU --show-dir "$experiment/preds"
```

`test.sh` wraps `test.py`. A single invocation computes the five-class metrics on fused original tiles and exports RGB and class-index Patch predictions. See the [independent Test guide](docs/supervised_training.md#独立-test-与-patch-预测导出).

## Historical Binary Benchmarks

Use `python test_binary.py --help` for binary inference. `python test.py --checkpoint ...` also accepts the historical binary arguments. `eval.py` and `eval.sh` evaluate the historical binary prediction maps. Mirror detection uses the evaluation script from [HetNet](https://github.com/Catherine-R-He/HetNet). The original SAM2-UNet checkpoint and prediction downloads are available on [Google Drive](https://drive.google.com/drive/folders/1w2fK8kLhtEmMWZ6G6w9_J17xwgfm3lev?usp=drive_link).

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
