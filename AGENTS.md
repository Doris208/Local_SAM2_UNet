# SAM2-UNet 项目开发规范

## 工作流与路径

- 在 `D:\Local_SAM2_UNet` 编写代码、维护配置和脚本、做必要的轻量静态检查。已确认的代码版本由用户核查后提交并推送至项目远端，除非用户明确授权代为操作。[Doris208/Local_SAM2_UNet](https://github.com/Doris208/Local_SAM2_UNet)
- 由用户通过 SSH 同步代码并在 Linux GPU 上执行训练、验证、推理和性能测试。远端项目为 `/root/projects/Local_SAM2_UNet`，Python 环境为 `doris`。未经用户授权，禁止登录远端、启动作业或修改远端文件。
- 远端数据放在 `/root/shared-nvme/datasets/`，权重放在 `/root/shared-nvme/weights/`，实验 Checkpoint、日志、预测和可视化放在 `/root/shared-nvme/experiments/sam2_unet/`。现有预训练权重为 `/root/shared-nvme/weights/sam2_hiera_large.pt`。
- 通过配置文件或命令行参数传入路径。通用模型代码禁止硬编码本机或远端绝对路径。大型数据、权重、缓存、实验结果和凭据禁止进入 GitHub。

## 模型基础与工程复用

- 以原版 SAM2-UNet 和原生 PyTorch 为模型与训练基础。面向全监督、无人工提示的遥感多类别语义分割，优先保留 Hiera 主干、Adapter、RFB、Decoder、三分支深监督以及已有权重加载和 Checkpoint 接口，仅按当前任务的需要适配。[原版 SAM2-UNet](https://github.com/WZH0120/SAM2-UNet)
- 遥感数据接口与实验管理优先参考 PSSAL-DA。先核查 `mmseg/datasets/`、`mmseg/datasets/pipelines/`、`configs/`、`tools/` 和 `scripts/` 中的实际实现与依赖，优先复用成熟的类别映射、预处理、指标、日志、配置、Checkpoint 管理和可视化，保持实验结果组织方式一致。[Doris208/PSSAL-DA](https://github.com/Doris208/PSSAL-DA)
- 通用实现可直接复用并保留来源与许可证说明。对依赖 MMSegmentation/MMCV 的实现只提取所需逻辑，适配现有接口。禁止整体迁移框架或引入无关的 HRDA、DAFormer、UDA 和 EMA Teacher–Student 机制。主要参考仓库缺少合适实现时，再定向查阅 MMSegmentation、RS2-SAM2 或 PointSAM。

## 遥感数据与目录组织

- 优先适配 ISPRS Vaihingen，随后按任务扩展至 Potsdam、LoveDA 和自有枸杞数据集。以官方格式和 PSSAL-DA 已验证的实现为依据，保持类别编码、目录约定和标注格式。数据划分、评价协议和切片设置按具体实验确认。
- 本地可先实现可配置的数据接口和脚本，真实数据由用户上传。禁止擅自下载替代数据、创建占位数据或虚构样本统计和实验结果。
- 模型、数据处理、配置、运行脚本和结果目录应职责清楚。文件名应说明用途，避免 `new`、`old`、`final`、`fix`、`v2` 等含义不明的长期命名。优先复用共享训练和推理入口，避免为每个数据集复制脚本或迁移原版源码以调整目录外观。

## 修改与验证

- 先定位直接相关的文件、调用关系和现有改动，再做局部修改。保护已有功能、接口和未提交工作，禁止自行扩大任务范围或引入无关依赖。
- 本地按需做局部 diff、配置和引用核查，或对改动的 Python 文件做轻量语法检查。完整训练、真实数据验证、推理和 GPU 兼容性由远端验证。报告应写明实际完成的检查和仍待远端验证的事项。
- 采用一次集中修改和有针对性的复核。避免无意义的重复扫描、重复运行、全量本地测试、GPU 依赖安装和批量临时产物。提交范围仅包含本次任务所需文件。
