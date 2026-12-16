# 04 接口交接

当前只交付默认关闭的函数契约。现有八份配置不增加开关，无新增参数、优化器组、状态键、损失、前向或随机操作。两个钩子都通过调用参数注入，不注册可训练对象。

## M1 四尺度特征

[SAM2UNet.forward](../SAM2UNet.py) 在 encoder 返回后、rfb1…rfb4 前调用 [feature_levels](../uda/extensions.py)。缺省 feature_hook=None 直接走旧路径。可调用 `student(image, feature_hook=observe, role='student')`。observe(levels, context) 接收四个按原顺序排列的浮点 BCHW 张量及 role、training。role 为 student 或 teacher，training 是当前模型训练状态。回调返回 None 作只读观察，或返回同形、同类型、同设备的四尺度结果。不得原地修改、detach、重建无关叶张量或留存训练图。接口检查 requires_grad 和明显断开的叶张量，真实梯度到达仍须在 04 单独验收。教师 eval/no_grad，学生源和目标前向各自遵循原 AMP 上下文。

## M2 在线伪监督

[uda.ema.predict](../uda/ema.py) 接受关键字 feature_hook 和 mask_hook。教师预测显式传入 feature_hook 时将 role 设为 teacher。select_pixels 在阈值与 valid_mask 相交后、写 255 前调用 [filter_pixels](../uda/extensions.py)。以下是无状态观察方式。

```python
def observe_features(levels, context):
    return levels

def observe_mask(confidence, classes, valid_mask, default_keep, counts):
    return default_keep

pseudo, stats = predict(teacher, weak, valid_mask, threshold, precision,
                        feature_hook=observe_features, mask_hook=observe_mask)
```

confidence 为 FP32，classes 为未屏蔽的 long 0–4，valid_mask 和 default_keep 为 bool，均为同设备、无梯度的 BHW。counts 提供默认 n_valid、n_keep。回调只读输入，返回 None 或同规格 bool 掩膜。最终再次与原 valid_mask 相交，拒绝位置写 255。按最终接受像元重算统计及整个批次 CE 分母。零接受沿用 03-D 跳过学生目标前向规则。本轮没有连续权重接口。M2 仅供 EMA 训练的目标 weak 预测，禁止在 Source Only、独立评价或目标真值路径接入。

## 04 的开发边界

- baseline 保持原身份。M1、M2、M1+M2 后续各自增加可追溯方法配置与消融登记，固定方向、seed、源协议、预算、融合及评价口径。
- 若引入可学习参数，需要同步修改模型构造和初始化、教师独立复制与 EMA/BN 策略、学生 AdamW 分组、断点参数顺序与 moment 校验、方法和续训身份、版本、独立最佳学生构造及严格加载。不得在教师和学生之间共享可训练实例。
- 本地只验证默认恒等、张量契约和 padding 保护。远端用 [源回放](uda_evaluation.md) 检查旧 best、三头数值和融合结果。EMA 路径、目标梯度、显存和恢复按 [03-D 手册](uda_training.md) 执行。04 文献阅读、科学问题梳理和独立开发可以并行。正式接入前须保留可重现的原始基线版本、配置、日志和源回放证据。不得用目标 Test 选模块、参数或权重。光谱结论仅使用通过训练空间及实际测试身份核验的对照。
- 参数和结果以远端实际协议锁和冻结快照为准。本地没有正式冻结。开发使用源 Val 与无标签目标 Train。若查看目标 Test 后改变设计，需明确披露，后续不能声称该数据仍是未查看的盲测集。
