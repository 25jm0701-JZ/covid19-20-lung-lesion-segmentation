# E2 实现与交接

## 模型

`models/unetpp.py` 实现标准嵌套跳连 UNet++：输入/输出通道均为 1，4 层下采样，基础通道数 16（各层为 16、32、64、128、256），仅使用最末端输出头，关闭深监督。基础通道取 16 是根据组内 E1 协议所记 U-Net 约 1.94M 可学习参数作的对齐假设；如果 E1 成员提供的实际通道设置不同，应先统一通道配置再比较。

## 训练与选模

`train_e2.py` 默认使用 seed 42、batch size 2、AdamW（学习率 0.001、weight decay 0.0001）、`0.5 × BCEWithLogits + 0.5 × Soft Dice`、训练集随机水平翻转、最多 50 epochs、耐心值 10，并在 CUDA 可用时开启 FP16 AMP。训练 batch 均衡抽取有病灶和其他切片。

早停和首个候选权重按验证集有病灶切片平均软 Dice 选择。训练后对已保存 epoch 权重和验证阈值网格再选一次验证 Dice 最优组合，之后只用选中的权重/阈值评估 test 一次。

## 输出

训练目录会包含：

- `checkpoints/epoch_*.pt`：用于验证阶段候选选模的权重。
- `best_positive_soft_dice.pt`：训练期软 Dice 最佳权重。
- `best_validation_dice.pt`：验证阈值搜索选出的最终权重及阈值。
- `last_training.pt`、`history.csv`：训练状态和逐 epoch 记录。
- `validation_threshold_search.csv`、`selection.json`：验证集选模记录。
- `test_per_case.csv`、`experiment_summary.json`、`predictions/*.npz`：固定测试集结果和预测 mask。

## 尚需 E1 成员交接

本机项目目录目前没有 E1 checkpoint 或预测结果。因此 E2 可独立训练并生成病例级测试预测；要完成作业要求中的 E1/E2 同病例并排图及严格同脚本对比，还需要 E1 成员提供 checkpoint 或逐病例预测 mask，并确认 E1 实际通道数、评价指标聚合方式和阈值候选规则。
