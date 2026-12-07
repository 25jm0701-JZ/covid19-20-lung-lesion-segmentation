# E2 实验结果

## 训练配置

- 模型：UNet++，单通道输入/输出，基础通道 16，深度 4，关闭深监督，共 2,291,681 个可训练参数。
- 损失：`0.5 × BCEWithLogits + 0.5 × Soft Dice`；优化器 AdamW，学习率 `0.001`、weight decay `0.0001`。
- 数据：seed 42 的病例级划分；训练 139 例，验证 30 例，测试 30 例。训练 batch size 2，每批各一张病灶阳性切片和其他切片；训练集随机水平翻转。
- 运行：CUDA + FP16 AMP，最多 50 epochs，patience 10。按验证集阳性切片 soft Dice 早停，21 轮停止；早停指标最佳为 epoch 11（0.5367）。

## 最终选模与测试

在验证集对保存的 epoch checkpoint 和阈值网格联合搜索，选中 epoch 19、阈值 `0.05`。该组合的验证集 pooled Dice 为 `0.7206`。之后对固定测试集只评估一次，共 30 个病例、1,947 张切片。

| 指标 | Test：逐病例宏平均 | Test：全部体素 pooled |
|---|---:|---:|
| Dice | 0.5949 | 0.6650 |
| IoU | 0.4511 | 0.4982 |
| Precision | 0.6174 | 0.5855 |
| Recall | 0.6639 | 0.7696 |

宏平均先对每个病例分别计算指标再平均；pooled 指标先汇总全部病例的 TP/FP/FN 再计算。两种统计口径不同，应在汇报时注明。

## E1/E2 核验与实现差异

E1（[`e1_unet/`](../e1_unet/)，2D U-Net，`base_channels=16`，1,942,289 参数，阈值 0.0005）与 E2（`e2_unetpp/`，UNet++，2,291,681 参数，阈值 0.05）已在同一 30 例测试集、同一真值 mask 上完成核验：E2 Test pooled Dice 0.6650、逐病例宏平均 0.5949；E1 Test pooled Dice 0.3835、逐病例宏平均 0.3568。

实现细节差异（客观记录，不改数）：E2 使用跨病例全局 1:1 `BalancedBatchSampler`（每轮 6,142 个 step）、Soft Dice `eps=1e-6`、全 epoch × 139 阈值联合搜索；E1 使用病例内阳性切片采样、Soft Dice 平滑项 1.0、26 阈值 × 3 候选 checkpoint 搜索。

两套口径（pooled / 逐病例宏平均）必须在汇报里注明。病例与真值一致不意味着训练步数、损失平滑、搜索预算和模型容量完全一致，因此不能把全部差异只归因于嵌套跳连。核验结论沿用本次小组交接，本次目录整理不重新训练或根据测试集调参。

## 输出文件

- `history.csv` 与 `training_curves.svg`：逐轮训练/验证记录和曲线。
- `selection.json`、`validation_threshold_search.csv`：验证集选模证据。
- `best_validation_dice.pt`：最终选定权重，含选定阈值。
- `test_per_case.csv`、`predictions/*.npz`：逐病例测试指标、预测与参考 mask。
- `experiment_summary.json`：运行配置、最终统计与推理速度。

E2 数值来自本机保存的实验输出，E1/E2 核验结论沿用小组交接；每例 E2 指标见 [E2_test_per_case.csv](E2_test_per_case.csv)。权重、缓存及预测不入库。测试集没有参与 checkpoint 或阈值选择。


## 复现入口

工作目录为 `e2_unetpp/`：

```powershell
python train_e2.py --data-dir ..\preprocessed_2d_seed42 --output-dir .\outputs\e2_unetpp
```

完整安装和共享预处理命令见 [README.md](README.md)。运行产物位于本地忽略目录，不随本结果说明提交。
