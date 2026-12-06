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

## 与 E1 的对齐状态

E1 成员此前转述的测试结果为 Dice 0.3835、IoU 0.2373、Precision 0.2805、Recall 0.6060，阈值为 0.0005。该结果的逐病例宏平均/pooled 口径、实际 E1 通道配置和预测文件尚未交接，故这里只记录为 E1 报告值，不将其视作已核验的严格同条件对比。E2 使用验证集选择的阈值 0.05。若要完成同病例可视化和严格对比，需要 E1 逐病例 mask 或 checkpoint、评估脚本及其设置。

## 输出文件

- `history.csv` 与 `training_curves.svg`：逐轮训练/验证记录和曲线。
- `selection.json`、`validation_threshold_search.csv`：验证集选模证据。
- `best_validation_dice.pt`：最终选定权重，含选定阈值。
- `test_per_case.csv`、`predictions/*.npz`：逐病例测试指标、预测与参考 mask。
- `experiment_summary.json`：运行配置、最终统计与推理速度。

数值来源为本目录内的实验输出。测试集没有参与 checkpoint 或阈值选择。
