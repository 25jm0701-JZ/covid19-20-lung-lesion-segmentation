# Luolin Liu — E2 模型与实验说明

## 模型代码

- `models/unetpp.py`：UNet++ 网络结构、前向计算和可学习参数计数。
- `train_e2.py`：训练、验证选模、阈值搜索、测试集评估和预测导出。
- `E2_test_per_case.csv`：30 个测试病例的 Dice、IoU、Precision、Recall 与混淆计数。
- 数据处理配套：[../prepare_data.py](../prepare_data.py)（读取根目录配置与划分清单）、[../create_data_deliverables.py](../create_data_deliverables.py)（数据配对/方向/spacing 质检、体积与叠图）。

## 实验记录

- **模型与可学习参数量：** UNet++，1 输入/1 输出通道，4 层下采样，base channels=16，关闭 deep supervision；2,291,681 个可学习参数。
- **数据/预处理与划分：** MedOtter COVID-19-20 Train；project preprocessing v1（canonical RAS 轴位，HU `[-1000, 400]` 截断并归一化至 `[0,1]`，切片缩放至 `256×256`，CT 双线性、mask 最近邻，保留所有切片、不做物理间距重采样）；`split_seed42.csv`，train/val/test 为 139/30/30 病例；seed=42。
- **训练超参数：** batch size=2；损失 `0.5×BCEWithLogits + 0.5×Soft Dice`；AdamW，learning rate=0.001，weight decay=0.0001；每批 1:1 采样病灶阳性/其他切片；仅训练集随机水平翻转；最多 50 epochs，patience=10。早停监控验证集阳性切片平均 soft Dice；21 轮后停止。
- **最佳 epoch / checkpoint：** epoch 19，`best_validation_dice.pt`。训练早停监控的最佳阳性切片 soft Dice 出现在 epoch 11；训练结束后按验证集 pooled Dice 联合搜索 epoch 与阈值，最终选择 epoch 19。
- **Validation 阈值与指标：** threshold=0.05；pooled Dice / IoU / Precision / Recall = 0.7206 / 0.5633 / 0.7438 / 0.6988。
- **Test（threshold=0.05）：** pooled Dice / IoU / Precision / Recall = 0.6650 / 0.4982 / 0.5855 / 0.7696；逐病例宏平均 = 0.5949 / 0.4511 / 0.6174 / 0.6639。
- **设备与训练耗时：** NVIDIA GeForce RTX 4060 Laptop GPU；日志记录的训练与验证时间为 8,087.6 秒（约 2 小时 14 分 48 秒，不含中断等待）。
- **与统一规则不同的设置/备注：** 训练超参数遵循统一规则。E1 与 E2 均为 base_channels=16，分别有 1,942,289 和 2,291,681 个参数；相同测试病例与真值已完成核验。E2 使用跨病例全局 1:1 抽样（6,142 step/轮）、Soft Dice eps=1e-6 和全 epoch × 139 阈值联合搜索；E1 使用病例内阳性采样、平滑项 1.0、26 阈值 × 3 checkpoint 搜索。阈值 0.05 是验证集搜索结果，不是手工预设；E1 报告阈值为 0.0005。Validation 数值为 pooled 体素口径；Test 同时报告 pooled 与逐病例宏平均。

## 测试病例结果

下表为每个病例的 Dice / IoU / Precision / Recall；完整数值及 TP/FP/FN 见 `E2_test_per_case.csv`。

| Test case | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| volume-covid19-A-0031 | 0.8140 | 0.6863 | 0.7228 | 0.9316 |
| volume-covid19-A-0034 | 0.8259 | 0.7035 | 0.9138 | 0.7535 |
| volume-covid19-A-0038 | 0.8678 | 0.7665 | 0.8417 | 0.8957 |
| volume-covid19-A-0083 | 0.4093 | 0.2573 | 0.2661 | 0.8861 |
| volume-covid19-A-0090 | 0.8259 | 0.7034 | 0.7306 | 0.9497 |
| volume-covid19-A-0106 | 0.7005 | 0.5390 | 0.8579 | 0.5919 |
| volume-covid19-A-0112 | 0.0003 | 0.0002 | 0.0002 | 0.0017 |
| volume-covid19-A-0151 | 0.7569 | 0.6089 | 0.6204 | 0.9703 |
| volume-covid19-A-0214 | 0.7716 | 0.6281 | 0.6800 | 0.8917 |
| volume-covid19-A-0237 | 0.5845 | 0.4129 | 0.9054 | 0.4316 |
| volume-covid19-A-0239 | 0.5433 | 0.3730 | 0.3800 | 0.9527 |
| volume-covid19-A-0240 | 0.2740 | 0.1587 | 0.4458 | 0.1978 |
| volume-covid19-A-0247 | 0.7425 | 0.5905 | 0.6485 | 0.8684 |
| volume-covid19-A-0255 | 0.6450 | 0.4760 | 0.8991 | 0.5029 |
| volume-covid19-A-0288 | 0.7783 | 0.6370 | 0.6842 | 0.9023 |
| volume-covid19-A-0397 | 0.4224 | 0.2678 | 0.5003 | 0.3655 |
| volume-covid19-A-0400 | 0.6410 | 0.4717 | 0.8144 | 0.5285 |
| volume-covid19-A-0417 | 0.4418 | 0.2835 | 0.5957 | 0.3511 |
| volume-covid19-A-0475 | 0.4852 | 0.3203 | 0.3383 | 0.8579 |
| volume-covid19-A-0511 | 0.6471 | 0.4783 | 0.5914 | 0.7144 |
| volume-covid19-A-0525 | 0.7272 | 0.5714 | 0.6294 | 0.8610 |
| volume-covid19-A-0553 | 0.5107 | 0.3429 | 0.6395 | 0.4250 |
| volume-covid19-A-0560 | 0.7878 | 0.6499 | 0.8702 | 0.7196 |
| volume-covid19-A-0579 | 0.6345 | 0.4647 | 0.6393 | 0.6298 |
| volume-covid19-A-0586 | 0.5705 | 0.3991 | 0.5488 | 0.5941 |
| volume-covid19-A-0614 | 0.6910 | 0.5279 | 0.6289 | 0.7667 |
| volume-covid19-A-0659 | 0.6842 | 0.5200 | 0.7498 | 0.6292 |
| volume-covid19-A-0660 | 0.4404 | 0.2824 | 0.7889 | 0.3054 |
| volume-covid19-A-0665 | 0.0878 | 0.0459 | 0.0461 | 0.9153 |
| volume-covid19-A-0694 | 0.5345 | 0.3648 | 0.5434 | 0.5260 |

Checkpoint 权重和 NIfTI 数据不提交到 Git；checkpoint 与逐病例预测保存在本机实验输出目录。
