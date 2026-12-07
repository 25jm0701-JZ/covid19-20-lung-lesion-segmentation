# E2 实现与交接

## 模型

`models/unetpp.py` 实现标准嵌套跳连 UNet++：输入/输出通道均为 1，4 层下采样，基础通道数 16（各层为 16、32、64、128、256），仅使用最末端输出头，关闭深监督。E1 与 E2 均使用基础通道数 16，参数量分别为 1,942,289 与 2,291,681。网络结构与总参数量不同。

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

## E1/E2 核验与实现差异

E1（[`e1_unet/`](../e1_unet/)，2D U-Net，`base_channels=16`，1,942,289 参数，阈值 0.0005）与 E2（`e2_unetpp/`，UNet++，2,291,681 参数，阈值 0.05）已在同一 30 例测试集、同一真值 mask 上完成核验：E2 Test pooled Dice 0.6650、逐病例宏平均 0.5949；E1 Test pooled Dice 0.3835、逐病例宏平均 0.3568。

实现细节差异（客观记录，不改数）：E2 使用跨病例全局 1:1 `BalancedBatchSampler`（每轮 6,142 个 step）、Soft Dice `eps=1e-6`、全 epoch × 139 阈值联合搜索；E1 使用病例内阳性切片采样、Soft Dice 平滑项 1.0、26 阈值 × 3 候选 checkpoint 搜索。

两套口径（pooled / 逐病例宏平均）必须在汇报里注明。病例与真值一致不意味着训练步数、损失平滑、搜索预算和模型容量完全一致，因此不能把全部差异只归因于嵌套跳连。核验结论沿用本次小组交接，本次目录整理不重新训练或根据测试集调参。

## 运行命令与目录

以下命令均以 `e2_unetpp/` 为工作目录。`models/` 与 `train_e2.py` 同级，保留 `from models.unetpp import UNetPlusPlus, count_parameters` 的脚本导入方式。

```powershell
python -m pip install -r requirements-e2.txt
python train_e2.py --data-dir ..\preprocessed_2d_seed42 --output-dir .\outputs\e2_unetpp
```

PyTorch 需另行安装合适的 CPU/CUDA wheel。恢复运行可在同一输出目录追加 `--resume`。默认输出 `outputs/e2_unetpp` 已被 Git 忽略。公共文件 [`../prepare_data.py`](../prepare_data.py)、[`../preprocess_config.json`](../preprocess_config.json)、[`../create_data_deliverables.py`](../create_data_deliverables.py) 留在根目录，预处理命令见 [DATA_PROCESSING_REPORT_CN.md](DATA_PROCESSING_REPORT_CN.md)。
