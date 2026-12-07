# 项目交接说明（给组员和 AI 助手）

这份文件用来快速接手本项目。先读它，再按需查看仓库中的预处理和实验协议文档。

## 我们在做什么

课程项目：用胸部 CT 图像分割 COVID-19 肺部病灶，并比较 U-Net 及其变体。输入是一张 CT 切片，输出是同一位置的病灶区域预测图。

当前 E1 是**二维（2D）U-Net**：逐张处理轴位 CT 切片，不是 3D U-Net。

## 数据和共享文件

- 数据来源：[MedOtter/COVID-19-20 的 Train 数据](https://huggingface.co/datasets/MedOtter/COVID-19-20/tree/main/Train)，共 199 个病例，约 3.86 GB。
- 公开仓库：<https://github.com/25jm0701-JZ/covid19-20-lung-lesion-segmentation>
- 仓库保存病例划分、预处理脚本、配置、各实验的代码和结果表；不保存 CT、mask、预处理缓存或模型权重。
- 所有人使用同一病例划分：训练 139 例、验证 30 例、测试 30 例。划分清单是 [`split_seed42.csv`](split_seed42.csv)，不可自行重新随机划分，也不能按切片拆分病例。
- 下载数据后，按 [`DATA_AND_PREPROCESSING.md`](DATA_AND_PREPROCESSING.md) 运行 [`prepare_data.py`](prepare_data.py)，使用 [`preprocess_config.json`](preprocess_config.json) 生成本机缓存（默认在仓库根目录生成 `preprocessed_2d_seed42/`，已被 git 忽略）。

## 仓库结构

每个实验一个顶层目录，公共文件留在根目录：

```text
根目录         README / 预处理脚本 / 划分清单 / 协议文档
e1_unet/       E1 代码、配置、结果表（results/）和说明
e2_unetpp/     E2 完成后放这里
```

E1 的代码在 [`e1_unet/src/`](e1_unet/src)，结果表在 [`e1_unet/results/E1_balanced_softdice/`](e1_unet/results/E1_balanced_softdice)，模型权重（`.pt`）不入库，需要时向 E1 负责人要或自己重训。

## 统一预处理

1. 读取 NIfTI 格式 CT 和对应的病灶 mask，并统一方向。
2. CT HU 截断到 `[-1000, 400]`，再归一化至 `[0,1]`。
3. 全部轴位切片都保留，包括没有病灶的切片。
4. CT 和 mask 一起缩放到 `256×256`；CT 用双线性插值，mask 用最近邻插值。
5. 不做 spacing 重采样；验证集、测试集不做增强。

所有组员应使用相同数据、划分和预处理。不要私自改 HU 范围、图像尺寸或插值方法。

## 成员分工

- **Junwei Zhang：E1，标准 2D U-Net 基线。**
- **E2：U-Net++ 结构变体。**
- **E3：Attention U-Net 结构变体。**
- **E4：损失函数对比/消融。**

结构比较时只改网络结构；损失函数消融时只改损失函数。GPU 型号不同也先保持相同训练设置，避免一次改多个条件。

## 当前 E1 实验规则

- 四级 2D U-Net，基础通道数 16，输入/输出各 1 通道，约 1.94M 个可学习参数。
- 损失：`0.5 × BCEWithLogits + 0.5 × Soft Dice Loss`。
- AdamW，学习率 `0.001`，weight decay `0.0001`，batch size 2。
- 训练时约一半抽有病灶切片、一半抽其他切片；这是为减少空白切片主导训练，只应用于训练集。
- 最多 50 轮；验证集有病灶切片的平均软 Dice 连续 10 轮不提升则早停。
- FP16/AMP；训练集随机水平翻转。
- 在验证集上选 checkpoint 和阈值；测试集只在方案确定后评估，不用测试结果调参。

术语：学习率、batch size、weight decay 等是**超参数**；训练学出来的数值是**可学习权重**；保存某一轮权重的文件叫 **checkpoint**；Dice、IoU、Precision、Recall 是**评价指标**。详见 [`MODEL_EXPERIMENT_PROTOCOL_CN.md`](MODEL_EXPERIMENT_PROTOCOL_CN.md)。

## E1 当前结果

这是项目内的基线实验结果，不是临床可用模型。验证集阈值/检查点选择后，最终测试一次（30 例、1,947 张切片）：

| 集合 | 阈值 | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Validation | `0.0005` | `0.4513` | `0.2914` | `0.4968` | `0.4134` |
| Test | `0.0005` | `0.3835` | `0.2373` | `0.2805` | `0.6060` |

训练实际第 41 轮早停。训练选模的最佳正切片软 Dice 在第 31 轮；验证阈值比较最后选择了第 41 轮 checkpoint 和阈值 `0.0005`。测试集 Precision 偏低，仍有较多误报。与旧版 E1 测试 Dice `0.2893` 相比，本轮提高，但应谨慎解释。

指标是把整个划分里所有切片、所有像素的 TP/FP/FN 汇总后再相除（pooled），不是逐病例 Dice 的平均；两者不要混用。完整定义见 [`e1_unet/docs/METRICS_AND_EVAL_PROTOCOL.md`](e1_unet/docs/METRICS_AND_EVAL_PROTOCOL.md)。

## 给接手工作的 AI 助手

请先阅读本文件、[`README.md`](README.md)、[`DATA_AND_PREPROCESSING.md`](DATA_AND_PREPROCESSING.md) 和 [`MODEL_EXPERIMENT_PROTOCOL_CN.md`](MODEL_EXPERIMENT_PROTOCOL_CN.md)。然后遵守以下事项：

1. 先确认你负责的是 E1、E2、E3 还是 E4，不要替其他成员改模型。
2. 保持 `split_seed42.csv` 和统一预处理不变；病例级隔离，禁止测试集调参。
3. 做 E2/E3 时只改网络结构；做 E4 时只改损失函数。记录所有偏离统一规则之处。
4. 汇报代码/文件位置、做了什么、如何运行、Validation 和 Test 的 Dice/IoU/Precision/Recall、最佳 checkpoint/epoch、阈值、设备及训练耗时。
5. 数据、缓存、checkpoint 和大型输出留在本地或团队指定存储，不上传 GitHub。

### 可直接复制给 AI 的开工提示

```text
我在做 COVID-19-20 肺部病灶分割课程项目。请先阅读项目根目录中的 PROJECT_HANDOFF_FOR_AI_CN.md、DATA_AND_PREPROCESSING.md 和 MODEL_EXPERIMENT_PROTOCOL_CN.md，再开始工作。
我的分工是：【填写 E1/E2/E3/E4】。请只完成我的分工，沿用 split_seed42.csv、统一预处理和本项目评估规则。结构比较只改网络结构；损失消融只改损失函数。不要用测试集调参，不要把数据、缓存或 checkpoint 上传 GitHub。先说明你准备修改哪些文件，然后直接完成代码/文档；最后给出运行命令、结果和仍需我执行的步骤。解释请用新手能懂的中文。
```
