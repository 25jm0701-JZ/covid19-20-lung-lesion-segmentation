# Attention U-Net 与损失函数对照

陈少鹏 · COVID-19-20 肺部 CT 病灶分割

## 实验设计

| 配置 | 结构 | 训练损失 |
|---|---|---|
| E1-repro | 标准 2D U-Net | 0.5 BCEWithLogits + 0.5 软 Dice Loss |
| E3 | Attention U-Net | 0.5 BCEWithLogits + 0.5 软 Dice Loss |
| E4-fn07 | Attention U-Net | Focal Tversky，FN 0.7、FP 0.3、γ = 4/3 |
| E4-symmetric | Attention U-Net | Focal Tversky，FN 0.5、FP 0.5、γ = 4/3 |

E1-repro 使用与 E3 相同的四级 U-Net 骨架。仓库的公开 E1 记录提供了约 1.94M 参数和汇总指标，病例图使用本项目的 E1 复跑权重。骨架使用 16、32、64、128、256 通道、最大池化和 2 × 2 转置卷积。注意力模型在每次拼接前，用同分辨率解码器特征生成单通道空间系数，对对应编码器跳连逐位置加权。输出为单通道 logits。

Focal Tversky 在整批空间上以 FP32 累加 `TP = Σ(p·y)`、`FN = Σ((1−p)·y)`、`FP = Σ(p·(1−y))`。令 `e = w_FN·FN + w_FP·FP`，平滑常数为 1，计算 `[e/(TP+e+1)]^0.75`。这一写法等价于项目指定的 `(1−TI)^(1/γ)`，并处理了完全匹配时的零点梯度。

三组注意力实验读取同一个训练前 checkpoint，保存其 SHA-256。每轮 512 批、每批两个样本。每批从正切片和全背景切片各取一个，两个分层各自循环洗牌，一个循环内遍历该层全部切片。验证使用全量切片。AdamW 学习率 0.001、权重衰减 0.0001、训练随机水平翻转、CUDA FP16 AMP，最多 50 轮。验证正切片平均软 Dice 连续 10 轮无提升即停止。最终 checkpoint 与二值阈值按验证集微平均 Dice 选择。并列先选较高阈值，再选较早轮次。同一次测试前向额外记录固定阈值 0.5 的指标。

原始 NIfTI GT 上按 26 邻域分出三维病灶。病灶体积等于体素数乘以仿射矩阵给出的单体素体积。用训练集病灶体积的 Q1 划定小病灶，测试侧采用小于或等于 Q1 的全部 GT 连通域。预测先按冻结阈值二值化，再以最近邻恢复平面尺寸，逆转 RAS 轴排列，按需用 NIfTI 仿射对齐 GT 体素网格。逐病灶计算覆盖比例，再对每个病灶等权平均。

## 运行

从仓库根目录运行（设置 `PYTHONPATH=e3_e5_attention_loss\src`）。使用支持 CUDA 的 PyTorch，Windows RTX 4060 环境已验证 CUDA 12.4 wheel。数据必须按团队的 `split_seed42.csv` 和 `prepare_data.py` 处理。

```powershell
python -m pip install -r e3_e5_attention_loss\requirements-attention.txt
python prepare_data.py --train-dir Train
$env:PYTHONPATH = "e3_e5_attention_loss\src"
python -m attention_experiments.smoke
python -m attention_experiments.train
python -m attention_experiments.evaluate
python -m attention_experiments.figures
```

`train` 支持 `--cuda-graph`，用于具备 fused AdamW 的 CUDA PyTorch。恢复时沿用运行目录、CUDA 后端、配置和软件环境。各组从最近一轮完整 checkpoint 恢复，完成的组自动跳过。测试预测使用训练完成后写入 `locked_selection.json` 的 checkpoint 校验值和验证阈值。

## 输出

| 目录 | 内容 |
|---|---|
| `outputs/attention_seed42/initialization/` | 三组共享初始化与 E1 复跑初始化 |
| `outputs/attention_seed42/checks/` | 尺寸、4 切片过拟合、损失与梯度核对 |
| `outputs/attention_seed42/E*/` | 完整配置、训练曲线数据、验证阈值曲线数据、选定权重、软 Dice 最佳权重、可续训状态 |
| `outputs/attention_seed42/evaluation/` | 全集与逐病例指标、逐病灶覆盖及对比表、病例图索引 |
| `outputs/attention_seed42/figures/` | 结构、训练、阈值、性能、小病灶与病例对照图 |

基线协议见 [团队统一实验规则](../../MODEL_EXPERIMENT_PROTOCOL_CN.md)。数据见 [MedOtter COVID-19-20](https://huggingface.co/datasets/MedOtter/COVID-19-20)。结构参考 [Oktay 等，Attention U-Net](https://arxiv.org/abs/1804.03999)，损失参考 [Abraham 与 Khan，Focal Tversky](https://arxiv.org/abs/1810.07842)。

## E4 优化实验

使用 Luolin 提交的 E2 UNet++ 权重，在团队验证缓存上复算 Dice、IoU、Precision 和 Recall。在相同原始 GT 网格上复算小病灶平均覆盖率和完全漏检数。E2 的每轮训练为 6,142 个 batch，原 E4 为 512 个 batch。优化实验调整了输入和训练预算，结果用来比较完整分割方案。

E4-context 用前一张、当前张和后一张切片预测中心 mask，病例边界重复最近切片。其余网络层保留四级 Attention U-Net 设置，损失采用原主配置。初始化将第 47 轮 E4 的第一层卷积权重复制到中心通道，相邻通道初始为零。训练增加成对空间增强和小病灶切片抽样。

E4-hard 延续三切片输入和相同 Focal Tversky 损失。用上一阶段权重在训练集上计算难例得分，额外抽样漏检多的阳性切片和误检多的背景切片。输出层以 0.45 缩放初始化 logits，优化器采用独立的余弦学习率。

验证在同一批 30 例病例上比较单模型、水平翻转、检查点平均和融合。阶段目标为 Dice 至少高于最强基线 0.03，同时 IoU、Precision、Recall 和小病灶平均覆盖率领先，且完全漏检数更低。新候选的阈值与权重只用验证集选择。

```powershell
python -m attention_experiments.optimize_e4
python -m attention_experiments.validate_optimized
python -m attention_experiments.optimize_e4 --experiment E4-hard
python -m attention_experiments.validate_optimized --experiment E4-hard
python -m attention_experiments.validate_e4_components
```

运行优化实验的验证脚本需要原实验输出中的小病灶体积定义、E1/E3/E4 的验证复核记录，以及核验过的 E2 参考指标。默认输出目录为 `outputs/e4_optimized/`。

## E5 混合损失与双视野

E5 延续 E4 的三切片 Attention U-Net。主损失为 0.55 Focal Tversky 加 0.45 BCEWithLogits，BCE 的阳性权重为 1.25。Focal Tversky 的 FN、FP 和指数沿用原 E4 主配置。

E5-context 使用共享全视野输入。E5-roi 从轴位 CT 的软组织轮廓和内部低密度区域估计病例级裁剪框，从原始网格裁剪并缩放到 256 × 256。裁剪框仅由 CT 确定。验证使用同一共享网格计算总体指标，并在原始 GT 三维网格计算小病灶覆盖。

E5-wide 将编码器四级与瓶颈加宽至 32、64、128、256、512 通道。初始化复制父模型的特征通道，并按输入通道复制倍数缩放卷积权重。训练增加 64 × 64 和 128 × 128 两个侧输出，损失权重分别为 0.10 和 0.20。推理只使用最终头。

双视野融合对两种视野的预测分数加权，裁剪框外使用全视野分数。E2 辅助融合单独计分，以 E5 和 E2 各自的验证工作点居中，比较概率与 logits 两种混合方式。水平翻转和轴向平滑的使用记录在推理配方中。轴向平滑在单个病例内对前、中、后切片的 logits 使用 0.15、0.70、0.15 的权重。

E5-nested 单独检验 E2 迁移。U-Net++ 主干读取核验过的 E2 checkpoint，四级最深跳连上的注意力门读取 E4 的门控与上采样权重。残差门的初始增益为零，首层的原有卷积核放到中心切片通道，微调时更新三切片输入和注意力门。预测使用迁移后模型的权重。

验收在同一 30 例验证集上比较体素微平均 Dice、IoU、Precision、Recall 和原始三维网格的小病灶覆盖率。E5 的目标为同一阈值下 Dice 较最强基线提高至少 3 个百分点，另外四项指标分别超过各自最强基线，小病灶完全漏检数也低于各基线。配置、阈值、逐病例和逐病灶统计随验证结果保存。

```powershell
python -m attention_experiments.optimize_e4 --experiment E5-context --run-root outputs/e5
python -m attention_experiments.e5_roi
python -m attention_experiments.train_e5_roi
python -m attention_experiments.validate_e5
```

加宽方案由父权重的输入视野决定入口。全视野使用 `optimize_e4 --experiment E5-wide --run-root outputs/e5 --parent <checkpoint>`，裁剪视野使用 `train_e5_roi --experiment E5-wide --parent <checkpoint>`。验证脚本的 `--compare-e2-fusion` 开关用于额外评估 E2 辅助融合。默认训练与筛选输出保存在 `outputs/e5/`。

```powershell
python -m attention_experiments.optimize_e4 --experiment E5-nested --run-root outputs/e5
python -m attention_experiments.validate_e5_transfer --run-root outputs/e5
```

嵌套迁移使用验证通过的 E2 权重和 SHA-256 记录，路径与 E2 对照共用。迁移验证在全视野与裁剪方案完成计分后执行，结果单独保存在 `validation_transfer/`，并写入 E5 验证汇总。

完成验证冻结后，可使用一次性测试集评测脚本对 30 例测试集执行零调参推理（写入 `outputs/e5/test_evaluation/`，冻结结果已归档于 `e3_e5_attention_loss/results/e5_optimization/`）：

```powershell
python -m attention_experiments.evaluate_e5_test --run-root outputs/e5
```
