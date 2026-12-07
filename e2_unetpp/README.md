# E2: UNet++ — Luolin Liu

`models/unetpp.py` 与 `train_e2.py` 同级。E2 使用基础通道数 16、4 次下采样、嵌套密集跳连、单输出头且关闭深监督，共 2,291,681 个可学习参数。

## 运行方式

以下命令的工作目录均为 `e2_unetpp/`，先从仓库根目录进入该目录。安装适合本机的 PyTorch CPU/CUDA wheel，再安装其他依赖：

```powershell
python -m pip install -r requirements-e2.txt
python train_e2.py --data-dir ..\preprocessed_2d_seed42 --output-dir .\outputs\e2_unetpp
```

恢复同一输出目录中的 `last_training.pt`：

```powershell
python train_e2.py --data-dir ..\preprocessed_2d_seed42 --output-dir .\outputs\e2_unetpp --resume
```

省略 `--output-dir` 时默认同样输出到 `outputs/e2_unetpp`。该目录已被忽略。公共预处理与质检命令见 [数据处理报告](DATA_PROCESSING_REPORT_CN.md)，其中 `../prepare_data.py` 必须与 `../preprocess_config.json` 配套使用。

## 文档与结果

- [模型与超参数说明](E2_MODEL_NOTE_LUOLIN.md)
- [E2 结果与 E1/E2 核验](E2_RESULTS_CN.md)
- [实现细节与交接](E2_IMPLEMENTATION_CN.md)
- [30 个测试病例的指标](E2_test_per_case.csv)
- [数据处理与质检报告](DATA_PROCESSING_REPORT_CN.md)
- [公共预处理](../DATA_AND_PREPROCESSING.md)、[统一划分](../split_seed42.csv)、[实验协议](../MODEL_EXPERIMENT_PROTOCOL_CN.md)、[E1](../e1_unet/README.md)

源码及小型说明/指标表可以入库。CT、mask、NPZ 缓存、checkpoint 权重、预测、质检叠图和运行输出留在本地或团队指定存储。
