# 数据处理与质检记录

## 数据划分

使用 MedOtter/COVID-19-20 的公开 Train 数据和项目固定清单 `split_seed42.csv`。检查结果为 199 个病例、199 对 CT/mask；按病例划分为 train 139 例、val 30 例、test 30 例。没有缺失配对。

| Split | 病例数 | 轴位切片数 |
|---|---:|---:|
| Train | 139 | 9,643 |
| Validation | 30 | 2,115 |
| Test | 30 | 1,947 |
| 合计 | 199 | 13,705 |

## 预处理

所有病例按项目 v1 设置逐例处理：读取 NIfTI 方向并统一为 RAS 轴位；HU 限制在 `[-1000, 400]` 并缩放到 `[0, 1]`；保留所有切片（包括全背景切片）；CT 用双线性插值、mask 用最近邻插值缩放到 `256×256`。未做物理间距重采样，原始 spacing 保存在每例缓存和 `index.csv` 中。

缓存位于 `preprocessed_2d_seed42`，每例一个 NPZ，含 `image`、`mask`、病例 ID、split、切片序号、spacing 和源形状。本次共生成 13,705 张轴位切片。

## 质检与病灶体积

`create_data_deliverables.py` 检查 CT/mask 的原始尺寸、affine 方向矩阵、spacing 和 mask 二值性，并核对原始 mask 病灶体素数与划分清单。199 对均通过（0 个错误）。

`quality_control/lesion_volumes.csv` 使用**原始网格**的病灶体素数乘以原始三轴 spacing 的乘积，给出 `mm³` 和 `mL`。体积没有从缩放到 `256×256` 的缓存 mask 反推。`quality_control/qc_overlays/` 为 train、val、test 各一张代表性 CT 与 mask 叠图。

## 可复现命令

以下命令统一以 `e2_unetpp/` 为工作目录；公共预处理和质检程序仍在上一级根目录：

```powershell
python ..\prepare_data.py `
  --train-dir ..\Train `
  --manifest ..\split_seed42.csv `
  --config ..\preprocess_config.json `
  --output-dir ..

python ..\create_data_deliverables.py `
  --train-dir ..\Train `
  --manifest ..\split_seed42.csv `
  --cache-dir ..\preprocessed_2d_seed42 `
  --output-dir ..\quality_control
```

若数据不在 `../Train/`，将 `--train-dir` 改为实际目录。缓存写入根目录 `preprocessed_2d_seed42/`；质检图、原始网格体积表及质检 JSON 写入根目录 `quality_control/`。两类目录均由 `.gitignore` 忽略，不提交这些产物。
