# COVID-19-20 划分与预处理说明（不含影像）

本包不含 CT、mask 或处理后的缓存。每位组员从 [MedOtter/COVID-19-20 的 Train 文件夹](https://huggingface.co/datasets/MedOtter/COVID-19-20/tree/main/Train) 下载原始病例，然后按本包中的固定清单和脚本，在本机生成相同的训练输入。

## 固定病例划分

`split_seed42.csv` 是全组唯一划分依据：139 个病例用于训练，30 个用于验证，30 个用于最终测试。种子是 42，清单已固定；不要在每个人的电脑上重新随机划分。

一个病例 ID 对应一对文件：`<id>_ct.nii.gz` 是 CT，`<id>_seg.nii.gz` 是病灶 mask。两者必须一起跟随清单中的 `split`。不能把一个病例的切片拆到不同集合。

## 统一预处理设置

`preprocess_config.json` 是本项目的预处理 v1 配置；`prepare_data.py` 按该配置生成 2D NPZ 缓存：

1. 读取 NIfTI 中的 CT、mask 以及方向信息，把切片方向统一为轴位/RAS。
2. CT 值用 HU 表示。把 HU 限制在 `[-1000, 400]`，低于 -1000 的按 -1000 处理，高于 400 的按 400 处理，再换算到 `[0,1]`。这只是改变亮度数值范围，不是裁掉图像区域。
3. 保留每个病例的全部轴位切片，包括没有病灶的切片。
4. 每张切片缩放到 `256×256`：CT 用双线性插值；mask 用最近邻插值，确保标签仍为 0/1。
5. 不做体素 spacing 重采样；spacing 记录在缓存索引和病例缓存中。缓存不做增强；如需增强，只对训练集在线处理，验证/测试不增强。

因此所有组员应运行同一个脚本、使用同一清单和配置。不要各自调 HU 范围、尺寸或插值方法，否则输入数据不同，模型结果不能公平比较。

## 在 Windows 上运行

先安装 Python 依赖（已经有 NumPy 和 Pillow 的环境无需重复安装）：

```powershell
python -m pip install numpy pillow
```

下载并解压 Hugging Face 的 `Train` 数据后，在 PowerShell 里运行：

```powershell
python .\prepare_data.py `
  --train-dir "D:\path\to\COVID-19-20\Train" `
  --output-dir "D:\path\to\my_prepared_data"
```

把 `D:\path\to\...` 换成你电脑上的实际路径。脚本会按清单查找 CT/mask 文件，并在 `my_prepared_data\preprocessed_2d_seed42` 中创建缓存、`index.csv` 和本次配置记录。缓存每病例一个 NPZ，内含 `image`、`mask`、病例 ID、split、切片序号和 spacing。图像形状为 `(切片数, 1, 256, 256)`。

完成后，三个 split 应分别是 139、30、30 个病例；总计 199 个病例。脚本不会重新随机切分。若本机内存有限，脚本逐病例处理，不会一次把整个数据集载入内存。

## 数据来源与论文引用

MedOtter 发布了 199 例带 mask 的训练 CT。官方验证病例没有公开 mask，官方测试病例不可下载，因此项目在这 199 例内部固定划分 train/val/test。

Roth HR, Xu Z, Tor-Díez C, et al. “Rapid artificial intelligence solutions in a pandemic — The COVID-19-20 Lung CT Lesion Segmentation Challenge.” *Medical Image Analysis*, 82:102605, 2022. doi:10.1016/j.media.2022.102605.

