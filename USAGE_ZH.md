# BioSR 训练与推理使用手册

## 安装

使用 Python 3.10 或更新版本。在解压后的仓库目录运行 `python -m pip install -r requirements.txt`。如需 GPU 训练，请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装适配显卡驱动的 CUDA 版，再安装其他依赖。本文命令中的 `--device cuda:0` 指当前进程可见的第一张卡。单卡机器可直接使用它。Linux 下如需选物理 GPU 6，可在命令前加 `CUDA_VISIBLE_DEVICES=6`。

## 用自带示例检查

```bash
python smoke_test.py
```

示例为微管 Cell_001 的 noise02 原始 MRC，含同一次采集的 9 张 SIM 相位图。检查程序在 CPU 上训练 2 步，重新加载权重，对同一份采集执行推理并验证输出的尺寸、类型和值域。

如需留下结果，可分开执行：

```bash
python zs_prd.py train --input examples/Microtubules/Cell_001/RawSIMData_level_02.mrc --output outputs/demo/models --steps 2 --device cpu
python zs_prd.py infer --input examples/Microtubules/Cell_001/RawSIMData_level_02.mrc --checkpoint outputs/demo/models/2_G.pth --output outputs/demo/result --device cpu
```

查看 `outputs/demo/result/E.tif`（模型输出）和 `R.tif`（归一化的 DPR 输入），均为 float32。两步模型仅用于验证运行流程。

## 运行 Figure 2 方案

用 `git clone https://github.com/qc17-THU/DL-SR.git` 获取作者的公开仓库和下载说明，再从 [BioSR 原始数据](https://doi.org/10.6084/m9.figshare.13264793.v9)下载 MRC。解压后，数据根路径应直接包含 CCPs、Microtubules 和 ER 目录。具体结构见 [README](README.md)。

```bash
python zs_prd.py figure2 train --data-root data/BioSR --structure mts --output outputs/figure2 --device cuda:0
python zs_prd.py figure2 infer --data-root data/BioSR --structure mts --output outputs/figure2 --device cuda:0
```

其它结构将 `mts` 换为 `ccps` 或 `er`。每个结构训练一个 noise02 模型，Cell_001–003 用于训练，Cell_004 起用于推理。默认训练 50,000 步，保存到 `outputs/figure2/mts/noise02/models/50000_G.pth`。推理结果在同级 `results/Cell_XXX/` 中。训练时可以通过 `train --input` 显式传入一张或多张同结构、同噪声条件的原始 MRC。单个样本可使用 `infer --checkpoint` 直接加载对应模型。

输入文件须包含九相位数据。如果出现 CUDA unavailable，请检查当前 PyTorch 是否为 CUDA 版本，或在示例中指定 `--device cpu`。如找不到训练数据，请检查 `--data-root` 和解压后目录层级，ER 原始文件位于每个细胞的 `RawSIMData/` 子目录。
