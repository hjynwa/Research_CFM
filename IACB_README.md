# IACB | 索引对齐双码本图像恢复

IACB 用配准的 LQ/HQ 图像对学习两套码本。冻结的 HQ 模型定义每个索引的含义，LQ 编码器和 LQ 码本学习从退化图像预测这个索引。推理只需要 LQ 图像和两阶段的权重。

```text
训练    HQ → 冻结 HQ Encoder → HQ 量化 → 目标索引 k
                                            ↓
        LQ → 可训练 LQ Encoder → 特征 z → 监督 LQ 码本第 k 行
                                    └→ 对全部 LQ 原型分类

推理    LQ → LQ Encoder → LQ 最近邻索引 j → HQ 码本第 j 行
                                         → post_quant_conv → HQ Decoder → 恢复图像
```

训练时指定同一索引可以对齐码本，但 LQ 独立查询仍可能出错。请用验证集的 Top-1 和恢复质量判断收益。现有 CFM 流程见 [CFM_README.md](CFM_README.md)。

## 1. 环境与数据

在仓库根目录使用 Python 3.11。已有 CFM 环境可以直接复用。新环境可按下面的命令安装，GPU 用户按服务器的 CUDA 版本选择匹配的 PyTorch wheel。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'setuptools<81' wheel 'numpy<2' torch==2.1.2 torchvision==0.16.2
python -m pip install --no-build-isolation -r requirements.txt
```

编辑 [options/iacb.yml](options/iacb.yml)。默认目录布局如下，训练和验证要使用互不重叠的图像。

```text
datasets/train/hq/scene/001.png
datasets/train/lq/scene/001.png
datasets/val/hq/scene/002.png
datasets/val/lq/scene/002.png
```

- 使用同尺寸、逐像素配准的 8 位三通道 RGB 图，按相对路径配对。低分辨率输入需事先对齐至 HQ 网格。
- 训练同步随机裁剪、翻转和旋转。训练图像边长至少为 `gt_size`，裁剪尺寸须为下采样倍率的整数倍。
- 命令默认使用单张可用 GPU，否则使用 CPU。可加 `--device cpu` 或 `-opt 自定义配置.yml`。本入口不做分布式训练。
- 每组实验使用单独的 `work_dir`，避免覆盖同名文件。更换目录后同步更新 `stage1.checkpoint.path`。只加载可信来源的权重。

## 2. Stage 1 · 准备 HQ 教师

**已有 HQ 模型时直接跳到 Stage 2.1**。先填写 `stage1.config_path` 和 `stage1.checkpoint.path`。拓扑、归一化范围、量化器参数必须匹配已有权重。支持 taming VQModel 的单码本 VectorQuantizer2，无 remap。Lightning 权重通常使用 `state_dict_key: state_dict`，裸权重字典使用 `null`。可配置 `strip_prefix` 和 `ignore_prefixes`。

从头训练可使用 [示例拓扑](options/stage1/iacb_hq.yml)，默认 K=1024、D=256、下采样 8 倍。此步骤只需要训练集 HQ 目录。

```bash
python -m scripts.iacb stage1
```

生成器使用 RGB L1 和 VQ 损失。默认完成 10000 次更新后加入权重 0.05 的对抗项，使用局部判别器和 hinge loss。设置 `hq_train.gan_weight: 0` 可关闭对抗训练。每轮覆盖保存 `experiments/IACB/hq.pth`，仅含 HQ 生成器权重和轮次。进入下一阶段前固定这份权重，后续会核对其 SHA-256 和拓扑摘要。

## 3. Stage 2.1 · 按 HQ 索引初始化 LQ 码本

```bash
python -m scripts.iacb init
python -m scripts.iacb eval --checkpoint experiments/IACB/init.pth
```

1. 冻结整个 HQ 模型，独立复制 encoder 和 quant_conv 到 LQ 分支。
2. 遍历完整训练图像，不随机裁剪或增强。由 HQ 量化器产生每个位置的标签 $k_i$，由 LQ 分支提取单位特征 $z_i$。
3. 按标签累加特征及计数。令 $S_k=\{i:k_i=k\}$，用 $e^l_k=\mathrm{normalize}(\sum_{i\in S_k}z_i/|S_k|)$ 初始化每一行。未命中或合向量近零的行保留归一化 HQ 初值。

输出 `init.pth` 包含 LQ 模型、每行命中次数 `counts` 和教师标识。第二条命令可选，用来记录微调前的检索表现。初始化和验证只统计完全落在原图内的 latent 位置。整图处理的显存开销随图像尺寸增加，尤其要注意 VQ 模型的注意力层。

## 4. Stage 2.2 · 监督微调

```bash
python -m scripts.iacb train
python -m scripts.iacb eval
```

默认从 `init.pth` 开始，训练 LQ 编码器、投影层和码本。令 $q=e^l_{k_i}$，$\mathrm{sg}$ 表示停止梯度。特征和 LQ 码本向量均做 L2 归一化。

| 项 | 计算方式 |
| --- | --- |
| VQ | MSE(q, sg(z)) + β MSE(z, sg(q))，β 默认 0.25 |
| 索引交叉熵 | 以 HQ 索引为标签，所有 LQ 码的负平方欧氏距离除以温度作为 logits，温度默认 0.1 |
| 可选 LQ 重建 | LQ 解码器通过直通估计器接收指定原型，计算与输入 LQ 的 RGB L1 |

总损失为 VQ + 交叉熵 + `rec_weight` × LQ 重建。默认 `rec_weight: 0.0` 不建立 LQ 解码器。要比较重建监督，可在新实验目录设为 1.0，指向同一份 HQ 教师，重新执行 `init` 和 `train`。此时独立复制 HQ 的 post_quant_conv 和 decoder，并随 LQ 分支训练。

每轮保存 `latest.pth`。续训前将 `lq_train.epochs` 设为目标总轮数，下面的命令恢复模型、Adam 状态和已完成轮次。随机裁剪序列不会逐步复现。

```bash
python -m scripts.iacb train --checkpoint experiments/IACB/latest.pth
```

验证使用 LQ 自主预测的索引解码。输出的 `top1` 是全部有效位置的命中率，`usage` 是预测覆盖的码本比例，`tokens` 是有效位置数。PSNR 和 SSIM 按图像等权平均，跳过非有限值和未定义值，无有效值时返回 null。

## 5. 无 GT 推理

```bash
python -m scripts.iacb infer --input datasets/val/lq --output results/IACB
```

可输入单张图或目录，默认加载 `latest.pth`，可用 `--checkpoint` 指定其他 IACB 权重。仅按 LQ 预测索引查询原始 HQ 码本。图像右侧和底部复制补齐，解码后裁回原尺寸，按原相对路径保存 PNG。

## 6. 测试与代码

```bash
OMP_NUM_THREADS=1 python -m pytest tests -q
```

[双码本实现](archs/iacb.py) · [命令入口](scripts/iacb.py) · [集成测试](tests/test_iacb.py)

测试使用微型 VQ 模型和合成图像，覆盖条件均值、教师冻结、梯度、训练、续训、验证、无 GT 推理与教师不匹配检查。示例超参数需要在实际数据上验证。
