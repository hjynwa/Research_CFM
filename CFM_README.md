# Codebook Flow Matching (CFM)

CFM 在冻结的 HQ VQVAE 码本上学习 LQ → HQ 的多步硬检索。项目使用 BasicSR-examples 的注册机制及 pip 安装的 BasicSR 1.4.2。

## 1. 环境

参考环境为 Python 3.11、PyTorch 2.1.2、torchvision 0.16.2、NumPy 1.26。CUDA 服务器选择与机器环境匹配的 PyTorch 官方 wheel。BasicSR 1.4.2 使用的 torchvision 旧接口在 torchvision 0.17 中移除，因此参考环境限制在 0.16.2。

从 CFM 根目录运行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

本地已创建 `.venv`。CPU 测试可通过以下命令执行。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests -q
```

## 2. Stage-1 资产和数据配置

填写 [options/stage1/vq_stage1.yml](options/stage1/vq_stage1.yml) 中的真实 VQVAE 拓扑。支持 taming VQModel 的 VectorQuantizer2、无 index remap、单码本结构。需要填写真实 K、D、训练图像归一化范围和 ddconfig。权重形状必须与配置严格一致。

填写 [options/train_cfm.yml](options/train_cfm.yml) 中的 Stage-1 checkpoint 及训练/验证数据目录。对于 Lightning checkpoint，通常使用 `state_dict_key: state_dict`。若 checkpoint 本身就是权重字典，配置 `state_dict_key: null`。如键带前缀，显式填写 `strip_prefix`。训练辅助参数通过 `ignore_prefixes` 声明，例如 `loss.`。实际权重的哈希会记录在 Stage-2 checkpoint 中。

训练数据为同尺寸、严格配准的 RGB 8-bit LQ/HQ 图像。支持递归目录、BasicSR meta-info 文件及 LMDB。目录模式按相对路径及 `filename_tmpl` 匹配。训练阶段对配对图像同步裁剪、翻转和旋转。任意尺寸推理会在右下补齐至 VQVAE 下采样倍率，输出裁回原始尺寸。几何指标只统计完整位于原图内的 latent cell。

## 3. 实验流程

### 3.1 训练前几何诊断

```bash
python -m scripts.analyze_geometry -opt options/train_cfm.yml --split train \
  --steps 1 2 4 8 16 32 --output results/geometry
```

输出 `metrics.json`，统计不同 LQ/HQ 码对中的中间码存在率、实际跳转次数、第一次换码时间、教师距离曲线以及初始余弦区间的分组统计。中点严格胜出判据使用 FP32 的 1e-6 数值容差。接近相等的分数归入未发现严格中间码一组。

### 3.2 训练主模型和独立单步对照

```bash
python train.py -opt options/train_cfm.yml
python train.py -opt options/train_single_step.yml
```

单步对照的时间始终为 0，其余网络和优化参数与主模型一致。填写两个配置中的相同 Stage-1 与数据路径。使用 `num_gpu: 0` 进行 CPU 调试。

多 GPU 训练使用 BasicSR 的分布式入口。

```bash
torchrun --nproc_per_node=2 train.py -opt options/train_cfm.yml --launcher pytorch
```

可通过 `--auto_resume` 自动恢复，或填写 `path.resume_state`。训练状态保存优化器、调度器、迭代和 CFM 元数据。模型权重遵循 BasicSR 的 `net_g_<iter>.pth` 和 `net_g_latest.pth` 命名。

### 3.3 配对测试和多步对照

先填写 [options/test_cfm.yml](options/test_cfm.yml) 的 Stage-1、数据及 checkpoint。

```bash
python test.py -opt options/test_cfm.yml

python -m scripts.compare_steps -opt options/test_cfm.yml \
  --steps 1 2 4 8 --save-images --save-trajectory \
  --single-step-checkpoint experiments/CFM_single_step/models/net_g_latest.pth \
  --output results/step_comparison
```

关闭新硬码反馈时，网络每步都接收原始 LQ 码，时间、连续位置更新和全码本搜索维持原定义。独立单步模型应使用 `start_probability: 1.0` 对应的 checkpoint。

输出包括：

- `metrics.json`，逐步微平均中心化余弦距离、最差 10% 距离、邻域命中率、精确码准确率、原始特征 L2、PSNR/SSIM，以及更新、纠正、回退和振荡比例。报告包含相对同一 checkpoint 单步检索的指标差值。
- `per_image.csv`，相同指标的逐图结果。
- `trajectory.npz`（启用时），从 LQ 开始的整数码轨迹、每轮预测终点及配对测试的 HQ 码。
- 每个配置的最终硬解码图片，并在启用轨迹时保存中间图像。

各图像 PSNR/SSIM 等权平均，码本几何指标按全部有效 token 汇总。完全相同图像的无限 PSNR 或尺寸不足 11×11 的未定义 SSIM 在 JSON 中记录为 null。

### 3.4 无 GT 推理

```bash
python -m scripts.inference -opt options/test_cfm.yml \
  --input /path/to/lq --output results/restored --steps 4 \
  --save-indices --save-trajectory
```

`--input` 可以是单张图片或目录。输出保持目录结构。可用 `--checkpoint` 覆盖 Stage-2 权重路径，`--device cpu` 或 `--device cuda` 指定设备。

## 4. 数学与代码入口

- `cfm/geometry.py` 从原始冻结码本 C 计算 E = normalize(C - mean(C))。Stage-1 的原始欧氏量化及解码始终使用 C。
- `cfm/retrieval.py` 对完整 E 执行 FP32 分块内积最大值检索，分数精确一致时优先当前码，否则取最小索引。
- `cfm/path.py` 用随机 t 构造 P_t = (1-t)A+tB，检索硬码 Z_t，监督 B-Z_t。默认起点概率 0.25。
- `archs/cfm_arch.py` 使用独立初始化的 LQ 条件编码器和 DiT 预测 D 维剩余位移。网络输入为当前硬码、源硬码、LQ 图像特征和时间。
- `cfm/sampler.py` 维护连续位置 P，每轮计算预测终点 H=Z+U，再执行 P ← P+(H-P)/(S-j)，在全码本中重新检索。最终一步使用预测终点并完成硬查表。
- `models/cfm_model.py` 实现 BasicSR 模型注册、训练、测试和 checkpoint，Stage-1 全部参数保持冻结。
- `cfm/analysis.py` 与 `cfm/validation.py` 实现几何分析及逐轮评估。

已实现首版全图同步、解析路径单次网络前向训练、全码本硬检索以及连续位置记忆。实际 32K 码本是否存在有效中间落点，以及多步检索能否改善真实图像，需通过以上实验验证。
