# 条件 EDM 上的 UniPC 免训练采样加速复现

本项目在 CIFAR-10 类条件 [EDM](https://github.com/NVlabs/edm)（`edm-cifar10-32x32-cond-vp.pkl`）上复现 [UniPC](https://github.com/wl-zhao/UniPC) 多步预测-校正（Predictor-Corrector, `bh1`）采样器，并在相同预训练权重、随机种子、类别抽样和像素转换条件下，系统比较了 Heun 与 UniPC 在不同 NFE 预算下的生成质量（FID）与采样速度。

完整实验报告见 [report/UniPC.pdf](report/UniPC.pdf)（可编辑版本为 [report/UniPC.docx](report/UniPC.docx)），实验设计说明见 [docs/PLAN.md](docs/PLAN.md)。

---

## 核心实验结果

每组配置生成 50,000 张 32×32 RGB 图像（种子 `0–49999`），使用官方 `edm/fid.py` 与 `cifar10-32x32.npz` 评测。实验在单卡 RTX 4080 SUPER vGPU（PyTorch 2.7.0+cu128，网络主体 FP16、采样状态 FP64、batch=128）上完成。

| 配置 | 方法 | 阶数 | 校正器 | NFE | FID ↓ | 采样耗时 (ms/张) ↓ | 吞吐 (张/秒) ↑ | 相对 H35 加速 | 整组生成 (分) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H09** | Heun | 2 | yes | 9 | 35.6120 | 7.58 | 131.9 | 3.89× | 6.81 |
| **U09** | UniPC | 2 | yes | 9 | 9.5355 | 7.47 | 133.9 | 3.95× | 6.66 |
| **H15** | Heun | 2 | yes | 15 | 4.3207 | 12.64 | 79.1 | 2.33× | 10.95 |
| **U15** | UniPC | 2 | yes | 15 | 2.9286 | 12.44 | 80.4 | 2.37× | 10.79 |
| **P15** | UniP | 2 | no | 15 | 3.3822 | 12.45 | 80.3 | 2.37× | 10.80 |
| **A15** | UniPC | 3 | yes | 15 | 3.4641 | 12.44 | 80.4 | 2.37× | 10.79 |
| **H21** | Heun | 2 | yes | 21 | 2.2259 | 17.67 | 56.6 | 1.67× | 15.15 |
| **U21** | **UniPC** | **2** | **yes** | **21** | **2.0022** | **17.44** | **57.3** | **1.69×** | **14.97** |
| **H35** | Heun (基线) | 2 | yes | 35 | 1.8477 | 29.48 | 33.9 | 1.00× | 24.99 |
| **U35** | UniPC | 2 | yes | 35 | 1.8982 | 29.03 | 34.4 | 1.02× | 24.61 |

- **质量-速度权衡**：以默认 18 步 Heun（H35, FID 1.848）为基线，二阶 UniPC-21 将 NFE 从 35 降至 21，采样速度提升 **1.69×**（29.48 → 17.44 ms/张），FID 为 2.002（+0.155，位于预设 +0.20 工程容差内）。
- **消融实验（15 NFE）**：关闭校正器（P15）导致 FID 从 2.929 升至 3.382，三阶（A15）升至 3.464，而三者耗时几乎一致（12.44–12.45 ms/张）。
- **异常保护**：Heun-9 在 FP16 下有 17 张样本（0.034%）出现非有限值，已按原种子以 FP32 重算并计入耗时，种子记录见 [data/retry.csv](data/retry.csv)。

![NFE 与采样耗时-FID 权衡曲线](figures/tradeoff.png)

![种子 0-7 配对采样对比](figures/samples0.png)

---

## 目录结构

```text
.
├── code/                  # 核心实现与上游依赖快照
│   ├── sampler.py         # EDM 数据预测坐标下的 UniPC bh1 适配器
│   ├── runner.py          # 模型加载、随机种子与采样调用封装
│   ├── experiment.py      # 批量生成、显存保护、FP32 异常重算与计时
│   ├── evaluate.py        # 官方 FID 评测封装
│   ├── reproduce.py       # 10 组完整串行复现脚本
│   ├── verify.py          # CPU 确定性逐步轨迹对齐测试（对比上游 UniPC）
│   ├── fetch.py           # 下载官方预训练权重、参考统计量与 Inception 模型
│   ├── matrix.csv         # 10 组实验配置表
│   ├── edm/               # NVlabs/edm (commit 008a4e53)
│   └── UniPC/             # wl-zhao/UniPC uni_pc.py & LICENSE (commit cf9de85b)
├── data/                  # 原始实验数据（未舍入结果、逐批计时日志、FID 文件与核验记录）
├── figures/               # 报告图表（tradeoff.png, samples0.png, samples8.png）
├── samples/               # 10 组配置在种子 0–15 下的配对 PNG 样图
├── report/                # 实验报告（UniPC.pdf / UniPC.docx）
├── docs/                  # 预注册实验计划（PLAN.md）
├── audit.py               # 无 GPU 结果审计脚本（重算计时中位数与 FID 核对）
├── plot.py                # 论文图表与配对样图网格重绘脚本
├── SHA256.txt             # 官方预训练权重与统计量 SHA-256 校验值
└── requirements.txt       # Python 依赖列表
```

---

## 快速开始

### 1. 无需 GPU：核验结果与重绘图表

```bash
# 重算 10 组计时中位数并核对 data/*.fid 与 data/results.csv
python audit.py

# 若本地保存了 10 组 50,000 张全量 ZIP，可同时校验文件名与 CRC：
# python audit.py /path/to/archives

# 重新绘制 figures/tradeoff.png、samples0.png 和 samples8.png
python plot.py
```

### 2. 环境安装与 CPU 正确性验证

建议 Linux 单卡 NVIDIA GPU 环境（实验使用 Python 3.12、PyTorch 2.7.0+cu128、SciPy 1.15.3）。先安装与 CUDA 匹配的 PyTorch，再安装依赖：

```bash
python -m pip install -r requirements.txt
cd code
python verify.py
```

`verify.py` 会在 CPU 上用确定性测试网络将 `sampler.py` 的每一步更新轨迹与上游 `UniPC/uni_pc.py` 逐步比对（误差 `< 1e-10`）。

### 3. 下载官方权重并复现实验

预训练权重与参考统计量未打包进仓库，可由官方链接自动拉取（哈希校验见 [SHA256.txt](SHA256.txt)）：

```bash
cd code
python fetch.py

# 试跑（1,000 张，种子 61000–61999）
python experiment.py U21 --pilot

# 单组正式生成（50,000 张，种子 0–49999）与官方 FID 评测
python experiment.py U21
python evaluate.py U21

# 或串行完整复现全部 10 组（需至少 6 GB 可用磁盘空间）
python reproduce.py
```

> 运行说明：脚本默认将单进程 PyTorch 显存分配上限设为 3072 MiB，并在批次边界做显存余量检查；在 `code/` 目录创建空文件 `STOP` 可在下一次检查点安全退出。不同硬件和精度下的数值及耗时可能存在差异。

---

## 代码来源与许可

- 本项目原创代码（`code/sampler.py`、`runner.py`、`experiment.py`、`evaluate.py`、`verify.py`、`fetch.py`、`reproduce.py`、`audit.py`、`plot.py`）采用 [MIT License](LICENSE) 开源。
- `code/edm/` 来自 [NVlabs/edm](https://github.com/NVlabs/edm)（commit `008a4e5316c8e3bfe61a62f874bddba254295afb`），保留其原始许可 `code/edm/LICENSE.txt`。
- `code/UniPC/uni_pc.py` 来自 [wl-zhao/UniPC](https://github.com/wl-zhao/UniPC)（commit `cf9de85bf2ed68137e6fba5f165f451677b174c4`），保留其原始许可 `code/UniPC/LICENSE`。

### 参考文献

1. Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. *Elucidating the Design Space of Diffusion-Based Generative Models*. NeurIPS 2022. [arXiv:2206.00364](https://arxiv.org/abs/2206.00364)
2. Wenliang Zhao, Lujia Bai, Yongming Rao, Jie Zhou, and Jiwen Lu. *UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models*. NeurIPS 2023. [arXiv:2302.04867](https://arxiv.org/abs/2302.04867)
