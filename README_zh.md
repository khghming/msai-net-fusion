# MSAI-Net: Multi-Scale Attention Integrated Network

基于深度学习的 PAN-MS-HS 三模态集成融合网络

## 项目结构

```
code/
├── configs/
│   └── default.yaml          # 训练超参数、数据集路径
├── datasets/
│   ├── __init__.py
│   ├── synthetic.py          # 从 HS 原图合成 PAN/MS/LR-HS 三元组（Wald 协议）
│   └── cave_like.py          # CAVE / Pavia / Chikusei 数据加载
├── models/
│   ├── __init__.py
│   ├── modules.py            # ResBlock, CBAM, Multi-Scale Block, Transformer Block
│   ├── msai_net.py           # 本文主网络
│   └── baselines/
│       ├── __init__.py
│       ├── gsa.py            # 传统：Gram-Schmidt Adaptive
│       ├── mtf_glp.py        # 传统：MTF-GLP
│       ├── mgfei_simplified.py  # MGFEI-Net 简化复现
│       └── msst_simplified.py   # MSST-Net 简化复现
├── losses.py                 # L1 + SAM + SSIM 混合损失
├── metrics.py                # PSNR, SSIM, SAM, ERGAS, CC
├── train.py                  # 训练主脚本
├── evaluate.py               # 测试 + 指标输出
├── visualize.py              # 出图：对比 / 伪彩 / 误差图（给论文第 4 章用）
└── requirements.txt
```

## 快速开始

### 1. 环境

```bash
pip install -r requirements.txt
```

核心依赖：torch>=1.12、numpy、scipy、scikit-image、tqdm、pyyaml、matplotlib、h5py

### 2. 数据准备

**最小可用方案（推荐本科毕设）**：CAVE 数据集（32 波段，512×512，32 个场景）
- 下载：https://cave.cs.columbia.edu/old/databases/multispectral/
- 解压到 `data/CAVE/`
- 运行 `python datasets/synthetic.py --src data/CAVE --out data/CAVE_processed`
  自动按 Wald 协议生成 PAN / MS / LR-HS 三元组

**备选**：
- Pavia Centre / University（103 波段）
- Chikusei（128 波段）
- Houston 2018（48 波段）

### 3. 训练

```bash
python train.py --config configs/default.yaml
```

默认 500 epoch，单卡 RTX 3060 约 4 小时。

### 4. 测试

```bash
python evaluate.py --ckpt runs/msai_net/best.pth --dataset cave
```

输出 `results/metrics.csv`：PSNR / SSIM / SAM / ERGAS / CC。

### 5. 对比 + 消融

```bash
# 对比实验
bash scripts/run_baselines.sh

# 消融实验
python train.py --config configs/ablation_no_attention.yaml
python train.py --config configs/ablation_no_multiscale.yaml
python train.py --config configs/ablation_no_transformer.yaml
```

### 6. 可视化（论文用图）

```bash
python visualize.py --ckpt runs/msai_net/best.pth --out figures/
```

输出：
- `fig_cmp_rgb.png`  — 各方法 RGB 伪彩对比
- `fig_err_map.png`  — 像素级误差图
- `fig_spectrum.png` — 光谱曲线对比
- `fig_ablation.png` — 消融实验柱状图

---

## 网络架构（MSAI-Net）

```
输入:
  PAN:  H × W × 1        (HR 全色)
  MS:   H/r1 × W/r1 × Cms (MR 多光谱，r1=2)
  HS:   H/r2 × W/r2 × Chs (LR 高光谱，r2=4)

三支路编码器（Encoder）
  ├─ PAN_Encoder:  Conv(3×3,64) → ResBlock×2
  ├─ MS_Encoder:   Upsample → Conv → ResBlock×2
  └─ HS_Encoder:   Upsample → Conv → ResBlock×2
                              ↓
                        Concat (64×3=192)
                              ↓
                    1×1 Conv → 128 通道
                              ↓
           ┌──────────────────┼──────────────────┐
           ↓                  ↓                  ↓
    Multi-Scale Block   Transformer Block   Freq-Decomp Block
    (dilated 1,2,4)     (MHSA 8-head)       (Low/High split + CBAM)
           └──────────────────┼──────────────────┘
                              ↓
                        Concat → 1×1 Conv
                              ↓
                          Decoder
                  (Conv → ResBlock×2 → Conv)
                              ↓
                    输出: H × W × Chs (HR-HS)
```

核心模块对应开题报告要求：
- ✅ CNN / ResBlock / Encoder-Decoder → `modules.ResBlock`, `msai_net.Encoder/Decoder`
- ✅ Transformer → `modules.TransformerBlock`（MHSA + FFN）
- ✅ 多尺度 → `modules.MultiScaleBlock`（并行膨胀卷积）
- ✅ 高低频分解 → `modules.FreqDecompBlock`（平均池化做低频，残差做高频）
- ✅ CBAM → `modules.CBAM`
- ✅ Self-Attention → `modules.TransformerBlock` 内部

## 评估指标

| 指标 | 最优方向 | 说明 |
|---|---|---|
| PSNR | ↑ 越大 | 峰值信噪比（空间） |
| SSIM | ↑ 越大 | 结构相似性 |
| SAM | ↓ 越小 | 光谱角映射（光谱保真） |
| ERGAS | ↓ 越小 | 相对全局误差 |
| CC | ↑ 越大 | 跨波段相关系数 |
