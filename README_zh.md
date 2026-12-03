# IMMPOI: 面向 POI 推荐的兴趣感知多模态自适应融合框架

[![IEEE TMM 2026](https://img.shields.io/badge/IEEE%20TMM-2026-blue.svg)](https://doi.org/10.1109/TMM.2026.3651120)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | 简体中文

本仓库为 IEEE Transactions on Multimedia 2026 论文的 PyTorch 实现：

> **IMMPOI: An Interest-Aware Multimodal Adaptive Fusion Framework for POI Recommendations**  
> Zunlong Liu, Yang Xu\*, Lei Zhu, Jingwei Ma, and Jingjing Li  
> *IEEE Transactions on Multimedia (TMM)*, Vol. 28, pp. 3256–3269, 2026.  
> DOI: [10.1109/TMM.2026.3651120](https://doi.org/10.1109/TMM.2026.3651120)

---

## 框架简介

**IMMPOI** 针对多模态下一跳 POI 推荐中的**多模态噪声干扰**与**不同模态对用户决策影响差异**两大挑战，设计了三大核心模块：

1. **兴趣导向净化器（Interest-Oriented Purifier，`immpoi/models/purifier.py`）**：将 CLIP 提取的图像和文本特征映射到统一语义空间，并以 POI 交互 ID 嵌入为兴趣引导进行门控去噪，过滤与用户偏好无关的模态噪声。
2. **解耦多模态图编码器（Disentangled Multimodal Graph Encoder，`immpoi/models/graph_encoder.py`）**：构建四类图结构，并结合目标交叉注意力与图代理自监督对比学习提取细粒度解耦表征：
   - **User-POI 图**：基于 BERT 提取的评论语义偏好分数加权构建二部图 GCN，学习偏好感知行为表征 $\bar{E}_{id}$；
   - **POI-POI 图（图像 / 文本）**：基于余弦相似度 Top-$K$ 稀疏化的单模态相似图 GCN 与多模态对比损失 $\mathcal{L}_{MC}$；
   - **地理图（Geo Graph，$\Delta d = 1\text{ km}$）**：引入距离核函数 $z(d_{ij}) = e^{-d_{ij}^2}$ 的空间 GNN 与地理对比损失 $\mathcal{L}_{GC}$；
   - **序列图（Seq Graph）**：在用户签到轨迹有向图上运行门控图神经网络（GGNN）并计算序列对比损失 $\mathcal{L}_{SC}$。
3. **兴趣感知多模态自适应融合器（Interest-Aware Multimodal Fuser，`immpoi/models/fuser.py`）**：将模态共享特征 $E_s$ 与模态专属特征 $\bar{E}_n$ 分离，按用户兴趣门控 $f_n$ 自适应融合多模态内容与地理/序列上下文特征，并通过多模态行为对比损失 $\mathcal{L}_{BC}$ 实现自监督对齐。

联合优化目标（Eq. 47）：
$$\mathcal{L} = \mathcal{L}_{BPR} + \lambda \mathcal{L}_{BC} + \gamma \mathcal{L}_{MC} + (1 - \gamma)(\mathcal{L}_{GC} + \mathcal{L}_{SC})$$

---

## 环境安装

```bash
git clone https://github.com/lzlzys/IMMPOI.git
cd IMMPOI

conda create -n immpoi python=3.10 -y
conda activate immpoi
pip install -r requirements.txt
```

---

## 快速上手（合成演示数据）

无需提前下载原始大数据集，使用内置脚本生成带经纬度坐标和多模态特征的演示数据即可一键跑通：

```bash
# 1. 生成轻量级演示数据集
python scripts/generate_demo_data.py --output_dir data/demo

# 2. 训练模型并在测试集上评估 HR@5/10/20 与 NDCG@5/10/20
python scripts/train.py --config configs/demo.yaml

# 3. 加载训练权重执行 Top-5 下一跳 POI 推荐推理
python scripts/predict.py \
    --checkpoint checkpoints/demo/immpoi_best.pt \
    --data_dir data/demo \
    --num_examples 5 \
    --top_k 5
```

---

## 在真实数据集上运行

原始数据来源：
- **Foursquare-NYC / Foursquare-TKY**：[Foursquare Check-in Dataset](https://sites.google.com/site/yangdingqi/home/foursquare-dataset)
- **Yelp-PHI / Yelp-NO**：[Yelp Open Dataset](https://www.yelp.com/dataset)

```bash
# 预处理 Foursquare-NYC（10-core 过滤 + 8:1:1 划分 + CLIP/BERT 特征提取）
python scripts/preprocess_data.py \
    --platform foursquare \
    --checkin_path raw_data/dataset_TSMC2014_NYC.txt \
    --poi_image_dir raw_data/nyc_images \
    --output_dir data/nyc \
    --k_core 10 \
    --use_pretrained_encoders

# 预处理 Yelp-PHI
python scripts/preprocess_data.py \
    --platform yelp \
    --review_path raw_data/yelp_academic_dataset_review.json \
    --business_path raw_data/yelp_academic_dataset_business.json \
    --city "Philadelphia" \
    --poi_image_dir raw_data/phi_images \
    --output_dir data/phi \
    --k_core 10 \
    --use_pretrained_encoders

# 训练与评估（论文最优超参已写入对应 YAML）
python scripts/train.py --config configs/nyc.yaml
python scripts/train.py --config configs/tky.yaml
python scripts/train.py --config configs/phi.yaml
python scripts/train.py --config configs/no.yaml
```

---

## 论文引用

如果本代码对您的研究有所帮助，欢迎引用我们的论文：

```bibtex
@article{liu2026immpoi,
  author    = {Zunlong Liu and Yang Xu and Lei Zhu and Jingwei Ma and Jingjing Li},
  title     = {IMMPOI: An Interest-Aware Multimodal Adaptive Fusion Framework for POI Recommendations},
  journal   = {IEEE Transactions on Multimedia},
  volume    = {28},
  pages     = {3256--3269},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/TMM.2026.3651120}
}
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
