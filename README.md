# RELFG-Net: Relational Learning with Graph-Based Class Modeling for Fine-Grained Classification

Official PyTorch implementation of **RELFG-Net**, a relational learning framework that models class-level feature relations using a learnable graph neural network (GNN) to improve fine-grained visual recognition.

---

## 🚀 Overview

RELFG-Net enhances fine-grained classification by:

- Maintaining **online class feature centers**
- Modeling **inter-class relations** using cosine similarity
- Refining class relations using a **Graph Convolutional Network (GCN)**
- Supporting SnapMix / Mixup / CutMix training
- Providing balanced accuracy, F1-score, and confusion matrix evaluation

---

## 🧠 Method

Given feature representations extracted from backbone networks (ResNet / DenseNet), RELFG:

1. Maintains class centers.
2. Builds a cosine similarity graph.
3. Applies a GCN to refine class relationships.
4. Enforces relational consistency between samples and refined class graph.

---

## 📦 Installation

### 1️⃣ Clone repository

```bash
git clone https://github.com/YOUR_USERNAME/RELFG.git
cd RELFG
