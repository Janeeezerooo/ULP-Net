# ULP-Net: A Deep Learning Approach for Detecting Unbounded Linear Programming Problems

Official PyTorch implementation, 4-regime synthetic LP generator, multi-scale benchmarks ($10 \times 10$ to $2000 \times 2000$), and 10M-instance ablation suites for **ULP-Net**.

## Overview
**ULP-Net** (151,041 parameters) detects feasible, unbounded Linear Programming (LP) instances and identifies the specific decision variables driving the recession direction in a single forward pass.

### Key Components
- **Infinity-Norm Scaling & Canonical L2-Norm Sorting:** Normalizes rows and objective vectors into $[-1, 1]$ and enforces canonical row/column ordering.
- **Resolution-Independent Axial Feature Extraction:** $1 \times 1$ convolutions ($k=32$) with row-wise ($\text{Mean}_W$) and column-wise ($\text{Mean}_H$) mean pooling.
- **Cross-Variable Interaction & ColPool Head:** Two $3 \times 3$ ConvBlocks with `LeakyReLU(0.01)` followed by column-preserving adaptive pooling (`ColPool`) and per-variable $1 \times 1$ classification.

## Requirements
pip install torch numpy scipy highspy

## Repository Structure
- `crc/train_ulpnet.py` -- 4-regime synthetic LP generator, preprocessing pipeline, ULP-Net model definition, and mixed-precision training loop.
- `benchmarks/` -- Multi-scale benchmarks ($10 \times 10$, $100 \times 100$, $1000 \times 1000$) against `HiGHS-DS`, `HiGHS-IPM`, MLP, 2D-CNN, and Bipartite GNN.
- `ablations/` -- 10-million-instance component-level ablation studies (pooling strategies, activation functions, canonical L2 sorting, and depth/head comparisons).
