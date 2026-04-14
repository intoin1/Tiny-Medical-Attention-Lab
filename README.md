# Self-Attention Mechanism

Self-Attention 机制的实现，用于学习 Transformer 的核心原理。

## 核心公式

$$Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$$

## 模块说明

- `modules/attention.py` - 多头注意力机制实现