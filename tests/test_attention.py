"""
Attention 模块的单元测试
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from modules.attention import SelfAttention, MultiHeadAttention


def test_self_attention():
    """测试自注意力"""
    d_model = 512
    num_heads = 8
    batch_size = 2
    seq_len = 10

    model = SelfAttention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    output = model(x)
    assert output.shape == (batch_size, seq_len, d_model)
    print("SelfAttention 测试通过!")


def test_multi_head_attention():
    """测试多头注意力"""
    d_model = 256
    num_heads = 4
    batch_size = 2
    seq_len = 10

    model = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    output = model(x)
    assert output.shape == (batch_size, seq_len, d_model)
    print("MultiHeadAttention 测试通过!")


if __name__ == "__main__":
    test_self_attention()
    test_multi_head_attention()