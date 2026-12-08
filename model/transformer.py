import torch
from torch import nn
from grouped_query_attention import OptimizedGroupQueryAttention
from swiglu import SwiGLU
from rms_normalization import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, d, num_heads, num_kv_heads, d_ff):
        super().__init__()

        self.norm1 = RMSNorm(d)
        self.attention = OptimizedGroupQueryAttention(d, num_heads, num_kv_heads)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, d_ff)

    def forward(self, x):
        # Pre-Norm 
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
        