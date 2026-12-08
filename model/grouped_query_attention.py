import torch
from torch import nn
from attention import scaled_dot_product_attention
from positional_encoding import RoPE
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    def __init__(self, d, num_heads, num_kv_heads):
        super().__init__()

        assert d % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.d = d
        self.d_head = d // num_heads
        self.num_kv_heads = num_kv_heads

        # RoPE assert
        assert self.d_head % 2 == 0

        self.num_heads = num_heads
        self.rope = RoPE()

        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, num_kv_heads * self.d_head, bias=False)
        self.W_v = nn.Linear(d, num_kv_heads * self.d_head, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)

    def forward(self, tensor):
        # tensor shape: (batch_size, seq_len, d)
        Q = self.W_q(tensor)
        K = self.W_k(tensor)
        V = self.W_v(tensor)

        B, T, d = tensor.shape

        Q = Q.reshape(B, T, self.num_heads, self.d_head)
        K = K.reshape(B, T, self.num_kv_heads, self.d_head)
        V = V.reshape(B, T, self.num_kv_heads, self.d_head)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        Q = self.rope(Q)
        K = self.rope(K)

        # Q shape (B, num_heads, T, d_head)
        # K V shape (B, num_kv_heads, T, d_head)

        K = K.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        V = V.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

        # K V shape (B, num_heads, T, d_head)

        # output.shape (B, num_heads, T, d_head)
        output = scaled_dot_product_attention(Q, K, V)
        output = output.transpose(1, 2)
        # output.shape (B, T, num_heads, d_head)

        output = output.reshape(B, T, self.num_heads * self.d_head)
        return self.W_o(output)
    

class OptimizedGroupQueryAttention(GroupedQueryAttention):
    def forward(self, tensor):
        # tensor shape: (B, T, d)
        B, T, d = tensor.shape

        Q = self.W_q(tensor)
        K = self.W_k(tensor)
        V = self.W_v(tensor)

        Q = Q.reshape(B, T, self.num_heads, self.d_head)
        K = K.reshape(B, T, self.num_kv_heads, self.d_head)
        V = V.reshape(B, T, self.num_kv_heads, self.d_head)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        Q = self.rope(Q)
        K = self.rope(K)

        # Q: (B, num_heads, T, d_head)
        # K, V: (B, num_kv_heads, T, d_head)

        output = F.scaled_dot_product_attention(
            Q, K, V,
            is_causal=True,
            enable_gqa=True
        )

        output = output.transpose(1, 2)
        output = output.reshape(B, T, self.d)

        return self.W_o(output)