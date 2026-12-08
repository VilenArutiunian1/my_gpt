import torch
from torch import nn

class RoPE(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x.shape (batch_size, num_heads, seq_len, d_head)
        d_head = x.shape[-1]
        seq_len = x.shape[-2]

        assert d_head % 2 == 0

        # a.shape (batch_size, num_heads, seq_len, d_head // 2)
        # b.shape (batch_size, num_heads, seq_len, d_head // 2)
        a, b = x.chunk(2, dim=-1)

        # freqs.shape (d_head // 2)
        # positions.shape (seq_len)
        freqs = 10000 ** (-torch.arange(0, d_head, 2, device=x.device).float() / d_head)
        positions = torch.arange(seq_len, device=x.device)

        angles = positions[:, None] * freqs[None, :]
        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)
        a_rotated = a * cos - b * sin 
        b_rotated = a * sin + b * cos

        return torch.cat([a_rotated, b_rotated], dim=-1)

