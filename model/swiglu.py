import torch
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.W_gate = nn.Linear(d, d_ff, bias=False)
        self.W_up = nn.Linear(d, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x):
        # x shape (B, T, d)

        return self.W_down(self.silu(self.W_gate(x)) * self.W_up(x)) 