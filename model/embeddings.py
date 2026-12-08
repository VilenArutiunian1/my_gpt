import torch
from torch import nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, x):
        return self.weight[x]