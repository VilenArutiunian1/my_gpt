import torch
from torch import nn

def scaled_dot_product_attention(Q, K, V):
    mask = torch.ones(Q.shape[-2], Q.shape[-2], dtype=torch.bool, device=Q.device)
    mask = torch.triu(mask, diagonal=1)
    scores = (Q @ K.transpose(-2, -1)) / (Q.shape[-1] ** 0.5) 
    scores = scores.masked_fill(mask, float('-inf'))
    attention = torch.softmax(scores, dim=-1)
    output = attention @ V
    return output

class SelfAttention(nn.Module):
    def __init__(self, d, d_head):
        super().__init__()
        self.W_q = nn.Linear(d, d_head, bias=False)
        self.W_k = nn.Linear(d, d_head, bias=False)
        self.W_v = nn.Linear(d, d_head, bias=False)

    def forward(self, tensor):
        # tensor shape (batch_size, seq_len, d)
        Q = self.W_q(tensor)
        K = self.W_k(tensor)
        V = self.W_v(tensor)

        return scaled_dot_product_attention(Q, K, V)

