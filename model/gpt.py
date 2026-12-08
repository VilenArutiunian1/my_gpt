import torch
from torch import nn
from embeddings import TokenEmbedding
from transformer import TransformerBlock
from rms_normalization import RMSNorm

class GPT(nn.Module):
    def __init__(self, vocab_size, d, num_heads, num_kv_heads, d_ff, num_layers):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d)
        self.layers = nn.ModuleList([
            TransformerBlock(d, num_heads, num_kv_heads, d_ff)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        self.init_weights()


    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        std = 0.02 / (2 * len(self.layers))**0.5
        
        for layer in self.layers:
            nn.init.normal_(layer.attention.W_o.weight, mean=0.0, std=std)
            nn.init.normal_(layer.ffn.W_down.weight, mean=0.0, std=std)


    def forward(self, x):
        # x: (B, T)

        x = self.embedding(x)
        # x (B, T, d)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        x = self.lm_head(x)    

        # x (B, T, vocab_size)

        return x

    