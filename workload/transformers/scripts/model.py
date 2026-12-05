import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, max_len, dmodel):
        super().__init__()
        self.scale = math.sqrt(dmodel)
        positions = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dmodel, 2) * (-math.log(10000)/dmodel))
        penc = torch.zeros(1, max_len, dmodel)
        penc[0, :, 0::2] = torch.sin(positions*div)
        penc[0, :, 1::2] = torch.cos(positions*div)
        self.register_buffer('penc', penc)
    def forward(self, x):
        x = x + self.penc[:, :x.shape[1], :]
        return x/self.scale

class MultiHeadAttention(nn.Module):
    def __init__(self, dmodel, numheads, dropout):
        super().__init__()
        self.dropout = dropout
        self.numheads = numheads
        assert dmodel%numheads == 0, f"dmodel can't be divided between {numheads} heads"
        self.dhead = dmodel//numheads
        self.qkv_proj = nn.Linear(dmodel, dmodel*3)
        self.out_proj = nn.Linear(self.dhead*numheads, dmodel)

    def forward(self, x):
        query, key, value = torch.chunk(self.qkv_proj(x), 3, dim=-1)
        q = query.unflatten(-1, [self.numheads, self.dhead]).transpose(1,2)
        k = key.unflatten(-1, [self.numheads, self.dhead]).transpose(1,2)
        v = value.unflatten(-1, [self.numheads, self.dhead]).transpose(1,2)
        spda = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout, is_causal=True)
        spda = spda.flatten(-2)
        return self.out_proj(spda)

class FFN(nn.Module):
    def __init__(self, dmodel, dropout):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dmodel, 4*dmodel),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4*dmodel, dmodel),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        x = self.ffn(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, dmodel, numheads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dmodel)
        self.ln2 = nn.LayerNorm(dmodel)
        self.mha = MultiHeadAttention(dmodel, numheads, dropout)
        self.ffn = FFN(dmodel, dropout)
        
    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class Transformer(nn.Module):
    def __init__(self, dmodel, numheads, dropout, max_len, vocab_size, num_blocks):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dmodel)
        self.penc = PositionalEncoding(max_len, dmodel)
        self.out_head = nn.Linear(dmodel, vocab_size)
        self.blocks = nn.Sequential(*[TransformerBlock(dmodel, numheads, dropout) for _ in range(num_blocks)])

    def forward(self, x):
        x = self.emb(x)
        x = self.penc(x)
        x = self.blocks(x)
        x = self.out_head(x)
        return x