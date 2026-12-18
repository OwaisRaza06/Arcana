import math
from typing import Any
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
    def forward(self, x, current_pos):
        end_pos = current_pos + x.shape[1]
        x = x + self.penc[:, current_pos:end_pos, :]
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
        self.register_buffer('k_cache', None)
        self.register_buffer('v_cache', None)

    def forward(self, x, use_cache=True):
        query, key, value = torch.chunk(self.qkv_proj(x), 3, dim=-1)
        q = query.unflatten(-1, [self.numheads, self.dhead]).transpose(1,2)
        k = key.unflatten(-1, [self.numheads, self.dhead]).transpose(1,2)
        v = value.unflatten(-1, [self.numheads, self.dhead]).transpose(1,2)
        
        if use_cache:
            if self.k_cache == None and self.v_cache == None:
                self.k_cache = k
                self.v_cache = v
            else:
                self.k_cache = torch.concat([self.k_cache, k], dim=2)
                self.v_cache = torch.concat([self.v_cache, v], dim=2)
                k, v = self.k_cache, self.v_cache

        # For decoding a single token no causal mask is needed because there are not future tokens and cache also contains previous tokens 
        spda = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout, is_causal=False if use_cache else True)
        spda = spda.transpose(1,2).flatten(-2)
        return self.out_proj(spda)

    def reset_cache(self):
        self.k_cache, self.v_cache = None, None

class GroupQueryAttention(nn.Module):
    def __init__(self, dmodel, numheads, g):
        super().__init__()
        self.g = g
        self.dmodel = dmodel
        self.numheads = numheads
        assert dmodel%numheads == 0, f"dmodel {dmodel} can't be divided into {numheads} heads"
        assert numheads%g == 0, f"can't divide {numheads} into {g} groups"
        self.dhead = dmodel//numheads
        self.wq = nn.Linear(dmodel, dmodel)
        self.wk = nn.Linear(dmodel, self.dhead*g)
        self.wv = nn.Linear(dmodel, self.dhead*g)
        self.register_buffer('k_cache', None, persistent=False)
        self.register_buffer('v_cache', None, persistent=False)

    def forward(self, x, use_cache):
        B, T, C = x.shape
        q = self.wq(x).unflatten(-1, [self.numheads, self.dhead]).transpose(1, 2).unflatten(1, [self.g, -1])   # (B, T, nh, dh)->transpose->(B, nh, T, dh)
        k = self.wk(x).unflatten(-1, [self.g, self.dhead]).permute(0, 2, 3, 1).unflatten(1, [self.g, -1])  # (B, T, g, dh)->transpose->(B, g, dh, T)
        v = self.wv(x).unflatten(-1, [self.g, self.dhead]).transpose(1, 2).unflatten(1, [self.g, -1])  # (B, T, g, dh)->transpose->(B, g, T, dh)
        
        if use_cache:
            if self.k_cache == None and self.v_cache == None:
                self.k_cache = k
                self.v_cache = v
            else:
                self.k_cache = torch.concat([self.k_cache, k], dim=4)
                self.v_cache = torch.concat([self.v_cache, v], dim=3)
                k, v = self.k_cache, self.v_cache
        
        qk = q@k
        tril = torch.tril(torch.ones(T, T, device=qk.device))
        self.register_buffer('tril', tril, persistent=False)
        if not use_cache:
            qk = qk.masked_fill(self.tril == 0, float('-inf')) * q.shape[-1]**-0.5
        qk = F.softmax(qk, dim=-1)  
        qkv = qk@v
        qkv = qkv.flatten(1,2).transpose(1, 2).flatten(-2, -1)
        return qkv

    def reset_cache(self):
        self.k_cache, self.v_cache = None, None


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

class TransformerBlockWithMHA(nn.Module):
    def __init__(self, dmodel, numheads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dmodel)
        self.ln2 = nn.LayerNorm(dmodel)
        self.mha = MultiHeadAttention(dmodel, numheads, dropout)
        self.ffn = FFN(dmodel, dropout)
        
    def forward(self, x, use_cache):
        x = x + self.mha(self.ln1(x), use_cache)
        x = x + self.ffn(self.ln2(x))
        return x

class TransformerBlockWithGQA(nn.Module):
    def __init__(self, dmodel, numheads, dropout, g):
        super().__init__()
        self.ln1 = nn.LayerNorm(dmodel)
        self.ln2 = nn.LayerNorm(dmodel)
        self.gqa = GroupQueryAttention(dmodel, numheads, g)
        self.ffn = FFN(dmodel, dropout)
        
    def forward(self, x, use_cache):
        x = x + self.gqa(self.ln1(x), use_cache)
        x = x + self.ffn(self.ln2(x))
        return x

class TransformerMHA(nn.Module):
    def __init__(self, dmodel, numheads, dropout, max_len, vocab_size, num_blocks):
        super().__init__()
        self.max_len = max_len
        self._is_pruning = False
        self.emb = nn.Embedding(vocab_size, dmodel)
        self.penc = PositionalEncoding(max_len, dmodel)
        self.out_head = nn.Linear(dmodel, vocab_size)
        self.blocks = CustomSequential(*[TransformerBlockWithMHA(dmodel, numheads, dropout) for _ in range(num_blocks)])

    def forward(self, x, use_cache, current_pos=0):
        x = self.emb(x)
        x = self.penc(x, current_pos)
        x = self.blocks(x, use_cache)
        x = self.out_head(x)
        return x

    def reset_kv_cache(self):
        for block in self.blocks:
            block.mha.reset_cache()
        print('Cache Reset')

    @torch.inference_mode()
    def prune_cache(self, active_window, stride=64):
        assert stride < self.max_len, print(f"stride should be less than context length, {stride}")
        keep_window = self.max_len - stride
        _ = self(active_window[:, -keep_window:], use_cache=True)
        print('cache prunned and re-prefilled')
        return keep_window            

class TransformerGQA(nn.Module):
    def __init__(self, dmodel, numheads, dropout, max_len, vocab_size, num_blocks, g):
        super().__init__()
        self.max_len = max_len
        self.emb = nn.Embedding(vocab_size, dmodel)
        self.penc = PositionalEncoding(max_len, dmodel)
        self.out_head = nn.Linear(dmodel, vocab_size)
        self.blocks = CustomSequential(*[TransformerBlockWithGQA(dmodel, numheads, dropout, g) for _ in range(num_blocks)])

    def forward(self, x, use_cache, current_pos=0):
        x = self.emb(x)
        x = self.penc(x, current_pos)
        x = self.blocks(x, use_cache)
        x = self.out_head(x)
        return x

    def reset_kv_cache(self):
        for block in self.blocks:
            block.gqa.reset_cache()
        print('Cache Reset')

    @torch.inference_mode()
    def prune_cache(self, active_window, stride=64):
        assert stride < self.max_len, print(f"stride should be less than context length, {stride}")
        keep_window = self.max_len - stride
        _ = self(active_window[:, -keep_window:], use_cache=True)
        print('cache prunned and re-prefilled')
        return keep_window  

class CustomSequential(nn.Sequential):
    def forward(self, x, shared_param):
        for module in self:
            x = module(x, shared_param)
        return x