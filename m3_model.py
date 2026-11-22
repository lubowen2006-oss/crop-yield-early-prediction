# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
M3  PhenoYieldNet-Lite：双分支（时序 + 静态）产量预测模型
-----------------------------------------------------------
时序分支  Conv-Attention 混合编码器（局部感受野 + 全局依赖）+ mask-aware 池化
静态分支  MLP (62 -> 128 -> 128)
融合      concat -> MLP head -> 单值输出

关键设计
  * 缺失处理：NaN 不置零语义，而是 value*mask 输入 + mask 通道 + 池化时按 mask 归一
  * 早期窗口：T 截断时把后续周 mask 置 0，模型无需重训即可评估第 N 周预测能力
  * 目标变换：Split-T 用 log(y/ref) 去趋势；Split-S 用 log(y/1000)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """TCN 残差块：两层膨胀卷积 + LayerNorm + GELU"""

    def __init__(self, ch, dilation, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.LayerNorm(ch)
        self.norm2 = nn.LayerNorm(ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):                      # x: (B, C, T)
        h = self.conv1(x)
        h = self.act(self.norm1(h.transpose(1, 2)).transpose(1, 2))
        h = self.drop(h)
        h = self.conv2(h)
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        return self.act(x + h)


class MaskedAttnPool(nn.Module):
    """mask-aware 池化：只在有效周上做 attention 加权，附带回退到 masked mean"""

    def __init__(self, ch):
        super().__init__()
        self.score = nn.Linear(ch, 1)

    def forward(self, h, valid):                # h:(B,T,C) valid:(B,T) bool
        s = self.score(h).squeeze(-1)           # (B,T)
        s = s.masked_fill(~valid, -1e4)
        w = torch.softmax(s, dim=1)             # (B,T)
        attn = (w.unsqueeze(-1) * h).sum(1)

        m = valid.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = h.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values
        return torch.cat([attn, mean, mx], dim=-1), w


class TSEncoder(nn.Module):
    """时序分支：Conv stem -> 膨胀残差卷积 -> 单层 self-attention -> mask 池化"""

    def __init__(self, n_var, ch=128, dropout=0.1, n_heads=4):
        super().__init__()
        self.in_proj = nn.Conv1d(2 * n_var, ch, 1)      # 2V = value + mask
        self.blocks = nn.ModuleList([ResBlock(ch, d, dropout) for d in (1, 2, 4)])
        self.attn = nn.TransformerEncoderLayer(
            d_model=ch, nhead=n_heads, dim_feedforward=4 * ch,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.pool = MaskedAttnPool(ch)
        self.out_dim = 3 * ch

    def forward(self, x_ts, m_ts):
        B, T, V = x_ts.shape
        valid = m_ts.sum(-1) > 0                        # (B,T) 该周至少一个变量有效
        # 全缺周的保护：至少保留一周，避免 attention 全 -1e4
        all_bad = ~valid.any(dim=1)
        if all_bad.any():
            valid = valid.clone()
            valid[all_bad, -1] = True
            m_ts = m_ts.clone()
            m_ts[all_bad, -1] = 1.0

        x = torch.cat([x_ts * m_ts, m_ts], dim=-1)      # (B,T,2V)
        h = self.in_proj(x.transpose(1, 2))             # (B,C,T)
        for blk in self.blocks:
            h = blk(h)
        h = h.transpose(1, 2)                           # (B,T,C)
        h = self.attn(h, src_key_padding_mask=~valid)
        pooled, attn_w = self.pool(h, valid)
        return pooled, attn_w


class StaticEncoder(nn.Module):
    def __init__(self, n_st, ch=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_st, ch), nn.LayerNorm(ch), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ch, ch), nn.LayerNorm(ch), nn.GELU())
        self.out_dim = ch

    def forward(self, x):
        return self.net(x)


class PhenoYieldNetLite(nn.Module):
    def __init__(self, n_var, n_static, ch=128, dropout=0.1):
        super().__init__()
        self.ts = TSEncoder(n_var, ch, dropout)
        self.st = StaticEncoder(n_static, ch, dropout)
        d = self.ts.out_dim + self.st.out_dim
        self.head = nn.Sequential(
            nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1))

    def forward(self, x_ts, m_ts, x_st):
        a, attn_w = self.ts(x_ts, m_ts)
        b = self.st(x_st)
        return self.head(torch.cat([a, b], dim=-1)).squeeze(-1), attn_w


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
