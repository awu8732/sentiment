import torch
from torch import nn, Tensor
from typing import Dict, List, Optional

class GatedResidualNetwork(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        out_dim = out_dim or in_dim
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.elu = nn.ELU()
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.GLU(dim=-1)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.layernorm = nn.LayerNorm(out_dim)

    def forward(self, x: Tensor) -> Tensor:
        y = self.lin2(self.elu(self.lin1(x)))
        y = self.dropout(torch.cat([y, y], dim=-1))  # GLU expects 2x channel
        y = self.gate(y)
        y = self.layernorm(y + self.skip(x))
        return y