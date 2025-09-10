from torch import nn, Tensor, triu, ones, device

class TemporalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * d_model, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, L, D]
        B, L, _ = x.shape
        # build causal mask?
        mask = self._generate_causal_mask(L, x.device)

        attn_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x
    
    def _generate_causal_mask(self, L: int, device: device) -> Tensor:
        # Create [L, L] mask where mask[i, j] = -inf if j > i (future positions)
        mask = triu(ones(L, L, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask