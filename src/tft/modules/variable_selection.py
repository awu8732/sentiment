from torch import nn, Tensor

class VariableSelection(nn.Module):
    """Simple variable selection: attention-like weights over features per time step."""
    def __init__(self, in_features: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(in_features, d_model)
        self.selector = nn.Linear(in_features, in_features)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, L, F]
        logits = self.selector(x)  # [B, L, F]
        w = self.softmax(logits)
        xw = x * w
        return self.proj(xw)  # [B, L, D]