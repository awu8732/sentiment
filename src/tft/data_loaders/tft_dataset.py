import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List

class TFTDataset(Dataset):
    def __init__(self,
                 df_seq: pd.DataFrame,
                 lookback: int,
                 horizons_steps: Dict[int, int],
                 feature_cols: List[str],
                 static_cols: List[str],
                 target_map: Dict[int, str],
                 index_map: Dict[int, int]):
        self.df = df_seq
        self.L = lookback
        self.horizons_steps = horizons_steps
        self.feature_cols = feature_cols
        self.static_cols = static_cols
        self.target_map = target_map
        self.index = list(index_map.values())
        self.symbols = self.df["symbol"].values
        self.timestamps = pd.to_datetime(self.df["timestamp"]).values

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        start_row = self.index[idx]
        end_row = start_row + self.L
        row = self.df.iloc[start_row:end_row]
        x = torch.from_numpy(row[self.feature_cols].values).float()  # [L, F]
        # static features, as known at the prediction time (the last row)
        static_vals = torch.from_numpy(row[self.static_cols].iloc[-1].values.astype(np.float32)) if self.static_cols else torch.zeros(0)
        # targets at the END anchor
        y = []
        for d, tgt_col in self.target_map.items():
            y.append(torch.tensor(self.df.iloc[end_row - 1][tgt_col], dtype=torch.float32))
        y = torch.stack(y)  # [H]
        return x, static_vals, y
    