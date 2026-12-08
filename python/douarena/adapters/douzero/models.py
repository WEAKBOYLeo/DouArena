"""DouZero models with 100% checkpoint compatibility + decomposed state/action forward."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class _BaseDouZeroLstmModel(nn.Module):
    def __init__(self, state_dim: int) -> None:
        super().__init__()
        self.state_dim = state_dim  # 319 (landlord) or 430 (farmer)
        self.action_dim = 54
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(state_dim + self.action_dim + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    def _mlp_tail(self, h1: torch.Tensor) -> torch.Tensor:
        x = F.relu(h1)
        x = F.relu(self.dense2(x))
        x = F.relu(self.dense3(x))
        x = F.relu(self.dense4(x))
        x = F.relu(self.dense5(x))
        return self.dense6(x)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Standard DouZero forward: z [N, 5, 162], x [N, state_dim + 54] -> values [N, 1]."""
        lstm_out, _ = self.lstm(z)
        lstm_last = lstm_out[:, -1, :]
        joint = torch.cat([lstm_last, x], dim=-1)
        return self._mlp_tail(self.dense1(joint))

    def forward_decomposed(
        self,
        z: torch.Tensor,
        x_no_action: torch.Tensor,
        act_54: torch.Tensor,
        sample_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates LSTM + state projection ONCE per state, broadcasts to L legal actions."""
        lstm_out, _ = self.lstm(z)
        lstm_last = lstm_out[:, -1, :]
        state_in = torch.cat([lstm_last, x_no_action], dim=-1)  # [B, 128 + state_dim]

        split = 128 + self.state_dim
        w_state = self.dense1.weight[:, :split]
        w_act = self.dense1.weight[:, split:]

        state_proj = F.linear(state_in, w_state, self.dense1.bias)  # [B, 512]
        act_proj = F.linear(act_54, w_act)  # [L, 512]
        h1 = state_proj.index_select(0, sample_idx) + act_proj
        return self._mlp_tail(h1).squeeze(-1)  # [L]


class LandlordLstmModel(_BaseDouZeroLstmModel):
    def __init__(self) -> None:
        super().__init__(state_dim=319)


class FarmerLstmModel(_BaseDouZeroLstmModel):
    def __init__(self) -> None:
        super().__init__(state_dim=430)
