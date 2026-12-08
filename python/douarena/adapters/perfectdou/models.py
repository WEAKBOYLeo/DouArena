"""PerfectDou Actor & Omniscient Critic models with decomposed state/action projection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IMP_INPUT_DIM = 1676
EXTRA_INPUT_DIM = 362
LSTM_STEPS = 10
LSTM_INPUT_DIM = 540
ACTION_INPUT_DIM = 186


@dataclass
class PerfectDouModelConfig:
    hidden: int = 256
    lstm_hidden: int = 128


class PerfectDouActor(nn.Module):
    def __init__(self, cfg: PerfectDouModelConfig | None = None) -> None:
        super().__init__()
        self.config = cfg or PerfectDouModelConfig()
        self.lstm = nn.LSTM(LSTM_INPUT_DIM, self.config.lstm_hidden, batch_first=True)
        node_dim = IMP_INPUT_DIM + self.config.lstm_hidden
        joint_dim = node_dim + ACTION_INPUT_DIM

        self.l1 = nn.Linear(joint_dim, self.config.hidden)
        self.l2 = nn.Linear(self.config.hidden, self.config.hidden)
        self.l3 = nn.Linear(self.config.hidden, self.config.hidden)
        self.l4 = nn.Linear(self.config.hidden, self.config.hidden * 2)
        self.head = nn.Linear(self.config.hidden * 2, 1)

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_decomposed(
        self,
        x_imp: torch.Tensor,
        seq: torch.Tensor,
        act_feat: torch.Tensor,
        sample_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates LSTM + node projection ONCE per state, broadcasts to L legal actions."""
        _, (h_n, _) = self.lstm(seq)
        h_last = h_n.squeeze(0)  # [B, lstm_hidden]
        node = torch.cat([x_imp, h_last], dim=1)  # [B, node_dim]

        node_dim = IMP_INPUT_DIM + self.config.lstm_hidden
        w_node = self.l1.weight[:, :node_dim]
        w_act = self.l1.weight[:, node_dim:]

        node_proj = F.linear(node, w_node, self.l1.bias)  # [B, hidden]
        act_proj = F.linear(act_feat, w_act)               # [L, hidden]
        f1 = F.relu(node_proj.index_select(0, sample_idx) + act_proj)
        f2 = F.relu(self.l2(f1))
        f3 = F.relu(self.l3(f2))
        f4 = F.relu(self.l4(f3))
        return self.head(f4).squeeze(-1)  # [L]

    def forward_naive(
        self,
        x_imp: torch.Tensor,
        seq: torch.Tensor,
        act_feat: torch.Tensor,
        sample_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Un-decomposed reference forward used in numerical parity verification."""
        _, (h_n, _) = self.lstm(seq)
        h_last = h_n.squeeze(0)
        node = torch.cat([x_imp, h_last], dim=1)
        joint = torch.cat([node.index_select(0, sample_idx), act_feat], dim=1)
        f1 = F.relu(self.l1(joint))
        f2 = F.relu(self.l2(f1))
        f3 = F.relu(self.l3(f2))
        f4 = F.relu(self.l4(f3))
        return self.head(f4).squeeze(-1)


class PerfectDouCritic(nn.Module):
    def __init__(self, cfg: PerfectDouModelConfig | None = None) -> None:
        super().__init__()
        self.config = cfg or PerfectDouModelConfig()
        self.lstm = nn.LSTM(LSTM_INPUT_DIM, self.config.lstm_hidden, batch_first=True)
        all_dim = IMP_INPUT_DIM + self.config.lstm_hidden + EXTRA_INPUT_DIM

        self.c1 = nn.Linear(all_dim, self.config.hidden)
        self.c2 = nn.Linear(self.config.hidden, self.config.hidden)
        self.c3 = nn.Linear(self.config.hidden, self.config.hidden)
        self.c4 = nn.Linear(self.config.hidden, self.config.hidden)
        self.out = nn.Linear(self.config.hidden, 1)

        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, x_imp: torch.Tensor, seq: torch.Tensor, extra: torch.Tensor
    ) -> torch.Tensor:
        _, (h_n, _) = self.lstm(seq)
        h_last = h_n.squeeze(0)
        all_in = torch.cat([x_imp, h_last, extra], dim=1)
        q1 = F.relu(self.c1(all_in))
        q2 = F.relu(self.c2(q1))
        q3 = F.relu(self.c3(q2))
        q4 = F.relu(self.c4(q3))
        return self.out(q4)
