"""Policy/value network for *Take It Easy* (PyTorch).

Input is the 647-float observation produced by
:meth:`takeiteasy.game.GameState.observation`.  The network has two heads:

* ``policy`` -- logits over the 19 cells (masked at use time);
* ``value``  -- predicted final score, scaled to roughly ``[0, 1]``.

The observation already one-hot encodes the board, the 15 line masks, the bag
and the tile in hand, so a plain MLP is sufficient: there is no spatial
locality worth exploiting at 19 cells, and a small model keeps batched
inference fast enough for millions of self-play decisions per minute.
"""

from __future__ import annotations

import torch
from torch import nn

from ..board import N_CELLS
from ..game import GameState

__all__ = ["PolicyValueNet", "NET_OUTPUT_SCALE"]

#: Value head is trained on ``score / NET_OUTPUT_SCALE``.
NET_OUTPUT_SCALE = 307.0


class PolicyValueNet(nn.Module):
    """Shared trunk with separate policy and value heads."""

    def __init__(
        self,
        input_size: int | None = None,
        hidden: int = 256,
        depth: int = 3,
        policy_hidden: int = 128,
    ):
        super().__init__()
        self.input_size = int(input_size or GameState.observation_size())
        layers: list[nn.Module] = []
        last = self.input_size
        for _ in range(depth):
            layers += [nn.Linear(last, hidden), nn.LayerNorm(hidden), nn.GELU()]
            last = hidden
        self.trunk = nn.Sequential(*layers)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden, policy_hidden), nn.GELU(), nn.Linear(policy_hidden, N_CELLS)
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, policy_hidden), nn.GELU(), nn.Linear(policy_hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits, value)`` for a batch of observations."""
        features = self.trunk(x)
        logits = self.policy_head(features)
        value = torch.tanh(self.value_head(features)) * NET_OUTPUT_SCALE
        return logits, value.squeeze(-1)

    # ------------------------------------------------------------- helpers
    def masked_probabilities(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Policy probabilities restricted to legal cells ``(batch, 19)``."""
        logits, _ = self.forward(x)
        logits = logits.masked_fill(~mask, float("-inf"))
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        return self.forward(x)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
