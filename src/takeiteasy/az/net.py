"""Policy/value network for *Take It Easy* (PyTorch).

Input is the 647-float observation produced by
:meth:`takeiteasy.game.GameState.observation`.  The network has two heads:

* ``policy`` -- logits over the 19 cells (masked at use time);
* ``value``  -- final score, exposed as a scalar mean and, optionally, as a set
  of **quantiles** of the score distribution.

The scalar path (``n_quantiles == 1``) is the historical behaviour and is kept
byte-for-byte compatible with existing checkpoints.  Setting ``n_quantiles > 1``
turns the value head into a *distributional* head: it predicts ``n`` quantiles of
the final-score distribution, trained with the pinball (quantile) loss against the
realised score.  This costs almost nothing (one extra output row) but lets play
optimise a **risk-adjusted** objective instead of the greedy mean -- averaging the
lower quantiles (CVaR) prefers moves whose *worst* outcomes are better, which is
what wins matches when points vary from round to round.

Distributional RL also tends to improve the *mean* estimate itself, because the
richer target regularises the shared trunk; :meth:`mean_value` always returns the
quantile average, so a distributional net is a drop-in replacement wherever a
scalar value is expected.

The observation already one-hot encodes the board, the 15 line masks, the bag
and the tile in hand, so a plain MLP is sufficient: there is no spatial locality
worth exploiting at 19 cells, and a small model keeps batched inference fast
enough for millions of self-play decisions per minute.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..board import CELL_LINES, LINE_CELL_MATRIX, LINE_CELLS, N_CELLS, N_LINES
from ..game import GameState
from ..tiles import N_TILES

__all__ = ["PolicyValueNet", "RelationalPolicyValueNet", "build_net", "NET_OUTPUT_SCALE"]

#: Value head is trained on ``score / NET_OUTPUT_SCALE``.
NET_OUTPUT_SCALE = 307.0


class PolicyValueNet(nn.Module):
    """Shared trunk with separate policy and (optionally distributional) value heads."""

    def __init__(
        self,
        input_size: int | None = None,
        hidden: int = 256,
        depth: int = 3,
        policy_hidden: int = 128,
        n_quantiles: int = 1,
    ):
        super().__init__()
        self.arch = "mlp"
        self._hidden = int(hidden)
        self._depth = int(depth)
        self.input_size = int(input_size or GameState.observation_size())
        self.n_quantiles = max(1, int(n_quantiles))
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
            nn.Linear(hidden, policy_hidden),
            nn.GELU(),
            nn.Linear(policy_hidden, self.n_quantiles),
        )
        # Midpoint (stratified) quantile levels ``(i + 0.5) / n``.  Deliberately a
        # plain attribute, not a registered buffer: existing checkpoints have no
        # such key, so keeping it out of ``state_dict`` preserves load compatibility.
        levels = (torch.arange(self.n_quantiles, dtype=torch.float32) + 0.5) / self.n_quantiles
        self.quantile_levels = levels

    # ------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits, value)`` for a batch of observations.

        ``value`` is the mean over the predicted quantiles, so a distributional
        head remains a drop-in scalar value.
        """
        logits, quantiles = self.forward_quantiles(x)
        return logits, quantiles.mean(dim=-1)

    def forward_quantiles(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits, quantiles)`` with ``quantiles`` ``(batch, n)``."""
        features = self.trunk(x)
        logits = self.policy_head(features)
        quantiles = torch.tanh(self.value_head(features)) * NET_OUTPUT_SCALE
        return logits, quantiles

    def mean_value(self, x: torch.Tensor) -> torch.Tensor:
        """Scalar value (mean over quantiles) without the policy forward cost."""
        _, quantiles = self.forward_quantiles(x)
        return quantiles.mean(dim=-1)

    def risk_value(self, x: torch.Tensor, risk: float) -> torch.Tensor:
        """Risk-adjusted scalar value ``(batch,)``.

        ``risk = 0`` is the mean (behaves exactly like the scalar head).  ``risk > 0``
        moves toward the **lower** tail (average of the lowest half of the
        quantiles, a CVaR-like score), trading a little mean for consistency;
        ``risk < 0`` moves toward the upper tail.  ``risk`` is clamped to
        ``[-1, 1]``.
        """
        _, quantiles = self.forward_quantiles(x)
        mean = quantiles.mean(dim=-1)
        risk = float(max(-1.0, min(1.0, risk)))
        if risk == 0.0 or self.n_quantiles == 1:
            return mean
        tail_size = max(1, self.n_quantiles // 2)
        if risk > 0:
            tail = quantiles[:, :tail_size].mean(dim=-1)
        else:
            tail = quantiles[:, -tail_size:].mean(dim=-1)
        return mean + risk * (tail - mean)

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

    def config_dict(self) -> dict:
        """Architecture description for checkpoint persistence / reconstruction."""
        return {
            "arch": "mlp",
            "input_size": self.input_size,
            "hidden": self._hidden,
            "depth": self._depth,
            "policy_hidden": self.policy_head[0].out_features,
            "n_quantiles": self.n_quantiles,
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Relational (graph) network
# ---------------------------------------------------------------------------
#: Observation slice offsets (see ``GameState.observation`` / ``observation_from_parts``).
_BOARD_SLICE = N_CELLS * (N_TILES + 1)  # 532
_MASK_END = _BOARD_SLICE + N_LINES * 4  # 592
_BAG_END = _MASK_END + N_TILES  # 619
_HAND_END = _BAG_END + N_TILES  # 646
_CELL_IN = (N_TILES + 1) + N_TILES + 1  # board one-hot + hand one-hot + empty flag
_LINE_IN = 4 + 3 + 3  # mask bits + length one-hot + direction one-hot
_GLOB_IN = N_TILES + 1  # bag + placements-left fraction


def _line_to_cell_matrix() -> np.ndarray:
    """``(19, 15)`` mean-aggregation matrix: cell -> mean of its 3 lines."""
    matrix = np.zeros((N_CELLS, N_LINES), dtype=np.float32)
    for cell in range(N_CELLS):
        for direction in range(3):
            line = direction * 5 + int(CELL_LINES[cell, direction])
            matrix[cell, line] = 1.0 / 3.0
    return matrix


def _cell_to_line_matrix() -> np.ndarray:
    """``(15, 19)`` mean-aggregation matrix: line -> mean of its cells."""
    matrix = np.zeros((N_LINES, N_CELLS), dtype=np.float32)
    for line, cells in enumerate(LINE_CELLS):
        matrix[line, list(cells)] = 1.0 / len(cells)
    return matrix


class RelationalPolicyValueNet(nn.Module):
    """Graph prior: cells and lines exchange messages, then score.

    The MLP sees a 647-float bag of numbers; this net *reshapes* that observation
    into its structure and runs ``rounds`` of bipartite message passing between
    the 19 cells and the 15 lines they belong to.  Each cell ends up summarizing
    what placing there would do to its three lines, which is exactly the signal the
    search's prior needs to keep the good moves in its top-k.
    """

    arch = "relational"

    def __init__(
        self,
        input_size: int | None = None,
        hidden: int = 48,
        depth: int = 2,
        policy_hidden: int = 48,
        n_quantiles: int = 1,
        attn: bool = False,
    ):
        super().__init__()
        self.input_size = int(input_size or GameState.observation_size())
        self._hidden = int(hidden)
        self._depth = int(depth)  # message-passing rounds
        self._policy_hidden = int(policy_hidden)
        self.n_quantiles = max(1, int(n_quantiles))
        self._attn = bool(attn)
        self.arch = "relational_attn" if self._attn else "relational"
        d = self._hidden

        self.cell_in = nn.Linear(_CELL_IN, d)
        self.line_in = nn.Linear(_LINE_IN, d)
        self.glob_in = nn.Linear(_GLOB_IN, d)
        self.cell_pos = nn.Parameter(torch.zeros(1, N_CELLS, d))
        self.line_pos = nn.Parameter(torch.zeros(1, N_LINES, d))

        # Cheap d->d messages (a concat-3d MLP per node is ~4x the FLOPs for no
        # measurable gain here); global context is folded in once before the rounds.
        self.line_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cell_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.line_ln = nn.LayerNorm(d)
        self.cell_ln = nn.LayerNorm(d)

        # Attention variant: instead of a *fixed* mean over a node's neighbours,
        # learn *which* lines (cells) matter via scaled dot-product attention over
        # the incidence structure.  Off by default so existing checkpoints load
        # unchanged; selected with ``arch="relational_attn"``.
        if self._attn:
            self.msg_cell_q = nn.Linear(d, d)
            self.msg_cell_k = nn.Linear(d, d)
            self.msg_cell_v = nn.Linear(d, d)
            self.msg_line_q = nn.Linear(d, d)
            self.msg_line_k = nn.Linear(d, d)
            self.msg_line_v = nn.Linear(d, d)
            self._attn_scale = float(d) ** 0.5

        self.policy_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.value_head = nn.Sequential(
            nn.Linear(d, self._policy_hidden),
            nn.GELU(),
            nn.Linear(self._policy_hidden, self.n_quantiles),
        )

        # Constant structure, kept out of ``state_dict`` (persistent=False) so the
        # checkpoint only holds learnable parameters.
        self.register_buffer(
            "_l2c", torch.from_numpy(_line_to_cell_matrix()), persistent=False
        )
        self.register_buffer(
            "_c2l", torch.from_numpy(_cell_to_line_matrix()), persistent=False
        )
        # Incidence masks for attention: ``_cl_mask[l, c]`` = cell c on line l.
        self.register_buffer(
            "_cl_mask", torch.from_numpy(LINE_CELL_MATRIX.astype(bool))[None],
            persistent=False,
        )
        self.register_buffer(
            "_lc_mask", torch.from_numpy(LINE_CELL_MATRIX.T.astype(bool))[None],
            persistent=False,
        )
        line_lengths = torch.tensor(
            [len(cells) - 3 for cells in LINE_CELLS], dtype=torch.long
        )
        line_dirs = torch.tensor([line // 5 for line in range(N_LINES)], dtype=torch.long)
        length_oh = nn.functional.one_hot(line_lengths, num_classes=3).float()
        dir_oh = nn.functional.one_hot(line_dirs, num_classes=3).float()
        self.register_buffer("_line_len_oh", length_oh[None], persistent=False)
        self.register_buffer("_line_dir_oh", dir_oh[None], persistent=False)

        levels = (torch.arange(self.n_quantiles, dtype=torch.float32) + 0.5) / self.n_quantiles
        self.quantile_levels = levels

    def _features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        board = x[:, :_BOARD_SLICE].reshape(batch, N_CELLS, N_TILES + 1)
        masks = x[:, _BOARD_SLICE:_MASK_END].reshape(batch, N_LINES, 4)
        bag = x[:, _MASK_END:_BAG_END]
        hand = x[:, _BAG_END:_HAND_END]
        left = x[:, _HAND_END:_HAND_END + 1]
        empty_flag = board[:, :, :1]
        hand_b = hand[:, None, :].expand(batch, N_CELLS, N_TILES)
        cell_feat = torch.cat([board, hand_b, empty_flag], dim=-1)
        line_feat = torch.cat(
            [
                masks,
                self._line_len_oh.expand(batch, -1, -1),
                self._line_dir_oh.expand(batch, -1, -1),
            ],
            dim=-1,
        )
        glob_feat = torch.cat([bag, left], dim=-1)
        return cell_feat, line_feat, glob_feat

    def forward_quantiles(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cell_feat, line_feat, glob_feat = self._features(x)
        glob_emb = self.glob_in(glob_feat)  # (B, d)
        cell_emb = self.cell_ln(self.cell_in(cell_feat) + self.cell_pos + glob_emb[:, None, :])
        line_emb = self.line_ln(self.line_in(line_feat) + self.line_pos + glob_emb[:, None, :])

        for _ in range(self._depth):
            line_emb = self.line_ln(line_emb + self.line_mlp(self._line_agg(line_emb, cell_emb)))
            cell_emb = self.cell_ln(cell_emb + self.cell_mlp(self._cell_agg(cell_emb, line_emb)))

        logits = self.policy_head(cell_emb).squeeze(-1)
        pooled = cell_emb.mean(dim=1) + line_emb.mean(dim=1) + glob_emb
        quantiles = torch.tanh(self.value_head(pooled)) * NET_OUTPUT_SCALE
        return logits, quantiles

    def _line_agg(self, line_emb: torch.Tensor, cell_emb: torch.Tensor) -> torch.Tensor:
        """Context for each line: fixed mean over its cells, or learned attention."""
        if not self._attn:
            return self._c2l @ cell_emb
        q = self.msg_line_q(line_emb)
        k = self.msg_cell_k(cell_emb)
        scores = (q @ k.transpose(-1, -2)) / self._attn_scale
        scores = scores.masked_fill(~self._cl_mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ self.msg_cell_v(cell_emb)

    def _cell_agg(self, cell_emb: torch.Tensor, line_emb: torch.Tensor) -> torch.Tensor:
        """Context for each cell: fixed mean over its lines, or learned attention."""
        if not self._attn:
            return self._l2c @ line_emb
        q = self.msg_cell_q(cell_emb)
        k = self.msg_line_k(line_emb)
        scores = (q @ k.transpose(-1, -2)) / self._attn_scale
        scores = scores.masked_fill(~self._lc_mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ self.msg_line_v(line_emb)

    # ---- identical public surface to PolicyValueNet ----
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, quantiles = self.forward_quantiles(x)
        return logits, quantiles.mean(dim=-1)

    def mean_value(self, x: torch.Tensor) -> torch.Tensor:
        _, quantiles = self.forward_quantiles(x)
        return quantiles.mean(dim=-1)

    def risk_value(self, x: torch.Tensor, risk: float) -> torch.Tensor:
        _, quantiles = self.forward_quantiles(x)
        mean = quantiles.mean(dim=-1)
        risk = float(max(-1.0, min(1.0, risk)))
        if risk == 0.0 or self.n_quantiles == 1:
            return mean
        tail_size = max(1, self.n_quantiles // 2)
        if risk > 0:
            tail = quantiles[:, :tail_size].mean(dim=-1)
        else:
            tail = quantiles[:, -tail_size:].mean(dim=-1)
        return mean + risk * (tail - mean)

    def masked_probabilities(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward(x)
        logits = logits.masked_fill(~mask, float("-inf"))
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        return self.forward(x)

    def config_dict(self) -> dict:
        return {
            "arch": "relational_attn" if self._attn else "relational",
            "attn": self._attn,
            "input_size": self.input_size,
            "hidden": self._hidden,
            "depth": self._depth,
            "policy_hidden": self._policy_hidden,
            "n_quantiles": self.n_quantiles,
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_net(
    arch: str = "mlp",
    input_size: int | None = None,
    hidden: int = 128,
    depth: int = 2,
    policy_hidden: int = 128,
    n_quantiles: int = 1,
    attn: bool = False,
) -> nn.Module:
    """Construct a network from an architecture name (used by all loaders)."""
    if arch in ("relational", "relational_attn"):
        return RelationalPolicyValueNet(
            input_size=input_size,
            hidden=hidden,
            depth=depth,
            n_quantiles=n_quantiles,
            attn=(arch == "relational_attn") or attn,
        )
    return PolicyValueNet(
        input_size=input_size,
        hidden=hidden,
        depth=depth,
        policy_hidden=policy_hidden,
        n_quantiles=n_quantiles,
    )


def net_from_config(config: dict) -> nn.Module:
    """Rebuild a network from a saved ``config`` dict (missing arch = ``mlp``)."""
    return build_net(
        arch=config.get("arch", "mlp"),
        input_size=config.get("input_size"),
        hidden=config.get("hidden", 128),
        depth=config.get("depth", 2),
        policy_hidden=config.get("policy_hidden", 128),
        n_quantiles=config.get("n_quantiles", 1),
        attn=config.get("attn", False),
    )
