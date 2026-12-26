"""Training loop: value-guided self-play with expert iteration.

Each iteration

1. plays ``games_per_iter`` rounds with the current network (one-ply lookahead,
   vectorised over the whole batch),
2. trains the network on (observation, improved policy, realised score),
3. evaluates the new weights against the previous checkpoint over a *fixed* set
   of draw sequences so the comparison is not confounded by luck,
4. keeps the new weights when the score improves.

Because the value target is the realised final score -- not a search value --
this is expert iteration rather than policy-gradient RL: it behaves like value
iteration over an improving policy and is far more sample-efficient here.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..game import random_draw_sequence
from ..numpy_batch import BatchGame
from .net import NET_OUTPUT_SCALE, build_net, net_from_config
from .selfplay import SelfPlayConfig, play_games, select_actions

__all__ = ["TrainConfig", "Trainer", "pinball_loss"]


def pinball_loss(
    quantiles: torch.Tensor, target: torch.Tensor, levels: torch.Tensor
) -> torch.Tensor:
    """Mean pinball (quantile-regression) loss.

    ``quantiles`` and ``target`` are scaled by ``NET_OUTPUT_SCALE`` (as ``value``
    is); ``levels`` are the quantile levels in ``(0, 1)``.
    """
    error = target[:, None] - quantiles
    tau = levels[None, :]
    return torch.maximum(tau * error, (tau - 1.0) * error).mean()


@dataclass
class TrainConfig:
    """Hyper-parameters for a training run."""

    iterations: int = 20
    games_per_iter: int = 20_000
    train_steps_per_iter: int = 800
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 128
    depth: int = 2
    #: Network architecture: ``"mlp"`` (flat) or ``"relational"`` (graph prior).
    arch: str = "mlp"
    #: Value-head quantiles (1 = scalar mean; >1 = distributional).
    n_quantiles: int = 1
    #: ``"mse"`` trains the scalar mean; ``"quantile"`` trains the pinball loss on
    #: the realised-score distribution and lets play use a risk-adjusted value.
    value_loss: str = "mse"
    #: Risk adjustment used for self-play lookahead (0 = mean, >0 = lower tail).
    risk: float = 0.0
    #: If set, ``risk`` is annealed linearly from this value (iteration 1) to
    #: ``risk`` (last iteration) -- a curriculum that learns the mean first, then
    #: progressively prefers the robust lower tail.
    risk_start: float | None = None
    eval_games: int = 512
    eval_seed: int = 12345
    lookahead: bool = True
    max_candidates: int = 4
    #: Exact-optimal override when at most this many cells remain (0 = off).
    endgame_limit: int = 0
    policy_temperature: float = 6.0
    temperature: float = 1.0
    seed: int = 0
    out_dir: str = "checkpoints"
    keep_checkpoints: int = 3
    log_every: int = 1
    history: list[dict] = field(default_factory=list)


class Trainer:
    """Owns the network, the optimiser and the fixed evaluation set."""

    def __init__(self, config: TrainConfig | None = None):
        self.config = config or TrainConfig()
        torch.manual_seed(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)
        self.net = build_net(
            arch=self.config.arch,
            hidden=self.config.hidden,
            depth=self.config.depth,
            n_quantiles=self.config.n_quantiles,
        )
        self.optimiser = torch.optim.AdamW(
            self.net.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
        )
        self.eval_sequences = [
            random_draw_sequence(seed=self.config.eval_seed + i)
            for i in range(self.config.eval_games)
        ]
        self.out_dir = Path(self.config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.best_score = -np.inf

    # ------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self, sequences=None) -> dict[str, float]:
        """Mean final score over a fixed set of draw sequences.

        Every agent in a comparison sees the *same* sequences, so differences in
        mean score reflect skill rather than luck.
        """
        sequences = sequences if sequences is not None else self.eval_sequences
        self.net.eval()
        config = SelfPlayConfig(
            lookahead=self.config.lookahead,
            temperature=0.0,
            max_candidates=self.config.max_candidates,
            endgame_limit=self.config.endgame_limit,
            policy_temperature=self.config.policy_temperature,
            n_quantiles=self.config.n_quantiles,
            risk=self.config.risk,
        )
        chunks = []
        chunk_size = 512
        for start in range(0, len(sequences), chunk_size):
            block = np.array(sequences[start : start + chunk_size], dtype=np.int64)
            game = BatchGame(len(block), sequences=block)
            while not game.done:
                actions, _, _ = select_actions(self.net, game, config)
                game.place(actions)
            chunks.append(game.scores())
        all_scores = np.concatenate(chunks)
        self.net.train()
        return {
            "mean": float(all_scores.mean()),
            "std": float(all_scores.std()),
            "p10": float(np.percentile(all_scores, 10)),
            "p90": float(np.percentile(all_scores, 90)),
            "max": float(all_scores.max()),
        }

    # -------------------------------------------------------------- training
    def train_iteration(self, data: dict[str, np.ndarray]) -> dict[str, float]:
        obs = torch.from_numpy(data["obs"])
        target_policy = torch.from_numpy(data["policy"])
        target_value = torch.from_numpy(data["value"])
        mask = torch.from_numpy(data["mask"]).bool()

        n = obs.shape[0]
        batch = min(self.config.batch_size, n)
        stats = {"total": 0.0, "policy": 0.0, "value": 0.0}
        for _ in range(self.config.train_steps_per_iter):
            idx = torch.randint(0, n, (batch,))
            logits, quantiles = self.net.forward_quantiles(obs[idx])
            logits = logits.masked_fill(~mask[idx], -1e9)
            log_probs = torch.log_softmax(logits, dim=-1)
            policy_loss = -(target_policy[idx] * log_probs).sum(dim=-1).mean()
            if self.config.n_quantiles > 1 and self.config.value_loss == "quantile":
                value_loss = pinball_loss(
                    quantiles / NET_OUTPUT_SCALE,
                    target_value[idx],
                    self.net.quantile_levels,
                )
            else:
                value_loss = nn.functional.mse_loss(
                    quantiles.mean(dim=-1) / NET_OUTPUT_SCALE, target_value[idx]
                )
            loss = policy_loss + value_loss
            self.optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.optimiser.step()
            stats["total"] += float(loss.detach())
            stats["policy"] += float(policy_loss.detach())
            stats["value"] += float(value_loss.detach())
        steps = max(self.config.train_steps_per_iter, 1)
        return {key: value / steps for key, value in stats.items()}

    # ------------------------------------------------------------------- run
    def run(self) -> list[dict]:
        history = []
        start = time.perf_counter()
        for iteration in range(1, self.config.iterations + 1):
            if self.config.risk_start is not None and self.config.iterations > 1:
                frac = (iteration - 1) / (self.config.iterations - 1)
                risk = self.config.risk_start + frac * (self.config.risk - self.config.risk_start)
            else:
                risk = self.config.risk
            play_config = SelfPlayConfig(
                lookahead=self.config.lookahead,
                temperature=self.config.temperature,
                max_candidates=self.config.max_candidates,
                endgame_limit=self.config.endgame_limit,
                policy_temperature=self.config.policy_temperature,
                n_quantiles=self.config.n_quantiles,
                risk=risk,
                seed=int(self.rng.integers(1 << 30)),
            )
            self.net.eval()
            t0 = time.perf_counter()
            data = play_games(self.net, self.config.games_per_iter, play_config)
            selfplay_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            losses = self.train_iteration(data)
            train_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            evaluation = self.evaluate()
            eval_seconds = time.perf_counter() - t0

            improved = evaluation["mean"] > self.best_score
            if improved:
                self.best_score = evaluation["mean"]
                self.save("best.pt")

            record = {
                "iteration": iteration,
                "games": self.config.games_per_iter,
                "selfplay_games_per_min": 60 * self.config.games_per_iter / selfplay_seconds,
                "selfplay_seconds": selfplay_seconds,
                "train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                **{f"loss_{k}": v for k, v in losses.items()},
                **{f"eval_{k}": v for k, v in evaluation.items()},
                "improved": improved,
                "elapsed": time.perf_counter() - start,
            }
            history.append(record)
            self.config.history.append(record)
            if iteration % self.config.log_every == 0:
                print(
                    f"iter {iteration:3d} | "
                    f"eval mean {evaluation['mean']:6.2f} (p10 {evaluation['p10']:5.1f}, "
                    f"max {evaluation['max']:5.0f}) | "
                    f"value {losses['value']:.4f} policy {losses['policy']:.3f} | "
                    f"{record['selfplay_games_per_min'] / 1000:6.1f}kgames/min"
                    + (" *" if improved else "")
                )
            self._write_history()
        return history

    # ------------------------------------------------------------- persistence
    def save(self, name: str) -> Path:
        path = self.out_dir / name
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "config": self.net.config_dict(),
                "best_score": None if self.best_score == -np.inf else self.best_score,
            },
            path,
        )
        return path

    def _write_history(self) -> None:
        path = self.out_dir / "history.json"
        path.write_text(json.dumps(self.config.history, indent=2))

    @classmethod
    def load(cls, path: str | Path, config: TrainConfig | None = None) -> Trainer:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        saved = payload["config"]
        trainer = cls(config)
        trainer.net = net_from_config(saved)
        trainer.net.load_state_dict(payload["state_dict"])
        if payload.get("best_score") is not None:
            trainer.best_score = payload["best_score"]
        return trainer
