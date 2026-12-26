"""Quantile calibration of a distributional value head.

The risk-aware play introduced in :mod:`takeiteasy.az.net` is only meaningful if
the predicted quantiles are *calibrated*: the predicted ``tau``-quantile of the
final score should be exceeded by the realised score about ``1 - tau`` of the
time.  If the quantiles are miscalibrated, "maximise the lower tail" is optimising
a fiction.

This script plays self-play games with a checkpoint, pairs every visited state
with its realised final score (the exact target the value head is trained on),
and reports a reliability table plus the expected calibration error (ECE), the
mean bias and the RMSE -- overall and bucketed by how many placements remain, so
it also shows *where* the head's error lives.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from takeiteasy.az.net import PolicyValueNet
from takeiteasy.az.selfplay import SelfPlayConfig, play_games
from takeiteasy.tiles import N_TILES_PER_ROUND

__all__ = ["collect_states", "reliability", "main"]


def load_net(path: str) -> PolicyValueNet:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    net = PolicyValueNet(
        input_size=cfg["input_size"],
        hidden=cfg["hidden"],
        depth=cfg["depth"],
        n_quantiles=cfg.get("n_quantiles", 1),
    )
    net.load_state_dict(payload["state_dict"])
    net.eval()
    return net


def collect_states(net: PolicyValueNet, games: int, seed: int = 0, temperature: float = 0.0):
    """Self-play ``games`` rounds; return ``(obs, realised_scores)`` per decision."""
    data = play_games(
        net,
        games,
        SelfPlayConfig(lookahead=True, temperature=temperature, max_candidates=6, seed=seed),
    )
    obs = data["obs"].astype(np.float32)
    # Samples are stored step-major (all games at step 0, then step 1, ...), so
    # each game's final score must be tiled across its 19 decisions.
    scores = np.tile(data["scores"], N_TILES_PER_ROUND).astype(np.float64)
    return obs, scores


@torch.no_grad()
def predict_quantiles(net: PolicyValueNet, obs: np.ndarray) -> np.ndarray:
    out = np.empty((obs.shape[0], net.n_quantiles), dtype=np.float64)
    for start in range(0, obs.shape[0], 20000):
        chunk = torch.from_numpy(obs[start : start + 20000])
        _, quantiles = net.forward_quantiles(chunk)
        out[start : start + 20000] = quantiles.numpy()
    return out


def reliability(quantiles: np.ndarray, scores: np.ndarray, levels: np.ndarray) -> dict:
    """Coverage of each predicted quantile and the expected calibration error."""
    coverage = (scores[:, None] <= quantiles).mean(axis=0)
    ece = float(np.abs(coverage - levels).mean())
    mean_pred = quantiles.mean(axis=1)
    return {
        "coverage": coverage,
        "levels": levels,
        "ece": ece,
        "bias": float((mean_pred - scores).mean()),
        "rmse": float(np.sqrt(((mean_pred - scores) ** 2).mean())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantile calibration of a value head")
    parser.add_argument("--checkpoint", default="checkpoints/quantile/best.pt")
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    net = load_net(args.checkpoint)
    print(f"checkpoint {args.checkpoint}: n_quantiles={net.n_quantiles}")

    obs, scores = collect_states(net, args.games, seed=args.seed, temperature=args.temperature)
    quantiles = predict_quantiles(net, obs)
    levels = net.quantile_levels.numpy().astype(np.float64)
    report = reliability(quantiles, scores, levels)

    print(f"\nstates: {obs.shape[0]} (score mean {scores.mean():.1f}, std {scores.std():.1f})")
    print(
        f"overall: bias {report['bias']:+.2f}  RMSE {report['rmse']:.2f}  "
        f"ECE {report['ece']:.3f}"
    )
    print("\nreliability (predicted quantile vs empirical coverage):")
    print("  tau    coverage   gap")
    for tau, cov in zip(report["levels"], report["coverage"], strict=False):
        print(f"  {tau:4.2f}   {cov:7.3f}   {cov - tau:+.3f}")

    # Bucket by placements remaining (empties = left feature * 19).
    left = np.rint(obs[:, -1] * N_TILES_PER_ROUND).astype(int)
    print("\nby empty cells (rmse / bias / ece):")
    for bucket in range(1, N_TILES_PER_ROUND + 1):
        mask = left == bucket
        if mask.sum() < 50:
            continue
        sub = reliability(quantiles[mask], scores[mask], levels)
        print(
            f"  empties {bucket:2d}  n {mask.sum():6d}  rmse {sub['rmse']:6.2f}"
            f"  bias {sub['bias']:+6.2f}  ece {sub['ece']:.3f}"
        )


if __name__ == "__main__":
    main()
