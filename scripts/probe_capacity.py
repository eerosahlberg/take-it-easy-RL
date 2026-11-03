"""How much network capacity does the value function actually need?

Samples realistic partial boards, labels each with the **exact** clairvoyant
value (exhaustive search over the tiles that can still arrive), then fits value
heads of increasing size and reports error on a *held-out* split.

Reporting validation error is essential: with 1-2 k labelled states even a 17 k
parameter network can memorise the training set perfectly, which says nothing
about capacity.  The interesting signal is where the validation curve flattens.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn

from takeiteasy.az.net import NET_OUTPUT_SCALE, PolicyValueNet
from takeiteasy.baselines.exact_tail import clairvoyant_value
from takeiteasy.numpy_batch import BatchGame


def make_dataset(
    n_states: int, empty_choices: tuple[int, ...] = (3, 4, 5), seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Sample partial boards and label them with the exact clairvoyant value."""
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    values: list[int] = []
    while len(values) < n_states:
        empties = int(rng.choice(empty_choices))
        game = BatchGame(1, rng=np.random.default_rng(int(rng.integers(1 << 30))))
        for _ in range(19 - empties):
            legal = np.flatnonzero(game.mask()[0])
            game.place(np.array([int(rng.choice(legal))]))
        obs_list.append(game.observation()[0])
        values.append(
            clairvoyant_value(
                game.boards[0],
                [int(t) for t in np.flatnonzero(game.bag[0])],
                int(game.hand[0]),
            )
        )
    return np.stack(obs_list).astype(np.float32), np.array(values, dtype=np.float32)


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden: int,
    depth: int,
    steps: int = 4000,
    seed: int = 0,
) -> tuple[float, int]:
    """Train a value head; return (validation RMSE in points, parameter count)."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    net = PolicyValueNet(hidden=hidden, depth=depth)
    optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train / NET_OUTPUT_SCALE)
    xv = torch.from_numpy(x_val)
    yv = torch.from_numpy(y_val)
    n = xt.shape[0]
    batch = min(512, n)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), generator=generator)
        _, value = net(xt[idx])
        loss = nn.functional.mse_loss(value / NET_OUTPUT_SCALE, yt[idx])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()

    net.eval()
    with torch.no_grad():
        _, pred = net(xv)
    rmse = float(torch.sqrt(torch.mean((pred - yv) ** 2)))
    return rmse, net.parameter_count()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=int, default=8000)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    x, y = make_dataset(args.states, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    order = rng.permutation(len(y))
    n_val = int(len(y) * args.val_fraction)
    val_idx, train_idx = order[:n_val], order[n_val:]

    print(f"{len(y)} labelled states ({len(train_idx)} train / {n_val} validation)")
    print(f"label mean {y.mean():.1f}, std {y.std():.1f}, range [{y.min():.0f}, {y.max():.0f}]")
    baseline = float(np.sqrt(np.mean((y[val_idx] - y[train_idx].mean()) ** 2)))
    print(f"constant-prediction validation RMSE: {baseline:.2f} points\n")

    print(f"{'hidden':>7}{'depth':>6}{'params':>10}{'val RMSE':>10}{'vs const':>10}")
    results = []
    for hidden, depth in ((16, 1), (32, 2), (64, 2), (128, 2), (256, 3)):
        rmse, params = fit(
            x[train_idx], y[train_idx], x[val_idx], y[val_idx],
            hidden, depth, steps=args.steps,
        )
        results.append((params, rmse))
        print(
            f"{hidden:>7}{depth:>6}{params:>10,}{rmse:>10.2f}"
            f"{100 * (1 - rmse / baseline):>9.0f}%"
        )

    best = min(results, key=lambda r: r[1])
    print(f"\nbest: {best[0]:,} parameters at {best[1]:.2f} validation RMSE")


if __name__ == "__main__":
    main()
