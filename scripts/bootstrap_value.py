"""Value bootstrapping: make the value head predict a deeper search's values.

The depth-2 search beats the one-ply net by +28 points, but its gain is sublinear
in depth because the **value head** at the leaves is the remaining error source
(~15.8 RMSE).  This script attacks that directly:

1. play rounds with the current net (so boards are in-distribution);
2. at each decision, label the board with the *root value* of a deeper search,
   ``root_value_target`` = ``max_cell V_d(board, bag, hand)`` -- the score a
   ``d``-ply search believes the position is worth;
3. train the value head on those labels.

If the value head learns to predict the deeper search's values, then a *cheap*
1-ply search (and the deeper search itself) becomes better, because every leaf is
now evaluated more accurately.  This is the compounding step: better values ->
better search -> better targets -> better values.

Value-head-only training with a mid-game anchor avoids the catastrophic
forgetting seen when the whole net (including the trunk) is fine-tuned on a small
tail dataset.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from takeiteasy.az.net import NET_OUTPUT_SCALE, PolicyValueNet
from takeiteasy.az.search import SearchConfig, root_value_target
from takeiteasy.az.selfplay import SelfPlayConfig, select_actions
from takeiteasy.game import GameState, random_draw_sequence
from takeiteasy.numpy_batch import observation_from_parts

__all__ = ["collect_bootstrap_data", "train_value_head", "load_net", "save_net"]


def load_net(path: str | Path) -> PolicyValueNet:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    net = PolicyValueNet(input_size=cfg["input_size"], hidden=cfg["hidden"], depth=cfg["depth"])
    net.load_state_dict(payload["state_dict"])
    return net


def _hidden(net: PolicyValueNet) -> int:
    for module in net.trunk:
        if isinstance(module, nn.Linear):
            return module.out_features
    raise ValueError  # pragma: no cover


def _depth(net: PolicyValueNet) -> int:
    return sum(1 for m in net.trunk if isinstance(m, nn.Linear))


def save_net(net: PolicyValueNet, path: str | Path, meta: dict) -> None:
    torch.save(
        {
            "state_dict": net.state_dict(),
            "config": {
                "hidden": _hidden(net),
                "depth": _depth(net),
                "input_size": net.input_size,
            },
            "best_score": meta.get("eval_one_ply"),
            "bootstrapped": meta,
        },
        path,
    )


def collect_bootstrap_data(
    net: PolicyValueNet,
    games: int,
    target: SearchConfig,
    chance_min_empties: int = 0,
    seed: int = 0,
    verbose: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Play with the current net, labelling each decision with a deeper search.

    ``chance_min_empties`` restricts labelling to positions with that many (or
    more) empty cells -- deep-search labels are expensive, and mid-game values
    are what the leaf evaluator sees most.
    """
    net.eval()
    rng = rng if rng is not None else np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    value_list: list[float] = []
    start = time.perf_counter()
    play = SelfPlayConfig(lookahead=True, temperature=0.0, max_candidates=6, seed=seed)

    for g in range(games):
        state = GameState.new(draw_sequence=random_draw_sequence(seed=seed + g))
        while not state.done:
            empties = int((state.cells == -1).sum())
            if empties >= chance_min_empties:
                bag_bits = state.in_bag.copy()
                bag_bits[state.current] = False
                value = root_value_target(
                    net, state.cells, bag_bits, int(state.current), target
                )
                obs = observation_from_parts(
                    state.cells[None, :],
                    state.in_bag[None, :],
                    np.array([int(state.current)]),
                    np.array([state.placements_left]),
                )[0]
                obs_list.append(obs.astype(np.float32))
                value_list.append(value)
            # Advance with the normal cheap play policy.
            view = _as_batch(state)
            actions, _, _ = select_actions(net, view, play)
            state.place(int(actions[0]))
        if verbose and (g + 1) % 10 == 0:
            print(
                f"  {g + 1}/{games} games, {len(value_list)} labels "
                f"({time.perf_counter() - start:.0f}s)"
            )

    if verbose:
        print(
            f"  collected {len(value_list)} labels in {time.perf_counter() - start:.0f}s "
            f"(value mean {np.mean(value_list):.1f})"
        )
    return {"obs": np.stack(obs_list), "value": np.array(value_list, dtype=np.float32)}


class _BatchView:
    """Minimal BatchGame adapter for a single :class:`GameState`."""

    def __init__(self, state: GameState):
        self.n = 1
        self.boards = state.cells[None, :]
        self.bag = state.in_bag[None, :]
        self.hand = np.array([state.current])
        self.left = np.array([state.placements_left])
        self.rng = np.random.default_rng(0)
        self.rows = np.arange(1)

    def mask(self) -> np.ndarray:
        return self.boards == -1

    def observation(self) -> np.ndarray:
        return observation_from_parts(self.boards, self.bag, self.hand, self.left)


def _as_batch(state: GameState):
    return _BatchView(state)


def train_value_head(
    net: PolicyValueNet,
    data: dict[str, np.ndarray],
    anchor: dict[str, np.ndarray] | None = None,
    steps: int = 4000,
    batch_size: int = 512,
    lr: float = 3e-4,
    anchor_weight: float = 1.0,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, float]:
    """Fit the value head on bootstrapped labels (value-head parameters only)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = data["obs"].shape[0]
    order = rng.permutation(n)
    n_val = max(1, int(n * 0.2))
    val_idx, train_idx = order[:n_val], order[n_val:]
    xt = torch.from_numpy(data["obs"][train_idx])
    yt = torch.from_numpy(data["value"][train_idx] / NET_OUTPUT_SCALE)
    xv = torch.from_numpy(data["obs"][val_idx])
    yv = torch.from_numpy(data["value"][val_idx])

    net.eval()
    with torch.no_grad():
        _, pred0 = net(xv)
    rmse0 = float(torch.sqrt(torch.mean((pred0 - yv) ** 2)))

    for parameter in net.parameters():
        parameter.requires_grad_(False)
    for parameter in net.value_head.parameters():
        parameter.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    generator = torch.Generator().manual_seed(seed)
    batch = min(batch_size, xt.shape[0])
    anchor_x = anchor_y = None
    if anchor is not None and anchor_weight > 0:
        anchor_x = torch.from_numpy(anchor["obs"])
        anchor_y = torch.from_numpy(anchor["value"] / NET_OUTPUT_SCALE)
    net.train()
    for _ in range(steps):
        idx = torch.randint(0, xt.shape[0], (batch,), generator=generator)
        _, value = net(xt[idx])
        loss = nn.functional.mse_loss(value / NET_OUTPUT_SCALE, yt[idx])
        if anchor_x is not None:
            aidx = torch.randint(0, anchor_x.shape[0], (batch,), generator=generator)
            _, av = net(anchor_x[aidx])
            loss = loss + anchor_weight * nn.functional.mse_loss(
                av / NET_OUTPUT_SCALE, anchor_y[aidx]
            )
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        optimiser.step()
        schedule.step()

    for parameter in net.parameters():
        parameter.requires_grad_(True)
    net.eval()
    with torch.no_grad():
        _, pred = net(xv)
    rmse = float(torch.sqrt(torch.mean((pred - yv) ** 2)))
    stats = {"val_rmse_before": rmse0, "val_rmse": rmse}
    if verbose:
        print(f"  value RMSE vs deeper-search labels: {rmse0:.2f} -> {rmse:.2f}")
    return stats


def _eval(net, sequences, search: SearchConfig) -> np.ndarray:
    from takeiteasy.az.search import expectimax_values

    net.eval()
    scores = np.empty(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        state = GameState.new(draw_sequence=tuple(int(t) for t in seq))
        while not state.done:
            bag = state.in_bag.copy()
            bag[state.current] = False
            values = expectimax_values(net, state.cells, bag, int(state.current), search)
            state.place(int(values.argmax()))
        scores[i] = state.score()
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap the value head toward deeper search")
    parser.add_argument("--checkpoint", default="checkpoints/evolution_v2/best.pt")
    parser.add_argument("--out", default="checkpoints/bootstrapped/best.pt")
    parser.add_argument("--target-depth", type=int, default=2)
    parser.add_argument("--target-width", type=int, default=4)
    parser.add_argument("--games", type=int, default=150)
    parser.add_argument("--min-empties", type=int, default=6)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bench-episodes", type=int, default=200)
    parser.add_argument("--bench-seed", type=int, default=424242)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    from takeiteasy.eval.benchmark import make_sequences

    sequences = np.array(
        make_sequences(args.bench_episodes, seed=args.bench_seed), dtype=np.int64
    )
    target = SearchConfig(depth=args.target_depth, width=args.target_width)

    net = load_net(args.checkpoint)
    print("baseline (depth-2 play) ...")
    before = _eval(net, sequences, SearchConfig(depth=2, width=4))
    print(f"  depth-2 before: {before.mean():.1f}")

    print("collecting bootstrapped value labels ...")
    data = collect_bootstrap_data(net, args.games, target, args.min_empties, args.seed)

    # Mid-game anchor: keep the value head close to its old predictions on the
    # deep states the leaves actually see, so it cannot drift.
    anchor = None
    if args.anchor_weight > 0:
        print("collecting anchor states ...")
        from takeiteasy.az.selfplay import SelfPlayBatch

        batch = SelfPlayBatch(net, SelfPlayConfig(lookahead=True, max_candidates=6, seed=args.seed))
        raw = batch.run(args.games)
        anchor = {
            "obs": raw["obs"].astype(np.float32),
            "value": _anchor_values(net, raw["obs"]),
        }

    print("training value head ...")
    train_value_head(net, data, anchor=anchor, steps=args.steps, lr=args.lr, seed=args.seed)

    print("evaluating ...")
    after = _eval(net, sequences, SearchConfig(depth=2, width=4))
    print(f"  depth-2 after : {after.mean():.1f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": args.checkpoint,
        "target_depth": args.target_depth,
        "games": args.games,
        "steps": args.steps,
        "eval_depth2_before": float(before.mean()),
        "eval_depth2": float(after.mean()),
    }
    save_net(net, out, meta)
    (out.parent / "bootstrap.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}")


def _anchor_values(net: PolicyValueNet, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        _, value = net(torch.from_numpy(obs))
    return value.numpy().astype(np.float32)


if __name__ == "__main__":
    main()
