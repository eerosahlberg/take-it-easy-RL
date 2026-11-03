"""Distil exact endgame values into a policy/value network.

The one-ply lookahead is only as good as the value head, and the value head's
error is concentrated in the last few moves (measured: ~11 points of bias and
17 points RMSE at <=3 empty cells, with 33% of decisions sub-optimal).  Running
the exact solver at *play* time fixes the moves but is ~5-7x too slow.

This script moves the cost into a one-off training step.

**What is supervised.**  At play time the value head is fed *child*
observations: the board with the candidate tile already placed, the placed tile
still encoded as ``hand``, the bag already excluding it, and
``left = placements_left - 1``.  So the value the head must predict is

    V(child) = expected score when the next tile is drawn from the bag and every
    later move is optimal.

That is exactly ``optimal_value`` averaged over the next draw, which we compute
by enumerating the next tile and calling
:func:`takeiteasy.baselines.exact_tail.optimal_value` on the resulting board.
The board-with-tile-placed comes from the network's **own** play, so the samples
are in-distribution (random play produces broken, unrepresentative boards).

Because ``optimal_value`` is exponentially expensive, labels are only collected
once the board is small (default 3 or 4 empty cells *after* the candidate
placement), where each label costs 4-200 ms.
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
from takeiteasy.az.selfplay import SelfPlayConfig, select_actions
from takeiteasy.baselines.exact_tail import optimal_value
from takeiteasy.numpy_batch import BatchGame

__all__ = ["collect_child_labels", "fine_tune", "load_net", "save_net"]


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
            "best_score": meta.get("val_score"),
            "distilled": meta,
        },
        path,
    )


def _expected_after_placement(
    board: np.ndarray, bag: list[int], hand: int
) -> float:
    """``V(child)``: expected optimal score after ``hand`` sits on the child board.

    ``board`` already contains the placed tile; ``bag`` excludes ``hand`` (the
    child's bag).  Averages :func:`optimal_value` over the uniform next draw.
    """
    if not bag:
        from takeiteasy.scoring import score_lines

        return float(score_lines(board).sum())
    total = 0.0
    for tile in bag:
        rest = [t for t in bag if t != tile]
        total += optimal_value(board, rest, int(tile))
    return total / len(bag)


def child_observations(
    boards: np.ndarray, bag: np.ndarray, hand: np.ndarray
) -> np.ndarray:
    """Observations for child boards (batch), matching the lookahead encoding."""
    from takeiteasy.numpy_batch import observation_from_parts

    empties = (boards == -1).sum(axis=1).astype(np.int64)
    return observation_from_parts(boards, bag, hand, empties)


def collect_anchor_states(
    ref: PolicyValueNet,
    games: int = 512,
    min_empties: int = 5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Mid/deep-game self-play states to anchor the value head.

    Fine-tuning on tail labels alone lets the head drift on the deep states the
    lookahead visits billions of times; these unlabelled anchors are combined
    with a soft-target loss towards the reference net's predictions.  Only states
    with **at least** ``min_empties`` empty cells are kept, so the anchor does not
    conflict with the exact tail labels (which cover the shallow depths).
    """
    from takeiteasy.az.selfplay import SelfPlayBatch

    ref.eval()
    batch = SelfPlayBatch(
        ref, SelfPlayConfig(lookahead=True, temperature=0.0, max_candidates=6, seed=seed)
    )
    data = batch.run(games)
    obs = data["obs"].astype(np.float32)
    empties = np.rint(obs[:, -1] * 19).astype(np.int64)
    keep = empties >= min_empties
    obs = obs[keep]
    with torch.no_grad():
        _, value = ref(torch.from_numpy(obs))
    return {"obs": obs, "value": value.numpy().astype(np.float32)}


def collect_child_labels(
    net: PolicyValueNet,
    games: int,
    child_empties: set[int],
    max_per_depth: int = 3000,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Play with ``net`` and label child boards with the exact continuation value."""
    net.eval()
    config = SelfPlayConfig(lookahead=True, temperature=0.0, max_candidates=6, seed=seed)
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    value_list: list[float] = []
    depth_list: list[int] = []
    counts = {d: 0 for d in child_empties}
    start = time.perf_counter()

    def need_more() -> bool:
        return any(counts[d] < max_per_depth for d in child_empties)

    rounds = 0
    while need_more():
        rounds += 1
        game = BatchGame(games, rng=np.random.default_rng(int(rng.integers(1 << 30))))
        while not game.done:
            child_empties_now = int(game.mask()[0].sum()) - 1
            if child_empties_now in child_empties and counts[child_empties_now] < max_per_depth:
                # For every game, every still-legal placement gives a child board.
                from takeiteasy.numpy_batch import observation_from_parts

                legal = game.mask()
                for i in range(game.n):
                    if counts[child_empties_now] >= max_per_depth:
                        continue
                    hand = int(game.hand[i])
                    for cell in np.flatnonzero(legal[i]):
                        board = game.boards[i].copy()
                        board[cell] = hand
                        bag = [int(t) for t in np.flatnonzero(game.bag[i]) if t != hand]
                        value = _expected_after_placement(board, bag, hand)
                        obs = observation_from_parts(
                            board[None, :], game.bag[i][None, :],
                            np.array([hand]), np.array([child_empties_now]),
                        )[0]
                        obs_list.append(obs.astype(np.float32))
                        value_list.append(value)
                        depth_list.append(child_empties_now)
                        counts[child_empties_now] += 1
                    if counts[child_empties_now] >= max_per_depth:
                        break
            actions, _, _ = select_actions(net, game, config)
            game.place(actions)
        if verbose and rounds % 20 == 0:
            print(f"  {counts} ({len(value_list)} labels)")

    if verbose:
        elapsed = time.perf_counter() - start
        print(f"  collected {len(value_list)} child labels in {elapsed:.1f}s ({counts})")

    return {
        "obs": np.stack(obs_list),
        "value": np.array(value_list, dtype=np.float32),
        "depth": np.array(depth_list, dtype=np.int64),
    }


def fine_tune(
    net: PolicyValueNet,
    data: dict[str, np.ndarray],
    anchor: dict[str, np.ndarray] | None = None,
    steps: int = 4000,
    batch_size: int = 256,
    lr: float = 3e-4,
    anchor_weight: float = 1.0,
    value_head_only: bool = True,
    val_fraction: float = 0.2,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, float]:
    """Supervised fine-tune of the value head on exact child values.

    ``anchor`` optionally holds unlabelled mid-game states together with the
    **reference** net's predictions; a soft-target MSE towards those predictions
    is added so the head cannot drift away from the deep-state values the search
    relies on.  This is the fix for the naive fine-tune that overfit the tail and
    regressed overall strength.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = data["obs"].shape[0]
    order = rng.permutation(n)
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = order[:n_val], order[n_val:]

    xt = torch.from_numpy(data["obs"][train_idx])
    yt = torch.from_numpy(data["value"][train_idx] / NET_OUTPUT_SCALE)
    xv = torch.from_numpy(data["obs"][val_idx])
    yv = torch.from_numpy(data["value"][val_idx])

    net.eval()
    with torch.no_grad():
        _, pred0 = net(xv)
    rmse0 = float(torch.sqrt(torch.mean((pred0 - yv) ** 2)))
    bias0 = float(torch.mean(pred0 - yv))

    if value_head_only:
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
            _, avalue = net(anchor_x[aidx])
            loss = loss + anchor_weight * nn.functional.mse_loss(
                avalue / NET_OUTPUT_SCALE, anchor_y[aidx]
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
    bias = float(torch.mean(pred - yv))
    stats = {
        "val_rmse_before": rmse0,
        "val_bias_before": bias0,
        "val_rmse": rmse,
        "val_bias": bias,
    }
    if verbose:
        print(
            f"  validation value RMSE {rmse0:.2f} -> {rmse:.2f} points "
            f"(bias {bias0:+.2f} -> {bias:+.2f})"
        )
    return stats


def evaluate_scores(net: PolicyValueNet, sequences: np.ndarray) -> np.ndarray:
    from takeiteasy.az.evolution import EvolutionConfig, evaluate_net

    return evaluate_net(net, sequences, EvolutionConfig(eval_games=len(sequences)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Distil exact child values into a net")
    parser.add_argument("--checkpoint", default="checkpoints/evolution_v2/best.pt")
    parser.add_argument("--out", default="checkpoints/distilled/best.pt")
    parser.add_argument("--depths", default="2,3")
    parser.add_argument("--per-depth", type=int, default=3000)
    parser.add_argument("--selfplay-games", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--anchor-games", type=int, default=512)
    parser.add_argument("--anchor-min-empties", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bench-episodes", type=int, default=1000)
    parser.add_argument("--bench-seed", type=int, default=424242)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    depths = {int(x) for x in args.depths.split(",")}

    net = load_net(args.checkpoint)
    print(f"collecting exact child labels (child depths {sorted(depths)}) ...")
    data = collect_child_labels(
        net, games=args.selfplay_games, child_empties=depths,
        max_per_depth=args.per_depth, seed=args.seed,
    )
    print(f"dataset: {data['obs'].shape[0]} states, value mean {data['value'].mean():.1f}")

    anchor = None
    if args.anchor_weight > 0:
        print("collecting mid-game anchor states from the reference net ...")
        anchor = collect_anchor_states(
            net, games=args.anchor_games, min_empties=args.anchor_min_empties, seed=args.seed
        )
        print(
            f"  {anchor['obs'].shape[0]} anchor states "
            f"(>= {args.anchor_min_empties} empty cells)"
        )
    print("fine-tuning value head ...")
    stats = fine_tune(
        net, data, anchor=anchor, steps=args.steps, lr=args.lr,
        anchor_weight=args.anchor_weight, seed=args.seed,
    )

    from takeiteasy.eval.benchmark import make_sequences

    sequences = np.array(
        make_sequences(args.bench_episodes, seed=args.bench_seed), dtype=np.int64
    )
    print("benchmarking ...")
    scores = evaluate_scores(net, sequences)
    print(f"points/round (net speed): {scores.mean():.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": args.checkpoint,
        "depths": sorted(depths),
        "per_depth": args.per_depth,
        "steps": args.steps,
        "lr": args.lr,
        "anchor_weight": args.anchor_weight,
        "anchor_games": args.anchor_games,
        "val_score": float(scores.mean()),
        **stats,
    }
    save_net(net, out, meta)
    (out.parent / "distill.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
