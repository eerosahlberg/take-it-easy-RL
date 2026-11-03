"""Distil deeper-search targets into the network (expert iteration, deeper search).

The one-ply agent is capped by the *shallow* search it trains inside.  A deeper
expectimax scores far higher at play time (measured: depth-1 ~102, depth-2 ~129,
depth-3 ~131), but costs too much to run every decision.

This script moves the depth into a one-off training step, exactly as classic
expert iteration moves a slow expert into a fast policy:

1. play rounds with the **deeper** search (:mod:`takeiteasy.az.search`);
2. at each decision record the observation and the search's soft policy target
   (:func:`root_policy_target`);
3. train the network's policy head on those targets (the value head keeps the
   realised-score target);
4. evaluate the retrained net at **one-ply** -- it should inherit part of the
   search's strength without paying its cost.

Applied repeatedly, each pass lets a cheap 1-ply net approach the deeper search,
and the deeper search can then be run on top of the improved net.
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
from takeiteasy.az.search import SearchConfig, expectimax_values, root_policy_target
from takeiteasy.game import GameState, random_draw_sequence
from takeiteasy.numpy_batch import observation_from_parts

__all__ = ["collect_search_data", "train_on_search_data", "load_net", "save_net"]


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
            "distilled_search": meta,
        },
        path,
    )


def collect_search_data(
    net: PolicyValueNet,
    games: int,
    search: SearchConfig,
    temperature: float = 4.0,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Play ``games`` rounds with deeper search, recording targets."""
    net.eval()
    obs_list: list[np.ndarray] = []
    policy_list: list[np.ndarray] = []
    scores: list[float] = []
    start = time.perf_counter()
    for g in range(games):
        state = GameState.new(draw_sequence=random_draw_sequence(seed=seed + g))
        while not state.done:
            bag_bits = state.in_bag.copy()
            bag_bits[state.current] = False
            target = root_policy_target(
                net,
                state.cells,
                bag_bits,
                int(state.current),
                SearchConfig(
                    depth=search.depth,
                    width=search.width,
                    temperature=temperature,
                    chance_samples=search.chance_samples,
                    seed=seed + g,
                ),
            )
            obs = observation_from_parts(
                state.cells[None, :],
                state.in_bag[None, :],
                np.array([int(state.current)]),
                np.array([state.placements_left]),
            )[0]
            obs_list.append(obs.astype(np.float32))
            policy_list.append(target.astype(np.float32))
            action = int(target.argmax())
            state.place(action)
        scores.append(float(state.score()))
        if verbose and (g + 1) % 10 == 0:
            print(f"  {g + 1}/{games} games ({time.perf_counter() - start:.0f}s)")
    score_arr = np.array(scores, dtype=np.float32)
    n_steps = len(policy_list) // games
    value_arr = np.repeat(score_arr, n_steps)
    if verbose:
        print(
            f"  collected {len(obs_list)} samples from {games} games "
            f"(mean score while searching {score_arr.mean():.1f}) in "
            f"{time.perf_counter() - start:.0f}s"
        )
    return {
        "obs": np.stack(obs_list),
        "policy": np.stack(policy_list),
        "value": value_arr,
    }


def train_on_search_data(
    net: PolicyValueNet,
    data: dict[str, np.ndarray],
    steps: int = 4000,
    batch_size: int = 512,
    lr: float = 5e-4,
    policy_weight: float = 1.0,
    value_weight: float = 0.3,
    policy_head_only: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> float:
    """Train the net on recorded search targets; returns the final loss.

    With ``policy_head_only`` only the policy-head parameters are updated, so the
    (already good) trunk and value head are preserved -- training everything on a
    few hundred states destroys the value head and *reduces* one-ply strength.
    """
    torch.manual_seed(seed)
    obs = torch.from_numpy(data["obs"])
    target_policy = torch.from_numpy(data["policy"])
    target_value = torch.from_numpy(data["value"] / NET_OUTPUT_SCALE)
    n = obs.shape[0]
    batch = min(batch_size, n)
    if policy_head_only:
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        for parameter in net.policy_head.parameters():
            parameter.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    generator = torch.Generator().manual_seed(seed)
    net.train()
    loss_value = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), generator=generator)
        logits, value = net(obs[idx])
        log_probs = torch.log_softmax(logits, dim=-1)
        policy_loss = -(target_policy[idx] * log_probs).sum(dim=-1).mean()
        loss = policy_weight * policy_loss
        if value_weight > 0:
            value_loss = nn.functional.mse_loss(
                value / NET_OUTPUT_SCALE, target_value[idx]
            )
            loss = loss + value_weight * value_loss
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        optimiser.step()
        schedule.step()
        loss_value = float(loss.detach())
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    if verbose:
        print(f"  final loss {loss_value:.4f}")
    return loss_value


def evaluate(net: PolicyValueNet, sequences: np.ndarray, search: SearchConfig) -> np.ndarray:
    net.eval()
    scores = np.empty(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        state = GameState.new(draw_sequence=tuple(int(t) for t in seq))
        while not state.done:
            bag_bits = state.in_bag.copy()
            bag_bits[state.current] = False
            values = expectimax_values(
                net, state.cells, bag_bits, int(state.current), search
            )
            state.place(int(values.argmax()))
        scores[i] = state.score()
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Distil deeper-search targets into a net")
    parser.add_argument("--checkpoint", default="checkpoints/evolution_v2/best.pt")
    parser.add_argument("--out", default="checkpoints/search_distilled/best.pt")
    parser.add_argument("--search-depth", type=int, default=2)
    parser.add_argument("--search-width", type=int, default=4)
    parser.add_argument("--chance-samples", type=int, default=0)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=5e-4)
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
    one_ply = SearchConfig(depth=1, width=4)
    deep = SearchConfig(
        depth=args.search_depth, width=args.search_width, chance_samples=args.chance_samples
    )

    net = load_net(args.checkpoint)
    print("baseline one-ply ...")
    before = evaluate(net, sequences, one_ply)
    print(f"  one-ply before: {before.mean():.1f}")

    print(f"collecting depth-{args.search_depth} search targets ...")
    data = collect_search_data(net, args.games, deep, seed=args.seed)
    print("training ...")
    train_on_search_data(net, data, steps=args.steps, lr=args.lr, seed=args.seed)

    print("evaluating ...")
    after = evaluate(net, sequences, one_ply)
    print(f"  one-ply after : {after.mean():.1f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": args.checkpoint,
        "search_depth": args.search_depth,
        "search_width": args.search_width,
        "games": args.games,
        "steps": args.steps,
        "lr": args.lr,
        "eval_one_ply_before": float(before.mean()),
        "eval_one_ply": float(after.mean()),
    }
    save_net(net, out, meta)
    (out.parent / "distill.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
