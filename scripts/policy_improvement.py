"""Policy improvement: teach the prior what a *deep* search would prefer.

The play-time search is saturated at depth-2 width-6 because **width is pruned by
the policy prior**, and wider search *hurts* (`w6 > w10 > w14`): past the top few
cells the prior ranks candidates so poorly that the value head mis-selects them.
The prior is the bottleneck, not the depth or the value head.

This script attacks the prior directly, the way AlphaZero does but keeping the
search depth fixed:

1. play self-play with the champion to collect states on the deployment
   distribution;
2. label each state with the soft policy of a **deeper / wider** search
   (:func:`takeiteasy.az.search.batched_root_values`, vectorised so thousands of
   states are labelled per forward pass);
3. fine-tune **only the policy head** on those targets (the trunk and value head,
   which play inside the search, are frozen -- training them on a small set
   destroys strength, as ``distill_search.py`` showed);
4. benchmark the same depth-2 search before/after, including at a **wider** width,
   where a better prior should show up most.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from takeiteasy.az.net import PolicyValueNet
from takeiteasy.az.search import SearchConfig, batched_root_values
from takeiteasy.az.selfplay import SelfPlayConfig, select_actions
from takeiteasy.numpy_batch import BatchGame
from takeiteasy.tiles import N_TILES_PER_ROUND

__all__ = ["collect_states", "search_targets", "fine_tune_policy", "load_net", "save_net"]


def load_net(path: str | Path) -> PolicyValueNet:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    net = PolicyValueNet(
        input_size=cfg["input_size"],
        hidden=cfg["hidden"],
        depth=cfg["depth"],
        n_quantiles=cfg.get("n_quantiles", 1),
    )
    net.load_state_dict(payload["state_dict"])
    return net


def save_net(net: PolicyValueNet, path: str | Path, meta: dict) -> None:
    torch.save(
        {
            "state_dict": net.state_dict(),
            "config": {
                "hidden": _infer(net, "hidden"),
                "depth": _infer(net, "depth"),
                "input_size": net.input_size,
                "n_quantiles": getattr(net, "n_quantiles", 1),
            },
            "best_score": meta.get("score_after"),
            "policy_improved": meta,
        },
        path,
    )


def _infer(net: PolicyValueNet, what: str) -> int:
    if what == "hidden":
        for module in net.trunk:
            if isinstance(module, nn.Linear):
                return module.out_features
    return sum(1 for m in net.trunk if isinstance(m, nn.Linear))


@torch.no_grad()
def collect_states(net: PolicyValueNet, games: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Self-play ``games`` rounds, recording the raw state parts at every decision."""
    net.eval()
    game = BatchGame(games, seed=seed)
    config = SelfPlayConfig(lookahead=True, temperature=0.0, max_candidates=6, seed=seed)
    boards, bags, hands, left = [], [], [], []
    for _ in range(N_TILES_PER_ROUND):
        boards.append(game.boards.copy())
        bags.append(game.bag.copy())
        hands.append(game.hand.copy())
        left.append(game.left.copy())
        actions, _, _ = select_actions(net, game, config)
        game.place(actions)
    scores = game.scores().astype(np.float32)
    return {
        "boards": np.concatenate(boards),
        "bags": np.concatenate(bags),
        "hands": np.concatenate(hands),
        "left": np.concatenate(left),
        "scores": np.repeat(scores, N_TILES_PER_ROUND),  # step-major layout
    }


@torch.no_grad()
def search_targets(
    net: PolicyValueNet,
    states: dict[str, np.ndarray],
    config: SearchConfig,
    temperature: float = 4.0,
    chunk: int = 64,
    verbose: bool = True,
) -> np.ndarray:
    """Soft policy targets ``(n, 19)`` from a deeper/wider search over each state."""
    net.eval()
    n = states["boards"].shape[0]
    target = np.zeros((n, 19), dtype=np.float32)
    start = time.perf_counter()
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        values = batched_root_values(
            net,
            states["boards"][sl],
            states["bags"][sl],
            states["hands"][sl],
            states["left"][sl],
            config,
        )
        # Only empty cells are legal placements; ``batched_root_values`` may score
        # an occupied cell near the endgame (fewer empties than ``width``).
        finite = np.isfinite(values) & (states["boards"][sl] == -1)
        best = np.where(finite, values, -np.inf).max(axis=1, keepdims=True)
        weights = np.where(finite, np.exp((values - best) / max(temperature, 1e-3)), 0.0)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        target[sl] = weights
        if verbose and (s // chunk) % 10 == 0:
            print(f"  labelled {min(s + chunk, n)}/{n} ({time.perf_counter() - start:.0f}s)")
    return target


def fine_tune_policy(
    net: PolicyValueNet,
    states: dict[str, np.ndarray],
    targets: np.ndarray,
    steps: int = 4000,
    batch_size: int = 512,
    lr: float = 5e-4,
    seed: int = 0,
    verbose: bool = True,
) -> float:
    """Update **only the policy head** toward the search targets."""
    from takeiteasy.numpy_batch import observation_from_parts

    obs = torch.from_numpy(
        observation_from_parts(states["boards"], states["bags"], states["hands"], states["left"])
    )
    legal = torch.from_numpy(states["boards"] == -1)
    target = torch.from_numpy(targets)
    n = obs.shape[0]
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
        idx = torch.randint(0, n, (min(batch_size, n),), generator=generator)
        logits, _ = net(obs[idx])
        logits = logits.masked_fill(~legal[idx], -1e9)
        log_probs = torch.log_softmax(logits, dim=-1)
        loss = -(target[idx] * log_probs).sum(dim=-1).mean()
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        optimiser.step()
        schedule.step()
        loss_value = float(loss.detach())
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    if verbose:
        print(f"  final policy loss {loss_value:.4f}")
    return loss_value


def _eval(net, sequences, depth, width, endgame=0):
    from takeiteasy.az.agent import NeuralAgent
    from takeiteasy.eval.benchmark import run_benchmark

    agent = NeuralAgent(net=net, search_depth=depth, search_width=width, endgame_limit=endgame)
    return run_benchmark(agent, sequences, name="agent")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Improve the policy prior with deep-search targets"
    )
    parser.add_argument("--checkpoint", default="checkpoints/quantile_curriculum/best.pt")
    parser.add_argument("--out", default="checkpoints/policy_improved/best.pt")
    parser.add_argument(
        "--games", type=int, default=1600, help="self-play rounds to collect states"
    )
    parser.add_argument("--target-depth", type=int, default=2)
    parser.add_argument("--target-width", type=int, default=8, help="wider than play width")
    parser.add_argument("--target-temperature", type=float, default=4.0)
    parser.add_argument("--chunk", type=int, default=64, help="states per labelling batch (memory)")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--play-depth", type=int, default=2)
    parser.add_argument("--play-width", type=int, default=6)
    parser.add_argument("--wide-width", type=int, default=10)
    parser.add_argument("--bench-episodes", type=int, default=120)
    parser.add_argument("--bench-seed", type=int, default=2024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    from takeiteasy.eval.benchmark import make_sequences

    sequences = make_sequences(args.bench_episodes, seed=args.bench_seed)
    net = load_net(args.checkpoint)
    net.eval()

    def bench(tag):
        # Per-game play is fastest single-threaded; batched label/collect uses more.
        torch.set_num_threads(1)
        a = _eval(net, sequences, args.play_depth, args.play_width)
        b = _eval(net, sequences, args.play_depth, args.wide_width)
        print(
            f"  {tag}: d{args.play_depth}w{args.play_width} mean {a.mean:6.2f} std {a.std:5.2f} "
            f"p10 {a.percentile(10):4.0f} | w{args.wide_width} mean {b.mean:6.2f}"
        )
        return float(a.mean), float(b.mean)

    print("baseline ...")
    before6, before10 = bench("before")

    torch.set_num_threads(args.threads)
    print(f"collecting {args.games} self-play rounds ...")
    states = collect_states(net, args.games, seed=args.seed)
    print(f"  {states['boards'].shape[0]} states")
    print(f"labelling with depth-{args.target_depth} width-{args.target_width} search targets ...")
    targets = search_targets(
        net,
        states,
        SearchConfig(depth=args.target_depth, width=args.target_width, seed=args.seed),
        temperature=args.target_temperature,
        chunk=args.chunk,
    )
    print("fine-tuning policy head ...")
    loss = fine_tune_policy(net, states, targets, steps=args.steps, lr=args.lr, seed=args.seed)

    print("after ...")
    after6, after10 = bench("after")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": args.checkpoint,
        "games": args.games,
        "target_depth": args.target_depth,
        "target_width": args.target_width,
        "steps": args.steps,
        "lr": args.lr,
        "policy_loss": loss,
        "mean_w6_before": before6,
        "mean_w6_after": after6,
        "mean_w10_before": before10,
        "mean_w10_after": after10,
        "score_after": after6,
    }
    save_net(net, out, meta)
    (out.parent / "policy_improvement.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
