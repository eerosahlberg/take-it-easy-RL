"""Command-line entry points: ``tie-play``, ``tie-bench``, ``tie-train``, ``tie-league``."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .board import N_CELLS
from .game import GameState
from .render import render_board, render_score_breakdown

__all__ = [
    "play_main",
    "bench_main",
    "train_main",
    "evolve_main",
    "league_main",
    "render_move_options",
]


# --------------------------------------------------------------------- play
def render_move_options(state: GameState) -> str:
    """List the empty cells with one-ply optimistic-score gains."""
    from .baselines.greedy_policy import placement_scores

    assert state.current is not None
    scores = placement_scores(state.cells, state.current)
    lines = []
    for cell in np.flatnonzero(np.isfinite(scores)):
        lines.append(f"  cell {int(cell):2d}: gain {scores[cell]:+6.1f}")
    return "\n".join(lines)


def play_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play one round of Take It Easy")
    parser.add_argument("--seed", type=int, default=None, help="draw seed")
    parser.add_argument("--agent", default="human", help="human, greedy or a checkpoint path")
    parser.add_argument("--hints", action="store_true", help="show one-ply gain hints")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)
    color = not args.no_color

    if args.agent == "human":
        agent = None
    elif args.agent == "greedy":
        from .baselines import GreedyAgent

        agent = GreedyAgent()
    else:
        from .az.agent import NeuralAgent

        agent = NeuralAgent.load(args.agent)

    state = GameState.new(seed=args.seed)
    while not state.done:
        print()
        print(render_board(state.cells, current=state.current, color=color))
        if args.hints:
            print()
            print(render_move_options(state))
        if agent is not None:
            cell = int(agent.act(state))
            print(f"\n{agent.name} plays cell {cell}")
            state.place(cell)
            continue
        legal = state.legal_actions()
        while True:
            raw = input("\ncell index (0-18), 'h' for hints, 'q' to quit: ").strip()
            if raw in {"q", "quit"}:
                print("aborted")
                return 1
            if raw in {"h", "hint"}:
                print(render_move_options(state))
                continue
            try:
                cell = int(raw)
            except ValueError:
                print("enter a number")
                continue
            if not (0 <= cell < N_CELLS) or not legal[cell]:
                print("illegal cell")
                continue
            break
        state.place(cell)

    print()
    print(render_board(state.cells, color=color))
    print()
    print(render_score_breakdown(state.cells))
    print(f"\nfinal score: {state.score()}")
    return 0


# -------------------------------------------------------------------- bench
def bench_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark agents on shared draws")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="neural checkpoint path (default: checkpoints/best.pt if it exists)",
    )
    parser.add_argument(
        "--agents",
        default="random,greedy,neural",
        help="comma separated: random, greedy, neural, expectimax, mcts",
    )
    parser.add_argument(
        "--slow",
        action="store_true",
        help="allow the expensive reference agents (expectimax, mcts); "
        "roughly 1000x slower per game",
    )
    parser.add_argument(
        "--endgame-limit",
        type=int,
        default=0,
        help="for the neural agent: solve the last N moves exactly (0 = off)",
    )
    parser.add_argument(
        "--search-depth",
        type=int,
        default=1,
        help="neural agent expectimax depth (1 = one-ply lookahead)",
    )
    parser.add_argument("--search-width", type=int, default=4)
    args = parser.parse_args(argv)

    from .baselines import GreedyAgent, RandomAgent
    from .eval.benchmark import make_sequences, run_benchmark, summary

    builders = {
        "random": lambda: RandomAgent(seed=args.seed),
        "greedy": lambda: GreedyAgent(),
    }
    if args.checkpoint or args.agents.count("neural"):
        from .az.agent import NeuralAgent

        path = args.checkpoint or "checkpoints/best.pt"
        try:
            builders["neural"] = lambda: NeuralAgent.load(
                path,
                endgame_limit=args.endgame_limit,
                search_depth=args.search_depth,
                search_width=args.search_width,
            )
        except FileNotFoundError:
            print(f"no checkpoint at {path!r}; skipping neural agent", file=sys.stderr)
    if args.slow:
        from .baselines import ExpectimaxAgent, MCTSAgent
        from .baselines.mcts_policy import MCTSConfig

        builders["expectimax"] = lambda: ExpectimaxAgent(depth=1, sample_tiles=4, seed=args.seed)
        builders["mcts"] = lambda: MCTSAgent(MCTSConfig(simulations=50), seed=args.seed)

    sequences = make_sequences(args.episodes, seed=args.seed)
    results = []
    for name in args.agents.split(","):
        name = name.strip()
        if name not in builders:
            print(f"unknown agent {name!r}; skipping", file=sys.stderr)
            continue
        results.append(run_benchmark(builders[name](), sequences, name=name))
    print(summary(results))
    return 0


# -------------------------------------------------------------------- train
def train_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the policy/value network")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--games", type=int, default=20000, help="self-play games per iteration")
    parser.add_argument("--steps", type=int, default=800, help="gradient steps per iteration")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-games", type=int, default=512)
    parser.add_argument(
        "--endgame-limit",
        type=int,
        default=0,
        help="play the last N moves with the exact solver (0 = off)",
    )
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    import torch

    from .az.trainer import TrainConfig, Trainer

    torch.set_num_threads(args.threads)
    config = TrainConfig(
        iterations=args.iterations,
        games_per_iter=args.games,
        train_steps_per_iter=args.steps,
        hidden=args.hidden,
        depth=args.depth,
        lr=args.lr,
        eval_games=args.eval_games,
        endgame_limit=args.endgame_limit,
        out_dir=args.out,
        seed=args.seed,
    )
    Trainer(config).run()
    return 0


# ------------------------------------------------------------------ evolve
def evolve_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evolutionary population training: networks compete and "
        "offspring improve from the best"
    )
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--population", type=int, default=6, help="individuals per generation")
    parser.add_argument("--elites", type=int, default=2, help="survivors carried over unchanged")
    parser.add_argument(
        "--children", type=int, default=2, help="offspring produced per elite"
    )
    parser.add_argument("--games", type=int, default=6000, help="self-play games per offspring")
    parser.add_argument("--steps", type=int, default=300, help="gradient steps per offspring")
    parser.add_argument(
        "--eval-games", type=int, default=256, help="shared rounds used for fitness"
    )
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--mutation-std", type=float, default=0.02)
    parser.add_argument("--fresh", type=int, default=0, help="random immigrants per generation")
    parser.add_argument(
        "--init-from",
        default=None,
        help="seed the population from this checkpoint (recommended)",
    )
    parser.add_argument("--init-std", type=float, default=0.01)
    parser.add_argument(
        "--endgame-limit",
        type=int,
        default=0,
        help="play the last N moves with the exact solver during fitness/self-play (0 = off)",
    )
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--out", default="checkpoints/evolution")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    import torch

    from .az.evolution import EvolutionConfig, EvolutionTrainer

    torch.set_num_threads(args.threads)
    config = EvolutionConfig(
        generations=args.generations,
        population_size=args.population,
        elite_count=args.elites,
        children_per_elite=args.children,
        selfplay_games=args.games,
        train_steps=args.steps,
        eval_games=args.eval_games,
        endgame_limit=args.endgame_limit,
        mutation_rate=args.mutation_rate,
        mutation_std=args.mutation_std,
        fresh_per_generation=args.fresh,
        init_from=args.init_from,
        init_std=args.init_std,
        hidden=args.hidden,
        depth=args.depth,
        out_dir=args.out,
        seed=args.seed,
    )
    EvolutionTrainer(config).run()
    return 0


# ------------------------------------------------------------------- league
def league_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shared-draw league with Elo")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints", nargs="*", default=[], help="checkpoint paths")
    args = parser.parse_args(argv)

    from .baselines import GreedyAgent, RandomAgent
    from .league import League

    agents = {"random": RandomAgent(seed=args.seed), "greedy": GreedyAgent()}
    for path in args.checkpoints:
        from .az.agent import NeuralAgent

        agents[path] = NeuralAgent.load(path, name=path)

    league = League(episodes=args.episodes, seed=args.seed)
    result = league.run(agents)
    print(result.summary())
    print()
    print(result.pairwise())
    print()
    print(league.elo.table())
    return 0
