"""Command-line entry points: ``tie-play``, ``tie-bench``, ``tie-train``, ``tie-league``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    "match_main",
    "visualize_main",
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
    parser.add_argument(
        "--search-chance-samples",
        type=int,
        default=0,
        help="draws sampled per chance node beyond the root (0 = exact; needed for depth>=3)",
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=0.0,
        help="neural agent risk adjustment (0 = mean, >0 = lower tail / consistency)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=0,
        help="if >1, also report match-level stats over this many rounds per match",
    )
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
                search_chance_samples=args.search_chance_samples,
                risk=args.risk,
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
    if args.rounds > 1 and results:
        from .eval.match import match_head_to_head, match_stats, match_summary

        print()
        print(f"match-level stats ({args.rounds} rounds per match):")
        print(match_summary([match_stats(r, rounds=args.rounds) for r in results]))
        reference = results[0]
        for other in results[1:]:
            h2h = match_head_to_head(other, reference, rounds=args.rounds)
            print(
                f"  {other.name} vs {reference.name}: "
                f"win {h2h['wins']:.3f} loss {h2h['losses']:.3f} tie {h2h['ties']:.3f} | "
                f"margin {h2h['mean_margin']:+6.2f} (worst {h2h['worst_margin']:+.0f})"
            )
    return 0


# -------------------------------------------------------------------- train
def train_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the policy/value network")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--games", type=int, default=20000, help="self-play games per iteration")
    parser.add_argument("--steps", type=int, default=800, help="gradient steps per iteration")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument(
        "--arch",
        default="mlp",
        choices=["mlp", "relational", "relational_attn"],
        help="network architecture (relational = graph prior over cells/lines)",
    )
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
    parser.add_argument(
        "--n-quantiles",
        type=int,
        default=1,
        help="distributional value head: number of score quantiles (1 = scalar)",
    )
    parser.add_argument(
        "--value-loss",
        default="mse",
        choices=["mse", "quantile"],
        help="value-head loss (quantile requires --n-quantiles > 1)",
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=0.0,
        help="risk adjustment used during self-play (0 = mean, >0 = lower tail)",
    )
    parser.add_argument(
        "--risk-start",
        type=float,
        default=None,
        help="if set, anneal risk linearly from this value to --risk over training",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="warm-start the network from this checkpoint",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=4,
        help="self-play lookahead/target width: score this many top-prior cells",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=6.0,
        help="temperature (score points) of the self-play policy target (higher = softer)",
    )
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
        arch=args.arch,
        lr=args.lr,
        eval_games=args.eval_games,
        endgame_limit=args.endgame_limit,
        out_dir=args.out,
        seed=args.seed,
        n_quantiles=args.n_quantiles,
        value_loss=args.value_loss,
        risk=args.risk,
        risk_start=args.risk_start,
        max_candidates=args.max_candidates,
        policy_temperature=args.policy_temperature,
    )
    trainer = Trainer(config)
    if args.init_from:
        _warm_start(trainer, args.init_from)
    trainer.run()
    return 0


def _warm_start(trainer, path: str) -> None:
    """Copy trunk/policy weights (and broadcast a scalar value head to quantiles)."""
    import torch

    from .az.net import net_from_config

    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload["config"]
    if saved.get("arch", "mlp") != trainer.net.arch:
        print(
            f"warm-start arch {saved.get('arch', 'mlp')!r} != {trainer.net.arch!r}; "
            "skipping warm start",
            file=sys.stderr,
        )
        return
    if (
        saved.get("hidden") != trainer.config.hidden
        or saved.get("depth") != trainer.config.depth
    ):
        print(
            f"warm-start architecture {saved.get('hidden')}x{saved.get('depth')} "
            f"!= {trainer.config.hidden}x{trainer.config.depth}; skipping warm start",
            file=sys.stderr,
        )
        return
    source = net_from_config(saved)
    source.load_state_dict(payload["state_dict"])
    target = trainer.net.state_dict()
    for key, tensor in source.state_dict().items():
        if key not in target:
            continue
        if target[key].shape == tensor.shape:
            target[key].copy_(tensor)
        elif key.startswith("value_head"):
            # Broadcast a scalar value head into every quantile output.
            try:
                target[key].copy_(tensor.expand_as(target[key]))
            except RuntimeError:  # pragma: no cover - shape mismatch, leave as is
                pass
    trainer.net.load_state_dict(target)
    if payload.get("best_score") is not None:
        trainer.best_score = float(payload["best_score"])
    print(f"warm-started from {path} (best_score {payload.get('best_score')})")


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


# -------------------------------------------------------------------- match
def match_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Match-level comparison: win rate over N-round matches (who wins, "
        "not just who averages more)"
    )
    parser.add_argument(
        "--episodes", type=int, default=400, help="total rounds (multiple of --rounds)"
    )
    parser.add_argument("--rounds", type=int, default=4, help="rounds per match")
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--agents", default="greedy,neural")
    parser.add_argument(
        "--checkpoints", nargs="*", default=[], help="paths to score as separate agents"
    )
    parser.add_argument("--risk", type=float, default=0.0)
    parser.add_argument("--search-depth", type=int, default=1)
    parser.add_argument("--search-width", type=int, default=4)
    parser.add_argument("--search-chance-samples", type=int, default=0)
    parser.add_argument("--endgame-limit", type=int, default=0)
    parser.add_argument(
        "--checkpoint", default=None, help="single neural checkpoint for the 'neural' agent"
    )
    parser.add_argument("--threads", type=int, default=1, help="torch intra-op threads")
    args = parser.parse_args(argv)

    import torch

    from .baselines import GreedyAgent, RandomAgent
    from .eval.benchmark import make_sequences, run_benchmark
    from .eval.match import match_head_to_head, match_stats, match_summary

    torch.set_num_threads(args.threads)

    builders = {
        "random": lambda: RandomAgent(seed=args.seed),
        "greedy": lambda: GreedyAgent(),
    }
    if args.checkpoint or "neural" in args.agents:
        from .az.agent import NeuralAgent

        path = args.checkpoint or "checkpoints/best.pt"
        builders["neural"] = lambda: NeuralAgent.load(
            path,
            risk=args.risk,
            search_depth=args.search_depth,
            search_width=args.search_width,
            search_chance_samples=args.search_chance_samples,
            endgame_limit=args.endgame_limit,
        )
    for path in args.checkpoints:
        from .az.agent import NeuralAgent

        builders[path] = (
            lambda p=path: NeuralAgent.load(
                p,
                name=p,
                risk=args.risk,
                search_depth=args.search_depth,
                search_width=args.search_width,
                search_chance_samples=args.search_chance_samples,
                endgame_limit=args.endgame_limit,
            )
        )

    sequences = make_sequences(args.episodes, seed=args.seed)
    results = []
    for name in args.agents.split(","):
        name = name.strip()
        if name not in builders:
            print(f"unknown agent {name!r}; skipping", file=sys.stderr)
            continue
        results.append(run_benchmark(builders[name](), sequences, name=name))

    print(match_summary([match_stats(r, rounds=args.rounds) for r in results]))
    print()
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            h2h = match_head_to_head(results[i], results[j], rounds=args.rounds)
            print(
                f"{results[i].name} vs {results[j].name}: "
                f"win {h2h['wins']:.3f} loss {h2h['losses']:.3f} tie {h2h['ties']:.3f} | "
                f"margin {h2h['mean_margin']:+6.2f} (p10 {h2h['p10_margin']:+.0f}, "
                f"worst {h2h['worst_margin']:+.0f})"
            )
    return 0


# --------------------------------------------------------------- visualize
def visualize_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Visualise agent performance: score distributions, match totals, "
        "head-to-head win rates and training curves (static PNG + interactive HTML)"
    )
    parser.add_argument("--episodes", type=int, default=200, help="shared rounds per agent")
    parser.add_argument("--rounds", type=int, default=4, help="rounds summed per match")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--agents",
        default="random,greedy",
        help="comma separated builtin agents: random, greedy",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        default=[],
        help="checkpoint paths to score as separate agents",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="optional display names for --checkpoints (same order)",
    )
    parser.add_argument("--search-depth", type=int, default=1)
    parser.add_argument("--search-width", type=int, default=4)
    parser.add_argument("--search-chance-samples", type=int, default=0)
    parser.add_argument("--endgame-limit", type=int, default=0)
    parser.add_argument("--risk", type=float, default=0.0)
    parser.add_argument(
        "--history",
        nargs="*",
        default=[],
        help="trainer history.json files to plot as learning curves",
    )
    parser.add_argument("--out", default="viz/performance", help="output path prefix")
    parser.add_argument(
        "--format",
        default="png",
        help="static report format: png, pdf, svg, ...",
    )
    parser.add_argument("--title", default="Take It Easy — agent performance")
    parser.add_argument("--threads", type=int, default=1, help="torch intra-op threads")
    parser.add_argument("--no-static", action="store_true", help="skip the matplotlib report")
    parser.add_argument("--no-html", action="store_true", help="skip the interactive HTML")
    args = parser.parse_args(argv)

    import torch

    from .baselines import GreedyAgent, RandomAgent
    from .eval.visualize import (
        collect_performance,
        load_history,
        save_report,
        summary_rows,
        write_html,
    )

    torch.set_num_threads(args.threads)

    agents: dict = {}
    for name in args.agents.split(","):
        name = name.strip()
        if not name:
            continue
        if name == "random":
            agents["random"] = RandomAgent(seed=args.seed)
        elif name == "greedy":
            agents["greedy"] = GreedyAgent()
        else:
            print(f"unknown agent {name!r}; skipping", file=sys.stderr)

    for index, path in enumerate(args.checkpoints):
        from .az.agent import NeuralAgent

        label = None
        if args.labels and index < len(args.labels):
            label = args.labels[index]
        else:
            label = Path(path).parent.name or Path(path).stem
        if label in agents:
            label = f"{label}#{index}"
        try:
            agents[label] = NeuralAgent.load(
                path,
                name=label,
                risk=args.risk,
                search_depth=args.search_depth,
                search_width=args.search_width,
                search_chance_samples=args.search_chance_samples,
                endgame_limit=args.endgame_limit,
            )
        except FileNotFoundError:
            print(f"no checkpoint at {path!r}; skipping", file=sys.stderr)

    if not agents:
        print("no agents to evaluate", file=sys.stderr)
        return 1

    print(f"evaluating {len(agents)} agents on {args.episodes} shared rounds ...")
    data = collect_performance(
        agents, episodes=args.episodes, seed=args.seed, rounds=args.rounds, progress=True
    )

    print()
    header = f"| {'agent':<20} | {'mean':>6} | {'std':>5} | {'p10':>4} | {'p90':>4} | {'max':>4} |"
    print(header)
    for row in summary_rows(data):
        print(
            f"| {row['name']:<20} | {row['mean']:6.1f} | {row['std']:5.1f} | "
            f"{row['p10']:4.0f} | {row['p90']:4.0f} | {row['max']:4.0f} |"
        )

    histories: dict[str, list[dict]] = {}
    for path in args.history:
        histories[Path(path).parent.name or Path(path).stem] = load_history(path)

    out = Path(args.out)
    if not args.no_static:
        written = save_report(
            data,
            out.with_suffix("." + args.format),
            title=args.title,
            histories=histories or None,
        )
        for kind, path in written.items():
            print(f"wrote {kind}: {path}")
    if not args.no_html:
        html_path = write_html(
            data, out.with_suffix(".html"), title=args.title, histories=histories or None
        )
        print(f"wrote html: {html_path}")
    return 0
