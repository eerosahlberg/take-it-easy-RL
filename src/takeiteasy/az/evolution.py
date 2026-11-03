"""Evolutionary population training for *Take It Easy*.

Instead of a single network improving itself in isolation, a **population** of
networks competes every generation:

1. every individual plays the *same* draw sequences, so fitness (points per
   round) is a clean, luck-free comparison;
2. the fittest individuals become **elites** and survive unchanged;
3. offspring are produced by **crossover** of two elites and then improved by
   self-play training against the elite's own policy;
4. a fraction of offspring are **mutants** (weight noise, no training) and a
   fresh random individual is injected, which keeps the population from
   collapsing onto one basin.

Why this suits *Take It Easy*: the game is single-agent, so "playing better"
means "scoring more on the same tiles".  A population gives an explicit,
unbiased estimate of whether a direction of change is genuinely better, which a
single self-play loop cannot do when it evaluates against itself.

The expensive reference agents (expectimax/MCTS) are never used here -- fitness
is computed with the cheap batched simulator at ~40k games/min.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..numpy_batch import BatchGame
from .net import NET_OUTPUT_SCALE, PolicyValueNet
from .selfplay import SelfPlayConfig, play_games, select_actions

__all__ = [
    "EvolutionConfig",
    "EvolutionTrainer",
    "Individual",
    "crossover",
    "mutate",
    "clone_network",
    "evaluate_net",
]


# ---------------------------------------------------------------------------
# network-level genetic operators
# ---------------------------------------------------------------------------
def clone_network(net: PolicyValueNet) -> PolicyValueNet:
    """An independent copy of ``net`` (same architecture, same weights)."""
    clone = PolicyValueNet(
        input_size=net.input_size,
        hidden=_infer_hidden(net),
        depth=_infer_depth(net),
    )
    clone.load_state_dict(copy.deepcopy(net.state_dict()))
    return clone


def _infer_hidden(net: PolicyValueNet) -> int:
    for module in net.trunk:
        if isinstance(module, nn.Linear):
            return module.out_features
    raise ValueError("cannot infer hidden size")  # pragma: no cover


def _infer_depth(net: PolicyValueNet) -> int:
    return sum(1 for module in net.trunk if isinstance(module, nn.Linear))


def crossover(
    first: PolicyValueNet,
    second: PolicyValueNet,
    alpha: float = 0.5,
    rng: np.random.Generator | None = None,
    per_layer: bool = True,
) -> PolicyValueNet:
    """Blend two networks into a child.

    With ``per_layer`` (the default) each tensor gets its own mixing weight, so
    the child can inherit whole features from either parent.  Uniform mixing
    (``per_layer=False``) is a plain average and is useful as a control.
    """
    rng = rng if rng is not None else np.random.default_rng()
    child = clone_network(first)
    child_state = child.state_dict()
    second_state = second.state_dict()
    with torch.no_grad():
        for key, tensor in child_state.items():
            mix = float(rng.uniform(0.15, 0.85)) if per_layer else alpha
            tensor.copy_(mix * tensor + (1.0 - mix) * second_state[key])
    return child


def mutate(net: PolicyValueNet, std: float, rng: np.random.Generator | None = None) -> None:
    """Add Gaussian noise to every weight in place."""
    if std <= 0:
        return
    generator = None
    if rng is not None:
        generator = torch.Generator().manual_seed(int(rng.integers(1 << 30)))
    with torch.no_grad():
        for parameter in net.parameters():
            noise = torch.randn(
                parameter.shape, generator=generator, dtype=parameter.dtype
            )
            parameter.add_(noise * std)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_net(
    net: PolicyValueNet, sequences: np.ndarray, config: EvolutionConfig
) -> np.ndarray:
    """Per-round scores of ``net`` on the shared ``sequences``."""
    net.eval()
    play_config = SelfPlayConfig(
        lookahead=config.lookahead,
        temperature=0.0,
        max_candidates=config.max_candidates,
        endgame_limit=config.endgame_limit,
        policy_temperature=config.policy_temperature,
    )
    results = []
    block_size = 512
    for start in range(0, len(sequences), block_size):
        block = sequences[start : start + block_size]
        game = BatchGame(len(block), sequences=block)
        while not game.done:
            actions, _, _ = select_actions(net, game, play_config)
            game.place(actions)
        results.append(game.scores())
    net.train()
    return np.concatenate(results)


# ---------------------------------------------------------------------------
# individuals and configuration
# ---------------------------------------------------------------------------
@dataclass
class Individual:
    """One member of the population."""

    net: PolicyValueNet
    name: str
    generation: int = 0
    origin: str = "seed"
    fitness: float = float("-inf")
    std: float = 0.0
    parents: tuple[str, ...] = ()

    def summary(self) -> dict:
        return {
            "name": self.name,
            "generation": self.generation,
            "origin": self.origin,
            "fitness": self.fitness,
            "std": self.std,
            "parents": list(self.parents),
        }


@dataclass
class EvolutionConfig:
    """Population size and evolutionary schedule."""

    generations: int = 15
    population_size: int = 6
    elite_count: int = 2
    children_per_elite: int = 2
    #: Self-play games used to train each offspring.
    selfplay_games: int = 6000
    train_steps: int = 300
    batch_size: int = 1024
    lr: float = 5e-4
    #: Rounds on which every individual is compared (shared sequences).
    eval_games: int = 256
    eval_seed: int = 12345
    hidden: int = 128
    depth: int = 2
    lookahead: bool = True
    max_candidates: int = 4
    #: Exact-optimal override when at most this many cells remain (0 = off).
    endgame_limit: int = 0
    policy_temperature: float = 6.0
    selfplay_temperature: float = 1.0
    #: Chance that an offspring is a mutant instead of a trained child.
    mutation_rate: float = 0.25
    mutation_std: float = 0.02
    #: Fresh random individuals per generation (diversity insurance).
    fresh_per_generation: int = 0
    #: Optional checkpoint to seed the whole population from.  Founding the
    #: population on an already-trained network avoids re-spending games on the
    #: early learning curve; diversity comes from the mutations applied to each
    #: seeded copy.
    init_from: str | None = None
    #: Weight-noise applied to the extra seeded copies (the first copy is exact).
    init_std: float = 0.01
    seed: int = 0
    out_dir: str = "checkpoints/evolution"
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [1, population_size)")
        if self.eval_games < 16:
            raise ValueError("eval_games too small for a meaningful fitness")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
class EvolutionTrainer:
    """Runs a generational population search over networks."""

    def __init__(self, config: EvolutionConfig | None = None):
        self.config = config or EvolutionConfig()
        self.rng = np.random.default_rng(self.config.seed)
        torch.manual_seed(self.config.seed)
        self.out_dir = Path(self.config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sequences = np.array(
            [
                self._sequence(self.config.eval_seed + i)
                for i in range(self.config.eval_games)
            ],
            dtype=np.int64,
        )
        self.population: list[Individual] = []
        self.best_fitness = float("-inf")
        self.best_name: str | None = None
        self._counter = 0

    # ---------------------------------------------------------------- helpers
    def _sequence(self, seed: int) -> list[int]:
        from ..game import random_draw_sequence

        return list(random_draw_sequence(seed=seed))

    def _next_name(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:03d}"

    def _new_individual(self, origin: str = "seed", generation: int = 0) -> Individual:
        net = PolicyValueNet(hidden=self.config.hidden, depth=self.config.depth)
        return Individual(
            net=net,
            name=self._next_name(origin),
            generation=generation,
            origin=origin,
        )

    # ------------------------------------------------------------- population
    def initialise(self) -> None:
        """Create the founding population.

        Without ``init_from`` the founders are independently seeded random
        networks.  With it, every founder is a copy of the given checkpoint; the
        first is exact and the rest are perturbed, so the population starts
        strong *and* diverse instead of replaying the early learning curve.
        """
        self.population = []
        path = self.config.init_from
        if path is None:
            for index in range(self.config.population_size):
                torch.manual_seed(self.config.seed + 1000 + index)
                self.population.append(self._new_individual("seed", generation=0))
            return

        payload = torch.load(path, map_location="cpu", weights_only=False)
        saved = payload["config"]
        for index in range(self.config.population_size):
            net = PolicyValueNet(
                input_size=saved["input_size"],
                hidden=saved["hidden"],
                depth=saved["depth"],
            )
            net.load_state_dict(payload["state_dict"])
            if index > 0:
                mutate(net, self.config.init_std, self.rng)
            self.population.append(
                Individual(
                    net=net,
                    name=self._next_name("warm"),
                    generation=0,
                    origin="warm",
                )
            )

    def evaluate_population(self) -> None:
        """Score every individual on the shared sequences."""
        for individual in self.population:
            scores = evaluate_net(individual.net, self.sequences, self.config)
            individual.fitness = float(scores.mean())
            individual.std = float(scores.std())

    def ranked(self) -> list[Individual]:
        return sorted(self.population, key=lambda ind: -ind.fitness)

    # ------------------------------------------------------------ offspring
    def _train_offspring(self, child: PolicyValueNet, data: dict[str, np.ndarray]) -> float:
        """Supervised update of ``child`` on ``data``; returns final loss."""
        optimiser = torch.optim.AdamW(
            child.parameters(), lr=self.config.lr, weight_decay=1e-4
        )
        obs = torch.from_numpy(data["obs"])
        target_policy = torch.from_numpy(data["policy"])
        target_value = torch.from_numpy(data["value"])
        mask = torch.from_numpy(data["mask"]).bool()
        n = obs.shape[0]
        batch = min(self.config.batch_size, n)
        loss_value = 0.0
        for _ in range(self.config.train_steps):
            idx = torch.randint(0, n, (batch,))
            logits, value = child(obs[idx])
            logits = logits.masked_fill(~mask[idx], -1e9)
            log_probs = torch.log_softmax(logits, dim=-1)
            policy_loss = -(target_policy[idx] * log_probs).sum(dim=-1).mean()
            value_loss = nn.functional.mse_loss(
                value / NET_OUTPUT_SCALE, target_value[idx]
            )
            loss = policy_loss + value_loss
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(child.parameters(), 5.0)
            optimiser.step()
            loss_value = float(loss.detach())
        return loss_value

    def _selfplay_data(self, champion: Individual) -> dict[str, np.ndarray]:
        """Training data generated by the champion's own play."""
        config = SelfPlayConfig(
            lookahead=self.config.lookahead,
            temperature=self.config.selfplay_temperature,
            max_candidates=self.config.max_candidates,
            endgame_limit=self.config.endgame_limit,
            policy_temperature=self.config.policy_temperature,
            seed=int(self.rng.integers(1 << 30)),
        )
        champion.net.eval()
        data = play_games(champion.net, self.config.selfplay_games, config)
        champion.net.train()
        return data

    def _breed(
        self, elites: list[Individual], generation: int, reserve: int = 0
    ) -> list[Individual]:
        """Produce the non-elite part of the next generation.

        ``elites`` must be exactly the survivors (not the whole ranking), so that
        ``population_size - len(elites) - reserve`` slots are filled.  Each elite
        generates its **own** self-play data and its children learn from that:
        training every child on the single champion's data would make siblings
        nearly identical and the population would stop exploring.  The per-elite
        data is generated once and shared by that elite's children, which keeps
        the cost at one self-play batch per elite per generation.
        """
        capacity = max(0, self.config.population_size - len(elites) - reserve)
        if capacity == 0 or not elites:
            return []

        # Assign every slot to an elite: each elite gets up to
        # ``children_per_elite`` first, then the remaining slots are topped up
        # round-robin.  Without the top-up the population silently shrinks
        # whenever ``children_per_elite * elite_count < capacity``.
        assignments: list[int] = []
        for elite_index in range(len(elites)):
            for _ in range(self.config.children_per_elite):
                if len(assignments) < capacity:
                    assignments.append(elite_index)
        cursor = 0
        while len(assignments) < capacity:
            assignments.append(cursor % len(elites))
            cursor += 1

        data_cache: dict[int, dict[str, np.ndarray]] = {}
        children: list[Individual] = []
        for elite_index in assignments:
            elite = elites[elite_index]
            # Partner comes from the elite set, so crossover mixes lineages.
            if len(elites) >= 2:
                offset = 1 + int(self.rng.integers(len(elites) - 1))
                partner = elites[(elite_index + offset) % len(elites)]
                parents = (elite.name, partner.name)
            else:
                partner = None
                parents = (elite.name,)

            child_net = (
                crossover(elite.net, partner.net, rng=self.rng)
                if partner is not None
                else clone_network(elite.net)
            )
            if self.rng.random() < self.config.mutation_rate:
                # Pure mutant: no training, so it explores new regions.
                mutate(child_net, self.config.mutation_std, self.rng)
                origin = "mutant"
            else:
                # Trained child: learn from this elite's own play.
                data = data_cache.get(elite_index)
                if data is None:
                    data = self._selfplay_data(elite)
                    data_cache[elite_index] = data
                self._train_offspring(child_net, data)
                mutate(child_net, self.config.mutation_std * 0.25, self.rng)
                origin = "child"

            children.append(
                Individual(
                    net=child_net,
                    name=self._next_name(origin),
                    generation=generation,
                    origin=origin,
                    parents=parents,
                )
            )
        return children

    # ------------------------------------------------------------------- run
    def run(self) -> list[dict]:
        """Run the generational loop and return the per-generation history."""
        if not self.population:
            self.initialise()
        history = self.config.history
        start = time.perf_counter()

        for generation in range(1, self.config.generations + 1):
            generation_start = time.perf_counter()
            self.evaluate_population()
            ordered = self.ranked()
            best = ordered[0]

            improved = best.fitness > self.best_fitness
            if improved:
                self.best_fitness = best.fitness
                self.best_name = best.name
                self._save(best, "best.pt")

            elites = [Individual(
                net=clone_network(ind.net),
                name=ind.name,
                generation=ind.generation,
                origin=ind.origin,
                fitness=ind.fitness,
                std=ind.std,
                parents=ind.parents,
            ) for ind in ordered[: self.config.elite_count]]

            # Breed **from the elites**, not from the whole ranking: passing the
            # full ranking made ``capacity`` zero and the population collapsed to
            # ``elite_count`` every other generation.
            fresh = [
                self._new_individual("fresh", generation)
                for _ in range(self.config.fresh_per_generation)
            ]
            children = self._breed(elites, generation, reserve=len(fresh))
            self.population = (elites + children + fresh)[: self.config.population_size]

            record = {
                "generation": generation,
                "best_fitness": best.fitness,
                "best_name": best.name,
                "mean_fitness": float(np.mean([ind.fitness for ind in ordered])),
                "worst_fitness": float(ordered[-1].fitness),
                "spread": float(ordered[0].fitness - ordered[-1].fitness),
                "improved": improved,
                "generation_seconds": time.perf_counter() - generation_start,
                "elapsed_seconds": time.perf_counter() - start,
                "individuals": [ind.summary() for ind in ordered],
            }
            history.append(record)
            self._write_history()
            print(
                f"gen {generation:2d} | best {best.fitness:6.2f} ({best.name}, {best.origin}) "
                f"| mean {record['mean_fitness']:6.2f} | spread {record['spread']:5.2f} "
                f"| {record['generation_seconds']:5.1f}s"
                + (" *" if improved else "")
            )

        return history

    # ----------------------------------------------------------- persistence
    def _save(self, individual: Individual, name: str) -> Path:
        path = self.out_dir / name
        torch.save(
            {
                "state_dict": individual.net.state_dict(),
                "config": {
                    "hidden": self.config.hidden,
                    "depth": self.config.depth,
                    "input_size": individual.net.input_size,
                },
                "best_score": individual.fitness,
                "name": individual.name,
                "generation": individual.generation,
            },
            path,
        )
        return path

    def _write_history(self) -> None:
        (self.out_dir / "history.json").write_text(
            json.dumps(self.config.history, indent=2)
        )
