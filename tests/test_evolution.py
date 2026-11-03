"""Evolutionary trainer: operators, configuration guards and a one-generation run.

Deliberately fast — a single tiny generation, no long training.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from takeiteasy.az.evolution import (
    EvolutionConfig,
    EvolutionTrainer,
    Individual,
    clone_network,
    crossover,
    evaluate_net,
    mutate,
)
from takeiteasy.az.net import PolicyValueNet
from takeiteasy.az.trainer import TrainConfig, Trainer


def _net(seed: int = 0, hidden: int = 32) -> PolicyValueNet:
    torch.manual_seed(seed)
    return PolicyValueNet(hidden=hidden, depth=1)


def test_clone_is_independent_and_identical():
    net = _net()
    clone = clone_network(net)
    assert clone.parameter_count() == net.parameter_count()
    for (name_a, a), (name_b, b) in zip(
        net.state_dict().items(), clone.state_dict().items(), strict=True
    ):
        assert name_a == name_b
        assert torch.equal(a, b)
    # Mutating the clone must not touch the original.
    mutate(clone, 0.5, np.random.default_rng(0))
    assert not all(
        torch.equal(a, b)
        for a, b in zip(net.state_dict().values(), clone.state_dict().values(), strict=True)
    )


def test_crossover_blends_between_parents():
    first = _net(seed=1)
    second = _net(seed=2)
    child = crossover(first, second, rng=np.random.default_rng(3))
    for key, tensor in child.state_dict().items():
        low = torch.minimum(first.state_dict()[key], second.state_dict()[key])
        high = torch.maximum(first.state_dict()[key], second.state_dict()[key])
        assert torch.all(tensor >= low - 1e-6)
        assert torch.all(tensor <= high + 1e-6)


def test_crossover_with_identical_parents_reproduces_them():
    net = _net(seed=5)
    child = crossover(net, net, rng=np.random.default_rng(1))
    for key, tensor in child.state_dict().items():
        assert torch.allclose(tensor, net.state_dict()[key])


def test_mutate_changes_weights_by_the_right_scale():
    net = _net(seed=7)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    mutate(net, 0.01, np.random.default_rng(0))
    deltas = [
        (v - before[k]).abs().max().item() for k, v in net.state_dict().items()
    ]
    assert max(deltas) > 0.0
    # 0.01 std on small weights: no element should move by anything extreme.
    assert max(deltas) < 0.2


def test_mutate_with_zero_std_is_a_noop():
    net = _net(seed=8)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    mutate(net, 0.0, np.random.default_rng(0))
    for key, tensor in net.state_dict().items():
        assert torch.equal(tensor, before[key])


def test_config_validation():
    with pytest.raises(ValueError):
        EvolutionConfig(population_size=1)
    with pytest.raises(ValueError):
        EvolutionConfig(population_size=4, elite_count=4)
    with pytest.raises(ValueError):
        EvolutionConfig(population_size=4, elite_count=0)
    with pytest.raises(ValueError):
        EvolutionConfig(eval_games=8)


def test_evaluate_net_returns_one_score_per_sequence():
    trainer_sequences = np.arange(19, dtype=np.int64)[None, :]
    config = EvolutionConfig(eval_games=16)
    scores = evaluate_net(_net(), trainer_sequences, config)
    assert scores.shape == (1,)
    assert 0 <= scores[0] <= 307


def _tiny_config(tmp_path, **overrides) -> EvolutionConfig:
    defaults = dict(
        generations=1,
        population_size=3,
        elite_count=1,
        children_per_elite=1,
        selfplay_games=24,
        train_steps=5,
        batch_size=16,
        eval_games=16,
        hidden=32,
        depth=1,
        out_dir=str(tmp_path),
    )
    defaults.update(overrides)
    return EvolutionConfig(**defaults)


def test_one_generation_produces_valid_population(tmp_path):
    trainer = EvolutionTrainer(_tiny_config(tmp_path))
    history = trainer.run()
    assert len(history) == 1
    record = history[0]
    assert record["generation"] == 1
    assert record["best_fitness"] >= record["mean_fitness"] >= record["worst_fitness"]
    assert len(record["individuals"]) == 3
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "history.json").exists()
    payload = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    assert payload["config"]["hidden"] == 32
    assert payload["best_score"] == pytest.approx(record["best_fitness"])
    # Every founder is a seeded network in generation 0.
    assert all(ind["origin"] == "seed" for ind in record["individuals"])


def test_elites_are_preserved_exactly(tmp_path):
    """The best individual must survive with unchanged weights and name."""
    trainer = EvolutionTrainer(_tiny_config(tmp_path))
    trainer.initialise()
    trainer.evaluate_population()
    best = max(trainer.population, key=lambda ind: ind.fitness)
    best_snapshot = {k: v.clone() for k, v in best.net.state_dict().items()}
    trainer.config.generations = 1
    trainer.run()
    survivor = next(
        (ind for ind in trainer.population if ind.name == best.name), None
    )
    assert survivor is not None, "the elite must be carried over"
    for key, tensor in survivor.net.state_dict().items():
        assert torch.equal(tensor, best_snapshot[key])


def test_population_size_is_constant_across_generations(tmp_path):
    """Regression: breeding from the full ranking shrank the population.

    ``_breed`` used to receive the whole ranking instead of the elites, so
    ``population_size - len(elites)`` was computed on the wrong list and the
    population oscillated between full size and ``elite_count``.
    """
    trainer = EvolutionTrainer(_tiny_config(tmp_path, generations=4, population_size=5))
    history = trainer.run()
    for record in history:
        assert len(record["individuals"]) == 5
    assert len(trainer.population) == 5


def test_children_are_derived_from_elites_not_the_ranking(tmp_path):
    """Non-elite parents must never appear: only survivors breed."""
    trainer = EvolutionTrainer(
        _tiny_config(tmp_path, generations=2, population_size=4, elite_count=2)
    )
    history = trainer.run()
    second = history[1]
    elite_names = {ind["name"] for ind in history[0]["individuals"][:2]}
    for individual in second["individuals"][2:]:
        assert set(individual["parents"]) <= elite_names


def test_warm_start_uses_the_checkpoint(tmp_path):
    base = Trainer(
        TrainConfig(hidden=32, depth=1, eval_games=8, out_dir=str(tmp_path / "base"))
    )
    checkpoint = base.save("base.pt")
    trainer = EvolutionTrainer(
        _tiny_config(tmp_path / "pop", init_from=str(checkpoint), eval_games=16)
    )
    trainer.initialise()
    assert len(trainer.population) == 3
    assert all(ind.origin == "warm" for ind in trainer.population)
    # The first founder is an exact copy of the checkpoint.
    for key, tensor in trainer.population[0].net.state_dict().items():
        assert torch.equal(tensor, base.net.state_dict()[key])
    # The rest are perturbed, so the population is diverse.
    assert not all(
        torch.equal(a, b)
        for a, b in zip(
            trainer.population[0].net.state_dict().values(),
            trainer.population[1].net.state_dict().values(),
            strict=True,
        )
    )


def test_individual_summary_is_serialisable(tmp_path):
    trainer = EvolutionTrainer(_tiny_config(tmp_path))
    trainer.run()
    payload = json.loads((tmp_path / "history.json").read_text())
    individual = payload[0]["individuals"][0]
    assert {"name", "generation", "origin", "fitness", "std", "parents"} <= set(individual)
    assert isinstance(Individual(net=_net(), name="x").summary()["parents"], list)
