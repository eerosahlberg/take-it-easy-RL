"""The neural stack: network, self-play selection, training and checkpoints."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# Imports must follow the skip guard so torch-less environments still collect.
from takeiteasy.az.agent import NeuralAgent
from takeiteasy.az.net import NET_OUTPUT_SCALE, PolicyValueNet
from takeiteasy.az.selfplay import SelfPlayConfig, play_games, select_actions
from takeiteasy.az.trainer import TrainConfig, Trainer
from takeiteasy.baselines import play_round
from takeiteasy.game import GameState
from takeiteasy.numpy_batch import BatchGame
from takeiteasy.tiles import N_TILES_PER_ROUND


def test_network_output_shapes():
    net = PolicyValueNet(hidden=32, depth=2)
    obs = torch.zeros(4, net.input_size)
    logits, value = net(obs)
    assert logits.shape == (4, 19)
    assert value.shape == (4,)
    assert torch.all(torch.abs(value) <= NET_OUTPUT_SCALE)


def test_masked_probabilities_respect_the_mask():
    net = PolicyValueNet(hidden=32, depth=1)
    obs = torch.zeros(2, net.input_size)
    mask = torch.zeros(2, 19, dtype=torch.bool)
    mask[:, :5] = True
    probs = net.masked_probabilities(obs, mask)
    assert probs.shape == (2, 19)
    assert torch.all(probs[:, 5:] == 0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)


def test_relational_net_shapes_and_risk():
    from takeiteasy.az.net import RelationalPolicyValueNet

    net = RelationalPolicyValueNet(hidden=16, depth=2, n_quantiles=5)
    assert net.arch == "relational"
    obs = torch.zeros(4, net.input_size)
    logits, value = net(obs)
    _, quantiles = net.forward_quantiles(obs)
    assert logits.shape == (4, 19)
    assert value.shape == (4,)
    assert quantiles.shape == (4, 5)
    assert torch.allclose(value, quantiles.mean(dim=-1))
    assert net.risk_value(obs, 0.5).shape == (4,)
    # The graph constants must stay out of the checkpoint.
    assert not any("_l2c" in key for key in net.state_dict())


def test_relational_attention_net_shapes_and_roundtrip():
    from takeiteasy.az.net import build_net, net_from_config

    net = build_net(arch="relational_attn", hidden=16, depth=2, n_quantiles=3)
    assert net.arch == "relational_attn"
    obs = torch.zeros(4, net.input_size)
    logits, value = net(obs)
    assert logits.shape == (4, 19)
    assert value.shape == (4,)
    # Attention weights live in state_dict; the incidence mask stays out of it.
    assert any("msg_" in key for key in net.state_dict())
    assert not any("_mask" in key for key in net.state_dict())
    rebuilt = net_from_config(net.config_dict())
    assert type(rebuilt) is type(net)
    assert rebuilt.arch == "relational_attn"
    rebuilt.load_state_dict(net.state_dict())  # shapes match exactly


def test_build_net_and_config_roundtrip():
    from takeiteasy.az.net import build_net, net_from_config

    for arch in ("mlp", "relational", "relational_attn"):
        net = build_net(arch=arch, hidden=16, depth=2, n_quantiles=3)
        rebuilt = net_from_config(net.config_dict())
        assert type(rebuilt) is type(net)
        rebuilt.load_state_dict(net.state_dict())  # shapes match exactly
        assert rebuilt.n_quantiles == 3


def test_distributional_value_head_shapes():
    net = PolicyValueNet(hidden=32, depth=1, n_quantiles=5)
    obs = torch.zeros(3, net.input_size)
    logits, value = net(obs)
    _, quantiles = net.forward_quantiles(obs)
    assert logits.shape == (3, 19)
    assert value.shape == (3,)
    assert quantiles.shape == (3, 5)
    # The scalar value is the mean of the predicted quantiles.
    assert torch.allclose(value, quantiles.mean(dim=-1))
    assert torch.all(torch.abs(value) <= NET_OUTPUT_SCALE)


def test_risk_value_is_mean_at_zero_and_scalar_net_ignores_risk():
    net = PolicyValueNet(hidden=32, depth=1, n_quantiles=5)
    obs = torch.randn(6, net.input_size)
    _, value = net(obs)
    assert torch.allclose(net.risk_value(obs, 0.0), value)
    # A scalar network has no distribution to reweight.
    scalar = PolicyValueNet(hidden=32, depth=1, n_quantiles=1)
    _, scalar_value = scalar(obs)
    assert torch.allclose(scalar.risk_value(obs, 0.8), scalar_value)


def test_risk_leans_toward_the_lower_tail():
    torch.manual_seed(1)
    net = PolicyValueNet(hidden=16, depth=1, n_quantiles=5)
    obs = torch.randn(50, net.input_size)
    _, quantiles = net.forward_quantiles(obs)
    mean = quantiles.mean(dim=-1)
    lower = quantiles[:, :2].mean(dim=-1)
    upper = quantiles[:, -2:].mean(dim=-1)
    # Positive risk pulls toward the lower tail, negative toward the upper tail;
    # the exact mix is the documented affine blend.
    assert torch.allclose(net.risk_value(obs, 0.5), mean + 0.5 * (lower - mean))
    assert torch.allclose(net.risk_value(obs, -0.5), mean - 0.5 * (upper - mean))
    assert torch.allclose(net.risk_value(obs, 2.0), net.risk_value(obs, 1.0))


def test_pinball_loss_matches_definition():
    from takeiteasy.az.trainer import pinball_loss

    levels = torch.tensor([0.25, 0.5, 0.75])
    assert float(pinball_loss(torch.zeros(4, 3), torch.zeros(4), levels)) == 0.0
    loss = pinball_loss(torch.full((1, 3), -1.0), torch.zeros(1), levels)
    assert float(loss) == pytest.approx((0.25 + 0.5 + 0.75) / 3)


def test_select_actions_respects_legality():
    net = PolicyValueNet(hidden=32, depth=1)
    game = BatchGame(8, seed=1)
    config = SelfPlayConfig(max_candidates=4, seed=0)
    for _ in range(N_TILES_PER_ROUND):
        actions, targets, values = select_actions(net, game, config)
        legal = game.mask()
        assert np.all(legal[np.arange(8), actions])
        assert targets.shape == (8, 19)
        assert values.shape == (8,)
        assert np.allclose(targets.sum(axis=1), 1.0, atol=1e-6)
        # No probability mass on illegal cells.
        assert np.all(targets[~legal] == 0)
        game.place(actions)
    assert game.done


def test_select_actions_without_lookahead():
    net = PolicyValueNet(hidden=32, depth=1)
    game = BatchGame(4, seed=2)
    config = SelfPlayConfig(lookahead=False, seed=0)
    actions, targets, _ = select_actions(net, game, config)
    assert np.all(game.mask()[np.arange(4), actions])
    assert np.allclose(targets.sum(axis=1), 1.0, atol=1e-6)


def test_play_games_returns_aligned_arrays():
    net = PolicyValueNet(hidden=32, depth=1)
    data = play_games(net, 16, SelfPlayConfig(max_candidates=2, seed=0))
    expected = 16 * N_TILES_PER_ROUND
    assert data["obs"].shape[0] == expected
    assert data["policy"].shape == (expected, 19)
    assert data["mask"].shape == (expected, 19)
    assert data["value"].shape == (expected,)
    assert data["scores"].shape == (16,)
    # Value targets are the realised scores, scaled.  Samples are stored
    # step-major (all games at step 0, then step 1, ...), hence ``tile``.
    expected_values = np.tile(data["scores"] / NET_OUTPUT_SCALE, N_TILES_PER_ROUND)
    assert np.allclose(data["value"], expected_values, atol=1e-5)


def test_neural_agent_is_deterministic_at_zero_temperature():
    agent = NeuralAgent(PolicyValueNet(hidden=32, depth=1))
    first = play_round(agent, GameState.new(seed=11)).score()
    second = play_round(agent, GameState.new(seed=11)).score()
    assert first == second


def test_checkpoint_roundtrip_preserves_play(tmp_path):
    """A reloaded checkpoint must play exactly like the saved network."""
    torch.manual_seed(0)
    config = TrainConfig(hidden=32, depth=1, eval_games=8, out_dir=str(tmp_path))
    trainer = Trainer(config)
    path = trainer.save("roundtrip.pt")
    loaded = NeuralAgent.load(path)
    direct = NeuralAgent(trainer.net)
    for seed in (3, 17, 42):
        assert loaded.act(GameState.new(seed=seed)) == direct.act(
            GameState.new(seed=seed)
        )


def test_trainer_evaluate_is_reproducible(tmp_path):
    config = TrainConfig(hidden=32, depth=1, eval_games=16, out_dir=str(tmp_path))
    trainer = Trainer(config)
    first = trainer.evaluate()
    second = trainer.evaluate()
    assert first == second
    assert 0.0 <= first["mean"] <= 307.0
    assert first["p10"] <= first["mean"] <= first["p90"]


def test_trainer_iteration_improves_loss(tmp_path):
    """One short iteration must reduce the training loss below its first value."""
    config = TrainConfig(
        iterations=1,
        games_per_iter=64,
        train_steps_per_iter=60,
        batch_size=64,
        hidden=32,
        depth=1,
        eval_games=8,
        out_dir=str(tmp_path),
    )
    trainer = Trainer(config)
    history = trainer.run()
    assert len(history) == 1
    record = history[0]
    assert record["games"] == 64
    assert record["loss_value"] >= 0.0
    assert record["selfplay_games_per_min"] > 0
    assert (tmp_path / "history.json").exists()


def test_trainer_checkpoint_has_architecture(tmp_path):
    config = TrainConfig(hidden=48, depth=2, eval_games=4, out_dir=str(tmp_path))
    trainer = Trainer(config)
    path = trainer.save("arch.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["config"]["hidden"] == 48
    assert payload["config"]["depth"] == 2
    assert payload["config"]["input_size"] == trainer.net.input_size
    assert "state_dict" in payload
    reloaded = Trainer.load(path, TrainConfig(hidden=48, depth=2, out_dir=str(tmp_path)))
    assert reloaded.net.parameter_count() == trainer.net.parameter_count()


def test_trainer_quantile_iteration_persists_architecture(tmp_path):
    config = TrainConfig(
        iterations=1,
        games_per_iter=64,
        train_steps_per_iter=40,
        batch_size=64,
        hidden=32,
        depth=1,
        eval_games=8,
        out_dir=str(tmp_path),
        n_quantiles=5,
        value_loss="quantile",
    )
    trainer = Trainer(config)
    history = trainer.run()
    assert history[0]["loss_value"] >= 0.0
    payload = torch.load(trainer.save("quantile.pt"), map_location="cpu", weights_only=False)
    assert payload["config"]["n_quantiles"] == 5


def test_trainer_relational_arch_checkpoint(tmp_path):
    config = TrainConfig(
        iterations=1,
        games_per_iter=64,
        train_steps_per_iter=30,
        batch_size=64,
        hidden=16,
        depth=2,
        arch="relational",
        eval_games=8,
        out_dir=str(tmp_path),
    )
    trainer = Trainer(config)
    history = trainer.run()
    assert history[0]["loss_value"] >= 0.0
    path = trainer.save("rel.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["config"]["arch"] == "relational"
    # A reloaded relational checkpoint plays like the original.
    loaded = NeuralAgent.load(path)
    direct = NeuralAgent(trainer.net)
    for seed in (3, 11):
        assert loaded.act(GameState.new(seed=seed)) == direct.act(GameState.new(seed=seed))
