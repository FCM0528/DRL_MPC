"""Check that independent rates survive SB3's per-update schedule reset."""

import sys
from pathlib import Path

import gymnasium as gym
import pytest
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms import ConfiguredDDPG, ConfiguredTD3, ConfiguredTQC


@pytest.mark.parametrize("algorithm", [ConfiguredDDPG, ConfiguredTD3, ConfiguredTQC])
def test_separate_optimizer_rates_after_updates(algorithm, tmp_path):
    env = gym.make("Pendulum-v1")
    try:
        options = dict(actor_learning_rate=1e-4, critic_learning_rate=8e-4,
                       learning_starts=100, batch_size=16, buffer_size=1000,
                       policy_kwargs=dict(net_arch=[32, 32]), seed=7, device="cpu")
        if algorithm is ConfiguredTQC:
            options["entropy_learning_rate"] = 2e-4
        model = algorithm("MlpPolicy", env, **options)
        model.learn(total_timesteps=103)
        assert model._n_updates >= 1
        assert model.actor.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
        assert model.critic.optimizer.param_groups[0]["lr"] == pytest.approx(8e-4)
        if algorithm is ConfiguredTQC:
            assert model.ent_coef_optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)
        path = tmp_path / "model"
        model.save(path)
        restored = algorithm.load(path, device="cpu")
        assert restored.actor_learning_rate == pytest.approx(1e-4)
        assert restored.critic_learning_rate == pytest.approx(8e-4)
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", [ConfiguredDDPG, ConfiguredTD3, ConfiguredTQC])
def test_late_decay_applies_to_actual_optimizer_steps(algorithm, tmp_path):
    cases = 5

    class CompletedEpisodes(BaseCallback):
        completed = 0

        def _on_step(self):
            self.completed += int(self.locals["dones"][0])
            self.model.set_optimizer_episode_progress(self.completed, cases)
            return True

    env = gym.make("Pendulum-v1", max_episode_steps=2)
    try:
        options = dict(actor_learning_rate=3e-4, critic_learning_rate=8e-4,
                       optimizer_rate_schedule="late_decay_v1", learning_starts=0,
                       train_freq=1, gradient_steps=1, batch_size=2, buffer_size=20,
                       policy_kwargs=dict(net_arch=[8, 8]), seed=7, device="cpu")
        if algorithm is ConfiguredTQC:
            options.update(actor_learning_rate=1e-4, entropy_learning_rate=2e-4)
        model = algorithm("MlpPolicy", env, **options)

        def trace_steps(optimizer):
            rates = {}

            def record(optimizer, args, kwargs):
                rates[model.num_timesteps] = [group["lr"] for group in optimizer.param_groups]

            optimizer.register_step_pre_hook(record)
            return rates

        actor_steps = trace_steps(model.actor.optimizer)
        critic_steps = trace_steps(model.critic.optimizer)
        entropy_steps = trace_steps(model.ent_coef_optimizer) if algorithm is ConfiguredTQC else {}
        audit = []
        model.set_optimizer_rate_audit(audit.append)
        model.learn(total_timesteps=10, callback=CompletedEpisodes())

        assert len(audit) == 10
        assert list(critic_steps) == list(range(1, 11))
        assert list(actor_steps) == list(range(2, 11, 2) if algorithm is ConfiguredTD3 else range(1, 11))
        if algorithm is ConfiguredTQC:
            assert list(entropy_steps) == list(critic_steps)
        for decision, complete, budget, updates, actor_lr, critic_lr, entropy_lr in audit:
            assert (complete, budget, updates) == (decision // 2, cases, decision - 1)
            factor = 1.0 if decision < 8 else 0.6 if decision < 10 else 0.2
            assert actor_lr == pytest.approx(options["actor_learning_rate"] * factor)
            assert critic_lr == pytest.approx(options["critic_learning_rate"] * factor)
            assert critic_steps[decision] == [critic_lr]
            if decision in actor_steps:
                assert actor_steps[decision] == [actor_lr]
            if algorithm is ConfiguredTQC:
                assert entropy_steps[decision] == [entropy_lr]
                assert entropy_lr == 2e-4
            else:
                assert entropy_lr is None

        model.save(tmp_path / "scheduled")
        restored = algorithm.load(tmp_path / "scheduled", device="cpu")
        assert restored.optimizer_rate_schedule == "late_decay_v1"
        assert restored._optimizer_rate_audit is None
        assert restored._optimizer_rate_multiplier() == 0.2
    finally:
        env.close()
