"""TQC learns normalized residuals while an immutable actor controls the reference action."""
import hashlib

import gymnasium as gym
import numpy as np
import torch

from algorithms import ALGORITHMS, ConfiguredTQC


ACTION_NAMES = ('np', 'q_y', 'q_psi', 'r_delta')
RESIDUAL_LIMIT = .25


def condition_gate(speed_kmh, road_mu):
    """A continuous gate derived only from the nominal speed and road friction."""
    if not np.isfinite([speed_kmh, road_mu]).all() or speed_kmh < 0 or road_mu <= 0:
        raise ValueError('Gate requires finite physical speed and positive road friction')
    return float(np.clip(max((speed_kmh-70)/10, (.8-road_mu)/.2), 0, 1))


class ConditionAwareResidualTQC(ConfiguredTQC):
    """Standard TQC over four normalized residual coordinates.

    The replay buffer, critic targets, actor and automatic entropy use the
    same [-1,1] coordinates. The environment applies the physical .25 scale.
    """
    def _setup_model(self):
        super()._setup_model()
        torch.nn.init.zeros_(self.actor.mu.weight)
        torch.nn.init.zeros_(self.actor.mu.bias)


class FrozenActor:
    def __init__(self, model_path):
        self.model = ALGORITHMS['tqc'].load(model_path, device='cpu')
        self.model.policy.set_training_mode(False)
        self.model.policy.requires_grad_(False)
        if self.model.action_space.shape != (4,) or self.model.observation_space.shape != (20,):
            raise ValueError('Frozen policy requires the original four actions and twenty observations')
        self.initial_digest = self.digest()

    def digest(self):
        digest = hashlib.sha256()
        for name, parameters in sorted(self.model.policy.state_dict().items()):
            digest.update(name.encode())
            digest.update(parameters.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def action(self, observation):
        with torch.inference_mode():
            action, _ = self.model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    def require_unchanged(self):
        if (self.digest() != self.initial_digest or self.model.policy.training or
                any(v.requires_grad for v in self.model.policy.parameters())):
            raise RuntimeError('The frozen TQC policy changed')


def residual_action(base, normalized_residual, gate):
    base = np.asarray(base, dtype=np.float64)
    unit = np.asarray(normalized_residual, dtype=np.float64)
    if (base.shape != (4,) or unit.shape != (4,) or not np.isfinite([base, unit, np.full(4, gate)]).all() or
            np.any(np.abs(base)>1) or np.any(np.abs(unit)>1) or not 0<=gate<=1):
        raise ValueError('Invalid normalized action or physical gate')
    delta = RESIDUAL_LIMIT * unit
    requested = base + gate * delta
    final = base.copy() if gate == 0 else np.clip(requested, -1, 1)
    return dict(unit=unit, base=base, delta=delta, requested=requested,
                final=final, effective=final-base, clipped=np.abs(requested)>1, gate=gate)


class ResidualActionEnv(gym.Wrapper):
    """Keep the plant and its four-dimensional bridge contract unchanged."""
    def __init__(self, env, frozen, conditions, *, record=None):
        super().__init__(env)
        self.frozen = frozen
        self.conditions = conditions
        self.record = record
        self.observation = None

    def reset(self, **kwargs):
        self.observation, info = self.env.reset(**kwargs)
        speed, friction = self.conditions[info['case_index']] if 'case_index' in info else self.conditions[0]
        self.gate = condition_gate(speed, friction)
        return self.observation, info

    def step(self, action):
        components = residual_action(self.frozen.action(self.observation), action, self.gate)
        self.observation, reward, terminated, truncated, info = self.env.step(components['final'])
        if self.record is not None:
            self.record(components)
        return self.observation, reward, terminated, truncated, info


def policy_step(frozen, model, observation, gate):
    base = frozen.action(observation)
    # Protected cases bypass the residual network entirely.
    unit = np.zeros(4) if gate == 0 or model is None else model.predict(observation, deterministic=True)[0]
    return residual_action(base, unit, gate)
