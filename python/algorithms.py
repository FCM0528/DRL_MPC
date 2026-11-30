"""SB3 algorithms with independently configurable actor and critic step sizes."""

from operator import index

import numpy as np
from stable_baselines3 import DDPG, TD3
from stable_baselines3.common.utils import update_learning_rate
from sb3_contrib import TQC


OPTIMIZER_RATE_SCHEDULES = ("constant", "late_decay_v1")
OPTIMIZER_RATE_AUDIT_FIELDS = (
    "decision", "completed_episodes", "episode_budget", "updates_before",
    "actor_learning_rate", "critic_learning_rate", "entropy_learning_rate",
)


class SeparateOptimizerRates:
    def __init__(self, *args, actor_learning_rate=3e-4,
                 critic_learning_rate=3e-4, entropy_learning_rate=3e-4,
                 optimizer_rate_schedule="constant", **kwargs):
        if optimizer_rate_schedule not in OPTIMIZER_RATE_SCHEDULES:
            raise ValueError(f"Unsupported optimizer rate schedule: {optimizer_rate_schedule}")
        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate
        self.entropy_learning_rate = entropy_learning_rate
        self.optimizer_rate_schedule = optimizer_rate_schedule
        self._optimizer_completed_episodes = 0
        self._optimizer_episode_budget = None
        self._optimizer_rate_audit = None
        super().__init__(*args, learning_rate=actor_learning_rate, **kwargs)

    def set_optimizer_episode_progress(self, completed_episodes, episode_budget):
        """Use actual completed episodes from the frozen rollout allocation."""
        completed, budget = index(completed_episodes), index(episode_budget)
        if not 0 <= completed <= budget or budget < 1:
            raise ValueError("Optimizer progress requires 0 <= completed episodes <= positive budget")
        self._optimizer_completed_episodes = completed
        self._optimizer_episode_budget = budget

    def set_optimizer_rate_audit(self, record):
        """Accept a run-local callback such as a CSV writer's writerow method."""
        self._optimizer_rate_audit = record

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "_optimizer_rate_audit"]

    def _optimizer_rate_multiplier(self):
        if self.optimizer_rate_schedule == "constant":
            return 1.0
        completed, budget = self._optimizer_completed_episodes, self._optimizer_episode_budget
        if budget is None:
            raise ValueError("late_decay_v1 requires a locked completed-episode budget")
        if 5 * completed <= 3 * budget:
            return 1.0
        return 0.2 + 2.0 * (budget - completed) / budget

    def _update_learning_rate(self, optimizers):
        # The SB3 base implementation applies one timestep schedule to all
        # optimizers. Set the actual rates directly from the episode schedule.
        factor = self._optimizer_rate_multiplier()
        actor_optimizer = self.actor.optimizer
        critic_optimizer = self.critic.optimizer
        update_learning_rate(actor_optimizer, self.actor_learning_rate * factor)
        update_learning_rate(critic_optimizer, self.critic_learning_rate * factor)
        entropy_optimizer = getattr(self, "ent_coef_optimizer", None)
        entropy_rate = None
        if entropy_optimizer is not None:
            update_learning_rate(entropy_optimizer, self.entropy_learning_rate)
            entropy_rate = entropy_optimizer.param_groups[0]["lr"]
            self.logger.record("train/entropy_learning_rate", entropy_rate)
        actor_rate = actor_optimizer.param_groups[0]["lr"]
        critic_rate = critic_optimizer.param_groups[0]["lr"]
        self.logger.record("train/learning_rate", actor_rate)
        self.logger.record("train/actor_learning_rate", actor_rate)
        self.logger.record("train/critic_learning_rate", critic_rate)
        if self._optimizer_rate_audit is not None:
            self._optimizer_rate_audit((
                self.num_timesteps, self._optimizer_completed_episodes,
                self._optimizer_episode_budget, self._n_updates, actor_rate, critic_rate, entropy_rate,
            ))


class ConfiguredDDPG(SeparateOptimizerRates, DDPG):
    pass


class ConfiguredTD3(SeparateOptimizerRates, TD3):
    pass


class ConfiguredTQC(SeparateOptimizerRates, TQC):
    pass


ALGORITHMS = {"ddpg": DDPG, "td3": TD3, "tqc": TQC}
TRAINING_ALGORITHMS = {"ddpg": ConfiguredDDPG, "td3": ConfiguredTD3, "tqc": ConfiguredTQC}


def quantile_summary(values, drop):
    """SB3 TQC pools critics and drops n_critics * drop upper targets."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=3 or not np.isfinite(values).all():
        raise ValueError('Expected finite batch x critics x quantiles')
    batch,critics,quantiles=values.shape
    if not isinstance(drop,int) or not 0<=drop<quantiles:
        raise ValueError('Invalid per-critic drop')
    ordered=np.sort(values.reshape(batch,-1),axis=1)
    retained=ordered[:,:critics*(quantiles-drop)]
    return dict(critics=critics,quantiles=quantiles,retained=retained.shape[1],
        mean=float(values.mean()),p05=float(np.percentile(values,5)),median=float(np.median(values)),
        p95=float(np.percentile(values,95)),mean_state_spread=float(np.mean(ordered[:,-1]-ordered[:,0])),
        adjacent_crossing_fraction=float(np.mean(np.diff(values,axis=2)<0)),
        truncated_mean=float(retained.mean()),truncation_mean_shift=float(retained.mean()-values.mean()))


def tqc_target_probe(model_path, transitions, *, seed=42, draws=16):
    """Inspect frozen targets on recorded CarSim transitions with a fixed sampling seed."""
    import torch as th

    obs=np.array([row['observation'] for row in transitions],dtype=np.float32)
    following=np.array([row['next_observation'] for row in transitions],dtype=np.float32)
    rewards=np.array([row['reward'] for row in transitions],dtype=np.float32).reshape(-1,1)
    terminal=np.array([row['terminated'] and not row['truncated'] for row in transitions],dtype=bool).reshape(-1,1)
    if (draws<1 or obs.ndim!=2 or not len(obs) or obs.shape!=following.shape or
        not all(np.isfinite(values).all() for values in (obs,following,rewards))):
        raise ValueError('Target probe requires finite recorded CarSim transitions')
    model=ALGORITHMS['tqc'].load(model_path,device='cpu')
    sizes={(3,):('q_y','q_psi','r_delta'),(4,):('np','q_y','q_psi','r_delta')}
    if model.action_space.shape not in sizes:
        raise ValueError('Target probe requires a three-weight or four-parameter policy')
    names=sizes[model.action_space.shape]
    model.policy.set_training_mode(False)
    drop=model.top_quantiles_to_drop_per_net
    with th.no_grad(), th.random.fork_rng(devices=[]):
        th.manual_seed(seed)
        current=th.as_tensor(obs).repeat((draws,1))
        future=th.as_tensor(following).repeat((draws,1))
        exploration,_=model.actor.action_log_prob(current)
        actions,log_prob=model.actor.action_log_prob(future)
        quantiles=model.critic_target(future,actions)
        alpha=float(model.log_ent_coef.exp()) if model.log_ent_coef is not None else float(model.ent_coef_tensor)
        retained=quantiles.shape[1]*(quantiles.shape[2]-drop)
        ordered=quantiles.flatten(1).sort(dim=1).values[:,:retained]
        target=th.as_tensor(rewards).repeat((draws,1)) + model.gamma*(
            ~th.as_tensor(terminal).repeat((draws,1)))*(ordered-alpha*log_prob.reshape(-1,1))
    probes=exploration.numpy()
    return dict(transition_count=len(obs),draws=draws,seed=seed,gamma=model.gamma,target_entropy=model.target_entropy,
        alpha=alpha,drop_per_critic=drop,next_quantiles=quantile_summary(quantiles.numpy(),drop),
        bellman_target={name:float(value) for name,value in zip(('p05','median','p95'),np.percentile(target.numpy(),[5,50,95]))}
            | {'mean':float(target.mean())},
        action_std={key:float(value) for key,value in zip(names,probes.std(axis=0))},
        action_sat_fraction={key:float(value) for key,value in zip(names,(np.abs(probes)>=.98).mean(axis=0))})
