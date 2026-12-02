"""Train DDPG, TD3 or TQC against the existing C++ CarSim/MPC bridge."""
import argparse
import configparser
import csv
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, StopTrainingOnMaxEpisodes
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from algorithms import TRAINING_ALGORITHMS

from envs.carsim_mpc_env import CarSimMPCEnv
from evaluate import DEFAULT_FIXED_CONFIG, evaluate_models, fixed_episode, require_same_distance, _episode
from parity import check_neutral_parity
from report import control_trace
from scenario import read_scenario, resolve_simfile, snapshot_config, snapshot_scenario, resolve_config_value, same_scenario_content

REJECTED_LATERAL_SCORE = -1.0e6


class TrainingEnv(CarSimMPCEnv):
    """Keep only the current solver episode; evaluation preserves its traces."""
    def reset(self, *, seed=None, options=None):
        previous = self.output_root / f"episode_{self._episode_id:06d}"
        log = previous.with_suffix(".log")
        result = super().reset(seed=seed, options=options)
        if getattr(self, 'keep_training_traces', False):
            return result
        if previous.is_dir():
            shutil.rmtree(previous)
        if log.is_file():
            log.unlink()
        return result


def lateral_validation_metrics(trace, key_segment):
    data = control_trace(trace)
    absolute = np.abs(data["ey_m"])
    metrics = {"rmse": float(np.sqrt(np.mean(absolute**2))), "peak": float(absolute.max())}
    if key_segment is not None:
        start, end = key_segment
        x = data["x_m"]
        key = absolute[(x >= start) & (x < end)]
        tail = absolute[x >= end]
        if not key.size or not tail.size:
            raise ValueError("The key segment and its recovery section must both contain samples")
        metrics.update(key_rmse=float(np.sqrt(np.mean(key**2))), tail_peak=float(tail.max()))
    return metrics


class LateralValidationEnv(CarSimMPCEnv):
    """Score complete runs with optional fixed-controller limits on absolute error."""

    def __init__(self, *args, key_segment=None, baseline=None):
        super().__init__(*args)
        self.key_segment = key_segment
        self.baseline = baseline

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        score = 0.0
        if terminated or truncated:
            score = REJECTED_LATERAL_SCORE
            metrics = {}
            self.close()
            trace = self.output_root / f"episode_{self._episode_id:06d}" / "bridge_trace.csv"
            with trace.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            if terminated and not info["failed"] and rows and all(
                not int(row["qp_failed"]) for row in rows
            ):
                metrics = lateral_validation_metrics(trace, self.key_segment)
                score = -metrics.get("key_rmse", metrics["rmse"])
                if self.baseline is not None and (
                    metrics["rmse"] >= self.baseline["rmse"] or
                    metrics["peak"] >= self.baseline["peak"] or
                    metrics.get("tail_peak", 0) > self.baseline.get("tail_peak", 0)
                ):
                    score = REJECTED_LATERAL_SCORE
            path = self.output_root / "lateral_validation.csv"
            new_file = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=[
                    "episode", "eligible", "rmse", "peak", "key_rmse", "tail_peak"])
                if new_file:
                    writer.writeheader()
                writer.writerow({"episode": self._episode_id,
                                 "eligible": score > REJECTED_LATERAL_SCORE, **metrics})
        return obs, score, terminated, truncated, info


def load_training_settings(path, overrides=()) -> dict:
    parser = configparser.ConfigParser(interpolation=None)
    with Path(path).open(encoding="utf-8-sig") as file:
        parser.read_file(file)
    for item in overrides:
        key,value=item.split("=",1); section,field=key.split(".",1)
        if not (parser.has_option(section,field) or
                key=="training.optimizer_rate_schedule" and parser.has_section("training")):
            raise ValueError("Unknown training override: "+key)
        parser.set(section,field,value)
    schema = {
        "training": {"episodes": int, "seed": int, "eval_frequency": int,
                     "buffer_size": int, "learning_starts": int,
                     "batch_size": int, "train_freq": int, "gradient_steps": int},
        "ddpg": {"actor_learning_rate": float, "critic_learning_rate": float,
                 "tau": float, "actor_hidden_layers": int, "actor_hidden_width": int,
                 "critic_hidden_layers": int, "critic_hidden_width": int,
                 "exploration_noise_sigma": float},
        "td3": {"actor_learning_rate": float, "critic_learning_rate": float,
                "tau": float, "actor_hidden_layers": int, "actor_hidden_width": int,
                "critic_hidden_layers": int, "critic_hidden_width": int,
                "n_critics": int, "policy_delay": int, "target_policy_noise": float,
                "target_noise_clip": float, "exploration_noise_sigma": float},
        "tqc": {"profile": str, "actor_learning_rate": float,
                "critic_learning_rate": float, "entropy_learning_rate": float,
                "tau": float, "hidden_layers": int, "hidden_width": int,
                "n_critics": int, "n_quantiles": int, "drop": int,
                "target_update_interval": int, "entropy_coefficient": str,
                "target_entropy": str},
    }
    if set(parser.sections()) != set(schema):
        raise ValueError("Training config needs [training], [ddpg], [td3], [tqc]")
    if parser.has_option("training", "optimizer_rate_schedule"):
        schema["training"]["optimizer_rate_schedule"] = str
    result = {}
    for section, fields in schema.items():
        if set(parser[section]) != set(fields):
            raise ValueError(f"Unknown or missing setting in [{section}]")
        for key, kind in fields.items():
            result[key if section == "training" else f"{section}_{key}"] = kind(parser[section][key])
    if (result["episodes"] < 1 or result["seed"] < 0 or
        result.get("optimizer_rate_schedule", "constant") not in ("constant", "late_decay_v1") or
        result["eval_frequency"] < 1 or
        result["buffer_size"] < 1 or not 0 <= result["learning_starts"] < result["buffer_size"] or
        result["batch_size"] < 1 or result["train_freq"] < 1 or
        result["gradient_steps"] < 1 or
        result["tqc_profile"] not in ("practical", "paper") or
        not 0 <= result["tqc_drop"] < result["tqc_n_quantiles"] or
        any(not math.isfinite(value) for value in result.values() if isinstance(value, float))):
        raise ValueError("Invalid Python training setting")
    for algorithm in ("ddpg", "td3", "tqc"):
        if (result[f"{algorithm}_actor_learning_rate"] <= 0 or
            result[f"{algorithm}_critic_learning_rate"] <= 0 or
            not 0 < result[f"{algorithm}_tau"] <= 1):
            raise ValueError(f"Invalid {algorithm} learning rates or tau")
    for algorithm in ("ddpg", "td3"):
        if (min(result[f"{algorithm}_{key}"] for key in
                ("actor_hidden_layers", "actor_hidden_width", "critic_hidden_layers",
                 "critic_hidden_width")) < 1 or
            result[f"{algorithm}_exploration_noise_sigma"] < 0):
            raise ValueError(f"Invalid {algorithm} network or noise setting")
    if (result["td3_n_critics"] < 2 or result["td3_policy_delay"] < 1 or
        result["td3_target_policy_noise"] < 0 or result["td3_target_noise_clip"] < 0 or
        min(result[f"tqc_{key}"] for key in ("hidden_layers", "hidden_width", "n_critics",
                                                "n_quantiles", "target_update_interval")) < 1 or
        result["tqc_n_quantiles"] < 2 or result["tqc_entropy_learning_rate"] <= 0):
        raise ValueError("Invalid TD3 or TQC architecture and update settings")
    for key in ("tqc_entropy_coefficient", "tqc_target_entropy"):
        if result[key] != "auto":
            value = float(result[key])
            if not math.isfinite(value) or (key.endswith("coefficient") and value <= 0):
                raise ValueError(f"Invalid {key}")
    return result


def common_design(settings: dict) -> dict:
    return {key: settings[key] for key in ("buffer_size", "learning_starts",
                                           "batch_size", "train_freq", "gradient_steps")}


def prepare_online_training(model, learning_starts):
    """Collect a fresh interaction warmup, including when resuming saved weights."""
    if model.replay_buffer is None or model.replay_buffer.size() != 0:
        raise ValueError("Online training must start with an empty replay buffer")
    # SB3's threshold uses lifetime timesteps. A resumed model has old timesteps
    # but no saved replay samples, so its new warmup must start at this run.
    model.learning_starts = int(model.num_timesteps) + learning_starts


def deterministic_design(algorithm: str, settings: dict) -> dict:
    prefix = algorithm + "_"
    design = dict(**common_design(settings),
                  actor_learning_rate=settings[prefix + "actor_learning_rate"],
                  critic_learning_rate=settings[prefix + "critic_learning_rate"],
                  tau=settings[prefix + "tau"],
                  policy_kwargs=dict(net_arch={
                      "pi": [settings[prefix + "actor_hidden_width"]] * settings[prefix + "actor_hidden_layers"],
                      "qf": [settings[prefix + "critic_hidden_width"]] * settings[prefix + "critic_hidden_layers"],
                  }))
    if algorithm == "td3":
        design.update(policy_delay=settings["td3_policy_delay"],
                      target_policy_noise=settings["td3_target_policy_noise"],
                      target_noise_clip=settings["td3_target_noise_clip"])
        design["policy_kwargs"]["n_critics"] = settings["td3_n_critics"]
    return design


def tqc_design(profile: str, drop: int, settings: dict) -> dict:
    """Paper TQC: pooled quantile critics, upper-tail truncation, SAC entropy."""
    n_critics = settings["tqc_n_critics"]
    net_arch = [settings["tqc_hidden_width"]] * settings["tqc_hidden_layers"]
    if profile == "paper":
        n_critics, net_arch = 5, [512, 512, 512]
    n_quantiles = settings["tqc_n_quantiles"]
    if not 0 <= drop < n_quantiles:
        raise ValueError("TQC drop count must be below n_quantiles")
    return dict(
        **common_design(settings),
        actor_learning_rate=settings["tqc_actor_learning_rate"],
        critic_learning_rate=settings["tqc_critic_learning_rate"],
        entropy_learning_rate=settings["tqc_entropy_learning_rate"],
        tau=settings["tqc_tau"],
        ent_coef=("auto" if settings["tqc_entropy_coefficient"] == "auto" else
                  float(settings["tqc_entropy_coefficient"])),
        target_entropy=("auto" if settings["tqc_target_entropy"] == "auto" else
                        float(settings["tqc_target_entropy"])),
        target_update_interval=settings["tqc_target_update_interval"],
        top_quantiles_to_drop_per_net=drop,
        policy_kwargs=dict(net_arch=net_arch, n_critics=n_critics,
                           n_quantiles=n_quantiles),
    )


def controller_config_hashes(config: Path) -> dict[str, str]:
    """Fingerprint the selected controller config, its bases, and data tables."""
    pending = [config]
    seen = set()
    while pending:
        path = pending.pop().resolve(strict=True)
        if path in seen:
            continue
        seen.add(path)
        parser = configparser.ConfigParser(interpolation=None)
        with path.open(encoding="utf-8-sig") as file:
            parser.read_file(file)
        base = parser.get("inherit", "base", fallback=None)
        if base:
            pending.append(path.parent / base)
    seen.update(config.parent.glob("*.csv"))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(seen)}


def train_all6(path, algorithm, bridge, destination, *, diagnostic_case=None):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from dataset_manager import read_json,sha,write_json
    from multi_case import ACTION_VERSION,REWARD_MODE,audit_exposure,load_study
    from scenario_sets import BALANCED_SAMPLING_RULE

    class CompletionCallback(BaseCallback):
        def __init__(self, env):
            super().__init__()
            self.env=env
            self.pending=None
            self.saved={}

        def _on_rollout_start(self):
            # With one gradient step per decision, this is the first hook after the
            # terminal transition was stored and the milestone update completed.
            if self.pending is not None:
                episode,decisions=self.pending
                target=root/'milestones'/f'episode_{episode}.zip'
                self.model.save(target)
                self.saved[str(episode)]=dict(decisions=decisions,sha256=sha(target))
                self.pending=None

        def _on_step(self):
            schedule=self.env.case_schedule
            if rate_schedule!='constant':
                self.model.set_optimizer_episode_progress(schedule.completed,len(schedule.sequence))
            if self.locals['dones'][0]:
                if schedule.completed % 60==0:
                    print(f'{algorithm} completed={schedule.completed}/{len(schedule.sequence)} '
                          f'decisions={self.num_timesteps}',flush=True)
                if schedule.completed in milestones and str(schedule.completed) not in self.saved:
                    self.pending=(schedule.completed,self.num_timesteps)
            if not schedule.finished:
                if self.model.replay_buffer.size()==self.model.buffer_size:
                    raise RuntimeError('Replay capacity exhausted before completing all case quotas')
                return True

            # SB3 calls on_step before storing the transition. Store this actual last
            # terminal transition once, then let SB3 return without a new solver episode.
            model=self.model
            values=self.locals
            model._update_info_buffer(values['infos'],values['dones'])
            model._store_transition(model.replay_buffer,values['buffer_actions'],values['new_obs'],
                                    values['rewards'],values['dones'],values['infos'])
            model._episode_num+=1
            return False

    path=Path(path).resolve(strict=True)
    lock,dataset,_=load_study(path,bridge=bridge)
    if lock['version']=='rate_aware_incremental_study_v1':
        from rate_aware_experiment import require_preflight

        require_preflight(lock)
    if diagnostic_case is not None and (
            lock.get('study_phase')!='v2_fast_standard_3000' or lock['episodes_per_case']!=500 or
            diagnostic_case not in dataset['train_scenarios'] or
            lock.get('replay_sampling') not in (None,'uniform') or lock.get('training_overrides')):
        raise ValueError('An isolated-case diagnostic requires the frozen standard v2 training study')
    if (lock.get('reward_scheme')=='joint_tracking_wave_balance_v4' and
            lock.get('wave_constraint_basis')!='neutral_distance_quadrature_v1'):
        raise ValueError('Targeted v4 requires Neutral references in the same station quadrature')
    root=Path(destination).resolve(); root.mkdir(parents=True,exist_ok=False)
    milestones=tuple(lock.get('episode_milestones',())) if diagnostic_case is None else ()
    if milestones!=tuple(sorted(set(milestones))) or any(not 0<e<6*lock['episodes_per_case'] for e in milestones):
        raise ValueError('Intermediate snapshots must be unique completed episode counts before final')
    if milestones:
        (root/'milestones').mkdir()
    settings=load_training_settings(lock['training_config'],lock.get('training_overrides',{}).get(algorithm,()))
    settings['buffer_size']=lock['replay_buffer_size']
    rate_schedule=settings.get('optimizer_rate_schedule','constant')
    if diagnostic_case is not None and rate_schedule!='constant':
        raise ValueError('Isolated-case diagnostic must use the standard optimizer')
    if milestones and (settings['gradient_steps']!=1 or settings['train_freq']!=1):
        raise ValueError('Exact milestone snapshots require one learner update per decision')
    case_ids=dataset['train_scenarios'] if diagnostic_case is None else [diagnostic_case]
    ordered=[(dataset['scenarios'][key]['physical_signature'],key) for key in case_ids]
    cases={}
    for sig,key in ordered:
        from scenario_sets import describe_case

        item=lock['cases'][sig]
        cfg=snapshot_config(item['config'],root/'cases'/key/'config')
        sim=snapshot_scenario(describe_case(item['simfile']),root/'cases'/key/'source')
        if controller_config_hashes(cfg)!=item['config_chain_sha256']:
            raise ValueError('Case config changed while copying the study contract')
        cases[sig]=dict(item,config=str(cfg),simfile=str(sim),simfile_sha256=sha(sim))
    first=next(iter(cases.values()))
    raw=TrainingEnv(bridge,first['config'],first['simfile'],root/'solver_train')
    raw.keep_training_traces=True
    raw.bind_case_schedule([(c['simfile'],c['config']) for c in cases.values()],lock['episodes_per_case'],lock['seed'])
    raw.transition_cases=list(cases.values())
    env=Monitor(raw,filename=str(root/'train_monitor.csv'))
    design=tqc_design(settings['tqc_profile'],settings['tqc_drop'],settings) if algorithm=='tqc' else deterministic_design(algorithm,settings)
    kwargs=dict(design,seed=lock['seed'],verbose=1,gamma=first['parity']['gamma_per_decision'],
                tensorboard_log=str(root/'tensorboard'))
    if rate_schedule!='constant':
        kwargs['optimizer_rate_schedule']=rate_schedule
    if algorithm in ('ddpg','td3'):
        kwargs['action_noise']=NormalActionNoise(np.zeros(4),np.full(4,settings[f'{algorithm}_exploration_noise_sigma']))
    if lock.get('replay_sampling')=='case_balanced_replay_v1':
        from balanced_replay import CaseBalancedReplayBuffer

        kwargs.update(replay_buffer_class=CaseBalancedReplayBuffer,replay_buffer_kwargs={
            'scenario_ids':[item['scenario_id'] for item in cases.values()],'seed':lock['seed']})
    manifest=dict(algorithm=algorithm,seed=lock['seed'],case_contracts=cases,episodes_per_case=lock['episodes_per_case'],
        dataset=dict(dataset_version=dataset['dataset_version'],dataset_hash=dataset['dataset_hash'],
                     scenario_ids=case_ids,sampling_strategy=BALANCED_SAMPLING_RULE),
        study_lock=str(path),study_lock_sha256=sha(path),reward_scheme=lock.get('reward_scheme',REWARD_MODE),
        action_mapping_version=lock.get('action_mapping_version', ACTION_VERSION),
        observation_profile=raw.observation_profile,observation_dim=raw.observation_space.shape[0],
        policy_action_dims=4,policy_action_names=list(raw.policy_action_names),
        training_settings=settings,algorithm_design=design,
        selection_split='training_diagnostic' if diagnostic_case is None else 'single_case_diagnostic',
        independent_validation=False,independent_test=False,training_data=dict(source='online_carsim_closed_loop',
            scenario_sampling_rule=BALANCED_SAMPLING_RULE,weights_initialization='random',initial_replay_decisions=0,
            replay_prefilled=False,synthetic_rollouts=False,fixed_mpc_labels=False,validation_used_for_updates=False))
    manifest.update({k:lock[k] for k in ('baseline_version','reward_contract_version','action_execution',
                                        'study_phase','action_envelope_rule','replay_sampling','safety',
                                        'horizon_contract_version') if k in lock})
    write_json(root/'manifest.json',manifest,exclusive=True)
    shutil.copy2(lock['training_config'],root/'source_training.ini')
    write_json(root/'completion_schedule.json',dict(case_ids=case_ids,
        indices=raw.case_schedule.sequence,seed=lock['seed'],episodes_per_case=lock['episodes_per_case']),exclusive=True)
    model=TRAINING_ALGORITHMS[algorithm]('MlpPolicy',env,**kwargs)
    prepare_online_training(model,settings['learning_starts'])
    model.set_logger(configure(str(root/'training_logs'),['csv','tensorboard']))
    completion=CompletionCallback(raw)
    rate_file=None
    try:
        if rate_schedule!='constant':
            from algorithms import OPTIMIZER_RATE_AUDIT_FIELDS

            rate_file=(root/'optimizer_rates.csv').open('x',newline='',encoding='utf-8')
            writer=csv.writer(rate_file)
            writer.writerow(OPTIMIZER_RATE_AUDIT_FIELDS)
            model.set_optimizer_episode_progress(0,len(raw.case_schedule.sequence))
            model.set_optimizer_rate_audit(writer.writerow)
        model.learn(total_timesteps=model.buffer_size+1,callback=[CheckpointCallback(
            save_freq=lock['checkpoint_interval'],save_path=str(root/'checkpoints')),completion])
        if (not raw.case_schedule.finished or model.replay_buffer.size()!=model.num_timesteps or
                set(completion.saved)!=set(map(str,milestones))):
            raise ValueError('Online collection finished without the exact case quotas and replay reconciliation')
        model.train(gradient_steps=settings['gradient_steps'],batch_size=settings['batch_size'])
        model.dump_logs()
        model.save(root/'final_model')
        model.save_replay_buffer(root/'replay_buffer.pkl')
    finally:
        if rate_file is not None:
            model.set_optimizer_rate_audit(None)
            rate_file.close()
        env.close()
    exposure=audit_exposure(root,manifest)
    counts=manifest['training_data']
    counts.update(collected_decisions=int(model.num_timesteps),final_replay_decisions=int(model.replay_buffer.size()),
                  gradient_updates=int(model._n_updates),exposure_by_scenario=exposure,
                  replay_buffer_sha256=sha(root/'replay_buffer.pkl'))
    if sum(c['decisions'] for c in exposure.values())!=model.num_timesteps:
        raise ValueError('Case ledger does not account for every stored training transition')
    manifest['completed_episodes']=sum(c['completed'] for c in exposure.values())
    manifest['final_model_sha256']=sha(root/'final_model.zip')
    if milestones:
        manifest['milestones']=completion.saved
    manifest['evidence_sha256']={name:sha(root/name) for name in (
        'completion_schedule.json','episode_returns.csv','training_exposure.csv','train_monitor.csv',
        'training_logs/progress.csv','solver_train/episode_outcomes.jsonl','solver_train/episode_scenarios.jsonl')}
    if rate_file is not None:
        manifest['evidence_sha256']['optimizer_rates.csv']=sha(root/'optimizer_rates.csv')
    write_json(root/'manifest.json',manifest)
    print(f'{algorithm}: {manifest["completed_episodes"]} complete episodes, {model.num_timesteps} real replay transitions',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm", choices=TRAINING_ALGORITHMS, required=True)
    p.add_argument("--bridge", default="out/python-rl-build/Release/MPC_RL_Bridge.exe")
    p.add_argument("--controller", default="out/python-rl-build/Release/MPC_DoubleLaneChange.exe")
    p.add_argument("--config", default="configs/strong_weights3.ini")
    p.add_argument("--train-config", default="configs/rl_training.ini")
    p.add_argument("--action-profile",choices=("qy1","weights2","weights3","full4"))
    p.add_argument("--set",action="append",default=[],help="Run-private rl/rl_reward.key=value delta")
    p.add_argument("--train-set",action="append",default=[],help="Run-private training/algorithm.key=value override")
    p.add_argument("--simfile", help="CarSim Simfile; defaults to carsim.simfile from config")
    p.add_argument("--validation-simfile", help="Distinct frozen validation CarSim case for joint selection")
    p.add_argument("--scenario-set", help="Legacy JSON collections or immutable dataset manifest")
    p.add_argument("--total-decisions", type=int, help="Exact interaction budget; overrides episode stopping")
    p.add_argument("--strong-config", default="configs/mpc_strong.ini")
    p.add_argument("--strong-case-map", type=Path, help="Frozen scenario-specific Strong MPC for --joint-selection")
    p.add_argument("--dual-segment-lock", type=Path, help="Frozen wave-balance reward and development selection contract")
    p.add_argument("--keep-training-traces", action="store_true",
                   help="Preserve every real CarSim training episode and its solver log")
    p.add_argument("--episodes", type=int,
                   help="Number of completed training episodes in this run")
    p.add_argument("--seed", type=int)
    p.add_argument("--eval-frequency", type=int)
    p.add_argument("--training-only", action="store_true",
                   help="Save models and checkpoints; leave evaluation to the suite")
    p.add_argument("--joint-selection", action="store_true",
                   help="Deterministically validate each checkpoint and select dual-error candidates")
    p.add_argument("--select-lateral-rmse", action="store_true",
                   help="Select the best completed validation model by lateral RMSE")
    p.add_argument("--lateral-key-segment", nargs=2, type=float, metavar=("START_M", "END_M"),
                   help="Rank by lateral RMSE on this station interval")
    p.add_argument("--require-lateral-improvement", action="store_true",
                   help="Require lower whole-run RMSE and peak absolute error than fixed MPC, "
                        "and cap the recovery peak when a key segment is specified")
    p.add_argument("--fixed-config", type=Path,
                   help="Fixed MPC baseline for comparison and validation limits")
    p.add_argument("--out", default="runs/python_rl")
    p.add_argument("--resume", help="Continue a Python SB3 model of the same algorithm")
    p.add_argument("--parity-blocks", type=int, default=10)
    p.add_argument("--tqc-profile", choices=("practical", "paper"),
                   help="Practical CPU profile: 3 critics x 25 quantiles, 2x256; paper: 5 critics, 3x512")
    p.add_argument("--tqc-drop", type=int,
                   help="Highest target quantiles removed per critic (paper tests 0..5)")
    p.add_argument('--all6-lock',type=Path,help='Train one new shared policy from the frozen six-case study')
    args = p.parse_args()
    if args.all6_lock:
        import sys

        allowed={'--all6-lock','--algorithm','--bridge','--out'}
        if {a.split('=',1)[0] for a in sys.argv[1:] if a.startswith('--')}-allowed:
            p.error('All-six configuration, seed, episode quotas and training settings come from --all6-lock')
        train_all6(args.all6_lock,args.algorithm,args.bridge,args.out)
        return
    if args.strong_case_map:
        if not args.joint_selection or args.dual_segment_lock:
            p.error('--strong-case-map requires --joint-selection and cannot alter a frozen wave selection')
        args.strong_case_map=str(args.strong_case_map.resolve(strict=True))
    segment_lock = None
    if args.dual_segment_lock:
        from dataset_manager import read_json,sha
        from dual_segment import load_lock
        args.dual_segment_lock=str(args.dual_segment_lock.resolve(strict=True))
        segment_lock=load_lock(args.dual_segment_lock)
        audit=read_json(Path(args.dual_segment_lock).with_name('reward_numeric_audit.json'))
        preflight=read_json(Path(args.dual_segment_lock).with_name('wave_preflight.json'))
        if (not audit['passed'] or not preflight['passed'] or preflight['wave_lock_sha256']!=sha(args.dual_segment_lock) or
            preflight['numeric_sha256']!=sha(Path(args.dual_segment_lock).with_name('reward_numeric_audit.json')) or
            args.joint_selection or args.resume or args.total_decisions is not None or
            args.action_profile or args.set or args.train_set or args.simfile or args.validation_simfile or
            args.tqc_drop is not None or args.tqc_profile is not None or not args.training_only or not args.keep_training_traces):
            p.error('Wave-balance runs require the numeric audit, fresh episode-based training and retained traces')
        args.config=segment_lock['policy_config']
        args.scenario_set=segment_lock['scenario_set']
        args.train_config=segment_lock['training_config']
        for key in ('episodes','seed','eval_frequency'):
            value=segment_lock['training_budget'][key]
            if getattr(args,key) not in (None,value):
                p.error(f'Unexpected wave-balance budget override: {key}')
            setattr(args,key,value)
    settings = load_training_settings(args.train_config,args.train_set)
    if settings.get('optimizer_rate_schedule','constant')!='constant':
        p.error('Scheduled optimizer rates require the locked --all6-lock completed-episode workflow')
    if segment_lock and any(settings[key]!=value for key,value in segment_lock['training_budget'].items()
                            if key not in ('episodes','seed','eval_frequency')):
        p.error('Wave-balance training settings differ from lock')
    if args.total_decisions is not None and args.total_decisions % settings['train_freq']:
        p.error("--total-decisions must be a multiple of train_freq for an exact budget")
    for arg, key in (("episodes", "episodes"), ("seed", "seed"),
                     ("eval_frequency", "eval_frequency"),
                     ("tqc_profile", "tqc_profile"), ("tqc_drop", "tqc_drop")):
        if getattr(args, arg) is None:
            setattr(args, arg, settings[key])
        settings[key] = getattr(args, arg)
    if args.episodes < 1 or args.eval_frequency < 1 or args.parity_blocks < 1:
        p.error("--episodes, --eval-frequency and --parity-blocks must be positive")
    if not 0 <= args.tqc_drop < settings["tqc_n_quantiles"]:
        p.error("--tqc-drop must be below tqc.n_quantiles")
    if args.lateral_key_segment is not None:
        start, end = args.lateral_key_segment
        if not (0 <= start < end and math.isfinite(end)):
            p.error("--lateral-key-segment requires finite positions with 0 <= start < end")
    args.select_lateral_rmse |= args.lateral_key_segment is not None or args.require_lateral_improvement
    if args.training_only and args.select_lateral_rmse:
        p.error("Online validation options cannot be used with --training-only")
    if args.fixed_config is not None:
        args.fixed_config = str(args.fixed_config.resolve(strict=True))
    from scenario_sets import training_source, SAMPLING_RULE, load_case_sets
    try:
        args.simfile = str(training_source(args.config,args.simfile,scenario_set=args.scenario_set,
            validation_simfile=args.validation_simfile,joint_selection=bool(args.joint_selection or segment_lock),
            include_test=not args.strong_case_map))
    except ValueError as exc:
        p.error(str(exc))
    if args.validation_simfile:
        args.validation_simfile = str(Path(args.validation_simfile).resolve(strict=True))
    source_sets = load_case_sets(args.scenario_set,include_test=not args.strong_case_map) if args.scenario_set else None
    scenario = (next(c for c in source_sets['train'] if Path(c['simfile'])==Path(args.simfile))
                if source_sets else read_scenario(args.simfile))
    if args.validation_simfile:
        validation_scenario = read_scenario(args.validation_simfile)
        from scenario_sets import describe_case
        train_physics=describe_case(args.simfile)
        validation_physics=describe_case(args.validation_simfile)
        if (same_scenario_content(scenario, validation_scenario) or
            train_physics['experiment_signature']==validation_physics['experiment_signature']):
            p.error("Validation Simfile/Parsfile contents match training")
        if train_physics['vehicle_sha256'] and validation_physics['vehicle_sha256'] and (
            train_physics['vehicle_sha256'],train_physics['io_sha256']) != (
            validation_physics['vehicle_sha256'],validation_physics['io_sha256']):
            p.error('Training and validation vehicle/I/O contracts differ')
    else:
        validation_scenario = None
    run_name = (f"{args.algorithm}_{scenario['speed_token']}_{args.episodes}episodes_"
                f"seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}")
    root = Path(args.out).resolve() / run_name
    root.mkdir(parents=True, exist_ok=False)
    if args.train_set:
        parser=configparser.ConfigParser(interpolation=None);parser.read(args.train_config,encoding="utf-8-sig")
        for item in args.train_set:
            key,value=item.split("=",1);section,field=key.split(".",1);parser.set(section,field,value)
        effective=root/"source_training.ini"
        with effective.open("x",encoding="utf-8") as file:parser.write(file)
        args.train_config=str(effective)
    sets = None
    if args.scenario_set:
        from scenario_sets import freeze_sets
        sets = freeze_sets(args.scenario_set, root / "scenario_sets",include_test=not args.strong_case_map)
    frozen_simfile = snapshot_scenario(scenario, root / "source_case")
    frozen_validation = snapshot_scenario(validation_scenario, root / "validation_case") if validation_scenario else None
    source_config = Path(args.config).resolve(strict=True)
    frozen_config = snapshot_config(source_config, root / "source_configs")
    if args.action_profile or args.set:
        from scenario import write_config_overrides
        frozen_config=write_config_overrides(frozen_config,frozen_config.parent/"run_delta.ini",profile=args.action_profile,overrides=args.set)
    strong_config = snapshot_config(args.strong_config, root / "strong_configs")
    fixed_config = None
    if not args.training_only or args.joint_selection:
        fixed_source = Path(args.fixed_config) if args.fixed_config else source_config.with_name("default.ini")
        if args.fixed_config is None and not fixed_source.is_file():
            fixed_source = DEFAULT_FIXED_CONFIG
        fixed_config = snapshot_config(fixed_source, root / "fixed_source_configs")
    config_hashes = controller_config_hashes(frozen_config)
    manifest = {**vars(args), "training_settings": settings, "scenario": scenario,
                "controller_config_sha256": config_hashes,
                "bridge": str(Path(args.bridge).resolve()),
                "config": str(source_config), "frozen_config": str(frozen_config),
                "fixed_config": str(fixed_config) if fixed_config else None,
                "simfile": str(Path(args.simfile).resolve()),
                "snapshot_simfile": str(frozen_simfile)}
    manifest["validation_scenario"] = validation_scenario
    manifest['training_config_sha256'] = hashlib.sha256(Path(args.train_config).read_bytes()).hexdigest()
    if args.scenario_set and 'dataset_version' in json.loads(Path(args.scenario_set).read_text(encoding='utf-8-sig')):
        from dataset_manager import load_dataset
        dataset, _ = load_dataset(args.scenario_set,verify_test_payload=not args.strong_case_map)
        manifest['dataset'] = {k:dataset[k] for k in ('dataset_name','dataset_version','dataset_hash','task_profile','sampling_strategy')}
        manifest['dataset'].update(random_seed=args.seed,
            scenario_ids={s:[c['scenario_id'] for c in sets[s]] for s in sets},
            scenario_signatures={c['scenario_id']:c['experiment_signature'] for cases in sets.values() for c in cases})
        # This frozen manifest is immutable provenance; runtime sources use the
        # run-private scenario_sets snapshots, never a reloaded mutable registry.
        shutil.copy2(args.scenario_set,root/'dataset_manifest.source.json')
    manifest["frozen_validation_simfile"] = str(frozen_validation) if frozen_validation else None
    manifest["weight_action_mode"] = resolve_config_value(frozen_config, "rl", "weight_action_mode", "legacy").lower()
    manifest["policy_action_dims"] = resolve_config_value(frozen_config, "rl", "policy_action_dims", "4")
    manifest["reward_mode"] = resolve_config_value(frozen_config, "rl_reward", "mode", "legacy").lower()
    if segment_lock:
        manifest['dual_segment_lock_sha256']=sha(args.dual_segment_lock)
    manifest["algorithm_design"] = (tqc_design(args.tqc_profile, args.tqc_drop, settings)
                                    if args.algorithm == "tqc" else
                                    deterministic_design(args.algorithm, settings))
    manifest["tire_model"] = "carsim_tire_carpet_from_zero_v2"
    manifest["training_data"] = {
        "scenario_sampling_rule": SAMPLING_RULE,
        "source": "online_carsim_closed_loop",
        "transition": "observation, requested_action, bridge_reward, next_observation, done",
        "vehicle_feedback": "current CarSim solver state via C++ bridge",
        "road_preview": "CarSim LTARG reference and road grip tables at current vehicle position",
        "replay_prefilled": False,
        "synthetic_rollouts": False,
        "fixed_mpc_labels": False,
        "validation_used_for_updates": False,
        "weights_initialization": "resumed_model" if args.resume else "random",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if Path(args.train_config).resolve() != root / "source_training.ini":
        shutil.copy2(args.train_config, root / "source_training.ini")
    args.simfile = str(frozen_simfile)
    args.config = str(frozen_config)
    parity = check_neutral_parity(args.bridge, args.controller, args.config,
                                  args.simfile, root / "neutral_parity", args.parity_blocks)
    manifest["neutral_parity"] = parity
    manifest["reward_scheme"] = parity["reward_scheme"]
    baseline_limits = None
    if args.require_lateral_improvement:
        baseline = fixed_episode(args.controller, args.simfile, root / "validation_fixed", fixed_config)
        parity_trace, = (root / "neutral_parity" / "fixed").glob("*/simulation.csv")
        require_same_distance(parity_trace, baseline["trace"])
        if baseline["qp_failures"] != 0:
            raise ValueError("The fixed validation baseline must complete with zero QP failures")
        baseline_limits = lateral_validation_metrics(baseline["trace"], args.lateral_key_segment)
        manifest["lateral_validation_baseline"] = baseline_limits
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    train_env = Monitor(TrainingEnv(args.bridge, args.config, args.simfile, root / "solver_train"),
                        filename=str(root / "train_monitor.csv"))
    train_env.unwrapped.keep_training_traces = args.keep_training_traces
    if sets:
        train_env.unwrapped.scenario_pool = [Path(c['frozen_simfile']) for c in sets['train']]
        manifest['scenario_sets'] = sets
    manifest['selection_split'] = ('validation' if sets or frozen_validation else 'training_case_diagnostic')
    validation = None
    cls = TRAINING_ALGORITHMS[args.algorithm]
    try:
        manifest["observation_profile"] = train_env.unwrapped.observation_profile
        manifest['policy_action_names'] = list(train_env.unwrapped.policy_action_names)
        manifest['action_mapping_version'] = train_env.unwrapped.action_mapping_version
        manifest["observation_dim"] = train_env.observation_space.shape[0]
        if args.resume:
            from action_mapping import check_model_contract
            check_model_contract(args.resume, args.config)
            model_path = Path(args.resume).resolve()
            previous_manifest = next((parent / "manifest.json" for parent in model_path.parents
                                      if (parent / "manifest.json").is_file()), None)
            if previous_manifest is None:
                raise ValueError("Resume requires a run manifest with the current reward scheme")
            previous = json.loads(previous_manifest.read_text(encoding="utf-8"))
            if (previous.get("reward_scheme") != manifest["reward_scheme"] or
                previous.get('dataset',{}).get('dataset_hash') != manifest.get('dataset',{}).get('dataset_hash') or
                previous.get("weight_action_mode", "legacy") != manifest["weight_action_mode"] or
                previous.get("policy_action_dims", "4") != manifest["policy_action_dims"] or
                previous.get("reward_mode", "legacy") != manifest["reward_mode"] or
                previous.get("observation_profile") != manifest["observation_profile"] or
                previous.get("tire_model") != manifest["tire_model"] or
                previous.get("algorithm_design") != manifest["algorithm_design"] or
                not isinstance(previous.get("controller_config_sha256"), dict) or
                any(previous["controller_config_sha256"].get(name) != digest
                    for name, digest in config_hashes.items()) or
                previous.get("scenario", {}).get("parsfile_sha256") != scenario["parsfile_sha256"] or
                previous.get("scenario", {}).get("simfile_sha256") != scenario["simfile_sha256"]):
                raise ValueError("Resumed model design, controller config or scenario differs; start a fresh run")
            model = cls.load(args.resume, env=train_env, tensorboard_log=str(root / "tensorboard"))
            if abs(model.gamma - parity["gamma_per_decision"]) > 1e-12:
                raise ValueError("Resumed model gamma differs from C++ decision discount")
        else:
            kwargs = dict(seed=args.seed, verbose=1, tensorboard_log=str(root / "tensorboard"),
                          gamma=parity["gamma_per_decision"], **manifest["algorithm_design"])
            if args.algorithm in ("ddpg", "td3"):
                sigma = settings[f"{args.algorithm}_exploration_noise_sigma"]
                dims = train_env.action_space.shape[0]
                kwargs["action_noise"] = NormalActionNoise(np.zeros(dims), np.full(dims, sigma))
            model = cls("MlpPolicy", train_env, **kwargs)
        prepare_online_training(model, settings["learning_starts"])
        from stable_baselines3.common.logger import configure
        model.set_logger(configure(str(root / "training_logs"), ["csv", "tensorboard"]))
        manifest["training_start_timesteps"] = int(model.num_timesteps)
        start_updates = int(model._n_updates)
        manifest["training_data"].update(
            initial_replay_decisions=int(model.replay_buffer.size()),
            warmup_decisions=settings["learning_starts"])
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        callbacks = [CheckpointCallback(save_freq=args.eval_frequency,
                                        save_path=str(root / "checkpoints"))]
        if args.total_decisions is None:
            callbacks.append(StopTrainingOnMaxEpisodes(max_episodes=args.episodes, verbose=1))
        elif args.total_decisions < 1:
            p.error("--total-decisions must be positive")
        joint_validator = None
        if args.joint_selection or segment_lock:
            from joint_validation import DualSegmentValidator, JointValidator, JointValidationCallback
            validation_cases = ([c['frozen_simfile'] for c in sets['validation']] if sets else
                                [str(frozen_validation) if frozen_validation else args.simfile])
            if not validation_cases:
                raise ValueError("Scenario set requires real validation cases for joint selection")
            if segment_lock:
                joint_validator=DualSegmentValidator(root,args.bridge,args.config,validation_cases,args.seed,segment_lock)
            else:
                joint_validator = JointValidator(root, args.bridge, args.controller, args.config,
                    validation_cases, fixed_config, strong_config, args.seed, config_hashes,
                    strong_case_map=args.strong_case_map)
            callbacks.append(JointValidationCallback(joint_validator, args.eval_frequency))
        if not args.training_only and not args.joint_selection:
            validation_args = (args.bridge, args.config, args.simfile, root / "solver_validation")
            validation = Monitor(
                LateralValidationEnv(*validation_args, key_segment=args.lateral_key_segment,
                                     baseline=baseline_limits)
                if args.select_lateral_rmse else CarSimMPCEnv(*validation_args))
            evaluator = EvalCallback(validation, best_model_save_path=str(root / "best"),
                                     log_path=str(root / "validation"),
                                     eval_freq=args.eval_frequency, n_eval_episodes=1,
                                     deterministic=True)
            if args.select_lateral_rmse:
                evaluator.best_mean_reward = REJECTED_LATERAL_SCORE
            callbacks.insert(1, evaluator)
        model.learn(total_timesteps=args.total_decisions or 2_147_483_647, callback=callbacks,
                    reset_num_timesteps=not bool(args.resume))
        model.save(root / "final_model")
        if joint_validator is not None:
            joint_validator.evaluate(model, root / "final_model.zip", diagnostic=True)
        manifest["training_data"].update(
            collected_decisions=int(model.num_timesteps) - manifest["training_start_timesteps"],
            final_replay_decisions=int(model.replay_buffer.size()),
            gradient_updates=int(model._n_updates) - start_updates,
            decisions_by_simfile=dict(train_env.unwrapped.scenario_decision_counts))
        manifest['training_data']['exposure_by_scenario'] = {
            c.get('scenario_id',c['frozen_simfile']):train_env.unwrapped.scenario_exposure.get(
                c['frozen_simfile'],dict(episodes=0,completed=0,decisions=0,reward_sum=0.,qp_failures=0))
            for c in sets['train']} if sets else dict(train_env.unwrapped.scenario_exposure)
        if sum(train_env.unwrapped.scenario_decision_counts.values())!=manifest['training_data']['collected_decisions']:
            raise RuntimeError('Real environment decision counts differ from learner interaction budget')
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        best_model = root / "best" / "best_model.zip"
    finally:
        train_env.close()
        if validation is not None:
            validation.close()
    if args.training_only:
        print(f"Final model: {root / 'final_model.zip'}")
        return
    evaluate_models(args.algorithm, [root / "final_model.zip"], args.bridge, args.config,
                    args.simfile, [args.seed], root / "evaluation", args.controller,
                    fixed_config)
    if best_model.is_file():
        evaluate_models(args.algorithm, [best_model], args.bridge, args.config,
                        args.simfile, [args.seed], root / "best_evaluation", args.controller,
                        fixed_config)
    selection_label = ("验证关键段横向 RMSE 最小模型" if args.lateral_key_segment is not None else
                       "验证横向 RMSE 最小模型" if args.select_lateral_rmse else "验证回报最高模型")
    (root / "文件说明.txt").write_text(
        f"训练：{args.algorithm.upper()}，目标 {args.episodes} 回合，种子 {args.seed}\n"
        f"CarSim 目标车速：{scenario['target_speed_kmh'] if scenario['target_speed_kmh'] is not None else '非单一恒定值'} km/h（实际车速见报告）\n"
        f"工况参数：{scenario['parsfile']}\nSHA-256：{scenario['parsfile_sha256']}\n"
        "final_model.zip：最终模型\n"
        f"best/best_model.zip：{selection_label}（有合格验证时）\n"
        "train_monitor.csv：每回合回报与长度；validation/evaluations.npz：验证数据\n"
        "evaluation/training_and_control_report.html：训练与控制对照汇总\n"
        "best_evaluation/training_and_control_report.html：验证最佳模型与固定 MPC 对照（有验证时）\n"
        "evaluation/seed_*/ 下的 report.html：C++ 完整控制图与指标\n"
        "checkpoints/：按决策步数保存的中间检查点；tensorboard/：训练日志\n",
        encoding="utf-8")
    print(f"训练与控制汇总报告: {root / 'evaluation' / 'training_and_control_report.html'}")


if __name__ == "__main__":
    main()
