"""Freeze, train and replay the physical-gate residual TQC comparison."""
import argparse
import csv
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from action_mapping import check_model_contract
from algorithms import ALGORITHMS, ConfiguredTQC
from condition_aware_tqc import (ACTION_NAMES, RESIDUAL_LIMIT, ConditionAwareResidualTQC,
                                 FrozenActor, ResidualActionEnv, condition_gate, policy_step)
from dataset_manager import physical_fields, read_json, sha, write_json
from envs.carsim_mpc_env import CarSimMPCEnv
from fast_adaptation import replay_row
from multi_case import audit_exposure, load_study, parameter_point, verify_replay_rewards, verify_training_runs
from publish_report import table, write_table
from report import control_trace
from residual_adaptation import PRIMARY, SECONDARY, identity
from scenario import controller_policy_signature, snapshot_config, snapshot_scenario
from scenario_sets import describe_case
from train import TrainingEnv, controller_config_hashes, load_training_settings, prepare_online_training, tqc_design


HARD = {(70.,.6):1, (75.,.8):2, (80.,.8):1}
PROTECTED = {(60.,.8), (65.,.8), (70.,.8)}
STAGES = (100,200,300,400,500,600)
ARCHIVE = Path('reports/published/all6_residual_adaptation_20261130_170444')


def load_reference(study, bridge, *, verify_models=False):
    lock,_,baseline=load_study(study,bridge=bridge)
    replay=study.parent/'replay'
    native=table(replay/'policy_replay_metrics.csv')
    sealed=read_json(replay/'replay_lock.json')
    if (sealed['study_lock_sha256']!=sha(study) or
            sealed['policy_replay_metrics_sha256']!=sha(replay/'policy_replay_metrics.csv') or len(native)!=18 or
            any(sha(r['trace'])!=r['trace_sha256'] for r in native)):
        raise ValueError('The formal reference native replay changed')
    if verify_models:
        models=verify_training_runs(study,lock,[study.parent/a for a in ('ddpg','td3','tqc')])
        if models!=sealed['models']:
            raise ValueError('A uses the latest 3000-episode frozen DDPG, TD3 and TQC models')
    model=study.parent/'tqc'/'final_model.zip'
    tqc=read_json(study.parent/'tqc'/'manifest.json')
    if (tqc['completed_episodes']!=3000 or sha(model)!=sealed['models']['tqc']['final_sha256'] or
            lock['baseline_version']!='all6_static_joint_horizon_v1' or lock['observation_dim']!=20):
        raise ValueError('Expected the sealed final TQC and the joint fixed baseline')
    return lock,baseline,model,{(r['physical_signature'],r['controller']):r for r in native}


def checked_cases(lock, baseline, model):
    all_cases={}
    for sig,case in lock['cases'].items():
        item=baseline['cases'][sig]
        speed,grip=item['speed_kmh'],item['road_mu']
        native=describe_case(case['simfile'])
        physical=physical_fields(native)
        contract=controller_policy_signature(case['config'])
        expected_nc={60:13,65:13,70:12 if grip==.6 else 13,75:13,80:11}[speed]
        if (native['experiment_signature']!=sig or float(physical['target_speed_kmh'])!=speed or
                float(physical['road_friction'])!=grip or contract['mpc.nc']!=(expected_nc,) or
                contract['mpc.dt_s']!=(.04,) or contract['rl.decision_steps']!=(2,) or
                contract['rl.max_weight_ratio_per_decision']!=(1.30,) or
                contract['rl.max_np_change_per_decision']!=(2,) or
                parameter_point(case['config'])!=parameter_point(item['baselines']['weak']['config'])):
            raise ValueError('The physical source or frozen Weak-centered control contract differs')
        check_model_contract(model,case['config'],simfile=case['simfile'])
        all_cases[sig]=dict(case,speed_kmh=speed,road_mu=grip,gate=condition_gate(speed,grip),
                            focus_wave=HARD.get((speed,grip)))
    if ({(i['speed_kmh'],i['road_mu']) for i in all_cases.values() if i['gate']==0}!=PROTECTED or
            {(i['speed_kmh'],i['road_mu']) for i in all_cases.values() if i['gate']>0}!=set(HARD)):
        raise ValueError('Unexpected six-case physical partition')
    return all_cases


def write_archive_check(archive, output):
    sums=archive/'SHA256SUMS'
    from publish_report import archived_sha

    inventory=[]
    for line in sums.read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1)
        if archived_sha(archive/name)!=digest:
            raise ValueError(f'Prior archive SHA failed: {name}')
        inventory.append(name)
    write_json(output,dict(report=archive.name,files_verified=len(inventory),manifest_sha256=sha(sums)),exclusive=True)


def initialize(root, study, bridge):
    study,bridge,root=study.resolve(strict=True),bridge.resolve(strict=True),root.resolve()
    lock,baseline,model,native=load_reference(study,bridge,verify_models=True)
    cases=checked_cases(lock,baseline,model)
    root.mkdir(parents=True,exist_ok=False)
    write_archive_check(ARCHIVE.resolve(strict=True),root/'history_check.json')
    write_json(root/'protocol.json',dict(version='condition_aware_residual_tqc_v1',
               source_study=str(study),source_study_sha256=sha(study),base_model=str(model),base_model_sha256=sha(model),
               source_replay_sha256=sha(study.parent/'replay'/'policy_replay_metrics.csv'),
               baseline_map_sha256=lock['baseline_map_sha256'],bridge=str(bridge),bridge_sha256=sha(bridge),
               seed=42,hard_cases=[sig for sig,c in cases.items() if c['gate']>0],episodes_per_case=200,
               milestones=list(STAGES),reward='joint_tracking_wave_balance_v2',regularization_weight=0,
               offline_regularization_candidate=.01,
               reward_note='Matched B/C uses unmodified v2. Audit the candidate regularizer on real emitted deltas.',
               residual_per_axis_limit=RESIDUAL_LIMIT,gate='clip(max((speed_kmh-70)/10,(0.8-road_mu)/0.2),0,1)',
               entropy=dict(coordinates='normalized residual command before .25 amplitude scaling',
                            target=-4,automatic=True),
               optimization=dict(actor_lr=5e-5,critic_lr=3e-4,batch_size=256,tau=.005,critics=3,quantiles=25,drop=2,
                                 residual_actor_layers=[128,128],critic_initialization_C='new',
                                 replay_pool='empty for B and C',optimizer='new for B and C',
                                 B_initial_weights='formal actor, critic and target critic',
                                 training_budget='paired completed case quotas and identical added CarSim decisions and gradient updates'),
               acceptance=dict(focus_peak_and_mae_min_gain=.10,other_lateral_max_loss=.02,
                               require_legal_all=True,protected='identical normalized decisions and states',
                               final_selection='600-episode final, same model on all six cases'),
               follow_up=dict(only_after_all_600_episode_acceptance=True,seed=43,
                              episodes_per_case=200,additional_training_for_seed42=0),
               case_facts={sig:{k:c[k] for k in ('scenario_id','speed_kmh','road_mu','gate','focus_wave')}
                           for sig,c in cases.items()}),exclusive=True)
    return root/'protocol.json'


def restore(root):
    plan=read_json(root/'protocol.json')
    study,bridge=Path(plan['source_study']),Path(plan['bridge'])
    if sha(study)!=plan['source_study_sha256'] or sha(bridge)!=plan['bridge_sha256']:
        raise ValueError('The frozen training source or executable changed')
    lock,baseline,model,native=load_reference(study,bridge)
    if sha(model)!=plan['base_model_sha256'] or sha(study.parent/'replay'/'policy_replay_metrics.csv')!=plan['source_replay_sha256']:
        raise ValueError('A changed after freezing the experiment')
    return plan,lock,baseline,model,native,checked_cases(lock,baseline,model)


class EpisodeSnapshots(BaseCallback):
    def __init__(self, schedule, root):
        super().__init__()
        self.schedule=schedule
        self.root=root
        self.saved={}
        self.pending=None

    def _on_rollout_start(self):
        if self.pending:
            episode,decisions=self.pending
            target=self.root/'milestones'/f'episode_{episode}.zip'
            self.model.save(target)
            self.saved[str(episode)]=dict(decisions=decisions,sha256=sha(target))
            self.pending=None

    def _on_step(self):
        if self.locals['dones'][0]:
            episode=self.schedule.completed
            if episode % 50==0:
                print(f'completed {episode}/{len(self.schedule.sequence)}, decisions {self.num_timesteps}',flush=True)
            if episode in STAGES[:-1] and str(episode) not in self.saved:
                self.pending=(episode,self.num_timesteps)
        if not self.schedule.finished:
            if self.model.replay_buffer.size()>=self.model.buffer_size:
                raise ValueError('Training exceeded the frozen replay capacity')
            return True
        values=self.locals
        model=self.model
        model._update_info_buffer(values['infos'],values['dones'])
        model._store_transition(model.replay_buffer,values['buffer_actions'],values['new_obs'],
                                values['rewards'],values['dones'],values['infos'])
        model._episode_num+=1
        return False


def component_fields():
    return ['gate',*(f'{part}_{key}' for part in ('unit','base','delta','requested','final','effective','clipped')
                     for key in ACTION_NAMES)]


def component_values(parts):
    return [parts['gate'],*(float(x) for key in ('unit','base','delta','requested','final','effective','clipped')
                           for x in parts[key])]


def train(root, arm, seed=None):
    root=root.resolve(strict=True)
    plan,lock,_,model_path,_,cases=restore(root)
    seed=plan['seed'] if seed is None else seed
    label=arm if seed==plan['seed'] else f'{arm}_seed{seed}'
    dest=root/label
    dest.mkdir(exist_ok=False)
    (dest/'milestones').mkdir()
    hard={}
    for sig in plan['hard_cases']:
        case=cases[sig]
        folder=dest/'cases'/case['scenario_id']
        cfg=snapshot_config(case['config'],folder/'config')
        sim=snapshot_scenario(describe_case(case['simfile']),folder/'source')
        if controller_config_hashes(cfg)!=case['config_chain_sha256']:
            raise ValueError('Training snapshot changed the control configuration')
        hard[sig]=dict(case,config=str(cfg),simfile=str(sim))
    first=next(iter(hard.values()))
    native=TrainingEnv(plan['bridge'],first['config'],first['simfile'],dest/'solver_train')
    native.keep_training_traces=True
    native.bind_case_schedule([(i['simfile'],i['config']) for i in hard.values()],plan['episodes_per_case'],seed)
    native.transition_cases=list(hard.values())
    settings=load_training_settings(lock['training_config'])
    settings.update(tqc_actor_learning_rate=5e-5,tqc_critic_learning_rate=3e-4,batch_size=256,tau=.005,
                    buffer_size=100000)
    design=tqc_design(settings['tqc_profile'],2,settings)
    if arm=='C':
        design['policy_kwargs']['net_arch']=dict(pi=[128,128],qf=design['policy_kwargs']['net_arch'])
    frozen=FrozenActor(model_path) if arm=='C' else None
    callback=EpisodeSnapshots(native.case_schedule,dest)
    write_json(dest/'completion_schedule.json',dict(case_ids=[i['scenario_id'] for i in hard.values()],
               indices=native.case_schedule.sequence,seed=seed,episodes_per_case=plan['episodes_per_case']),exclusive=True)
    manifest=dict(arm=arm,seed=seed,episodes_per_case=plan['episodes_per_case'],case_contracts=hard,
                  protocol_sha256=sha(root/'protocol.json'),frozen_policy_sha256=plan['base_model_sha256'],
                  initial_replay_size=0,optimizer_reused=False,critic_reused=arm=='B',design=design,
                  action_semantics='normalized_residual' if arm=='C' else 'full_normalized_mpc_request')
    with (dest/'training_residual_actions.csv').open('w',encoding='utf-8',newline='') as log:
        writer=csv.writer(log)
        if arm=='C':
            writer.writerow(['episode','decision',*component_fields()])
            def record(parts):
                writer.writerow([native._episode_id,native._episode_decisions,*component_values(parts)])

            inner=ResidualActionEnv(native,frozen,[(i['speed_kmh'],i['road_mu']) for i in hard.values()],record=record)
        else:
            inner=native
        env=Monitor(inner,filename=str(dest/'train_monitor.csv'))
        cls=ConditionAwareResidualTQC if arm=='C' else ConfiguredTQC
        agent=cls('MlpPolicy',env,**design,seed=seed,verbose=1,gamma=first['parity']['gamma_per_decision'],device='cpu')
        if arm=='B':
            base=ALGORITHMS['tqc'].load(model_path,device='cpu')
            agent.policy.load_state_dict(base.policy.state_dict(),strict=True)
            del base
        else:
            initial=agent.predict(np.zeros(20,dtype=np.float32),deterministic=True)[0]
            np.testing.assert_array_equal(initial,np.zeros(4))
            agent.save(dest/'initial_model')
        try:
            prepare_online_training(agent,settings['learning_starts'])
            agent.set_logger(configure(str(dest/'training_logs'),['csv']))
            agent.learn(total_timesteps=agent.buffer_size+1,callback=callback)
            if (not native.case_schedule.finished or len(callback.saved)!=len(STAGES)-1 or
                    agent.replay_buffer.size()!=agent.num_timesteps):
                raise RuntimeError('Incomplete or inconsistent online CarSim training')
            agent.train(gradient_steps=1,batch_size=settings['batch_size'])
            agent.dump_logs()
            agent.save(dest/'final_model')
            agent.save_replay_buffer(dest/'replay_buffer.pkl')
        finally:
            env.close()
    exposure=audit_exposure(dest,manifest)
    count=agent.replay_buffer.size()
    if int(agent._n_updates)!=count-settings['learning_starts']:
        raise RuntimeError('Gradient updates do not match the measured decision budget')
    if frozen:
        frozen.require_unchanged()
        log=table(dest/'training_residual_actions.csv')
        units=np.array([[float(r[f'unit_{k}']) for k in ACTION_NAMES] for r in log])
        np.testing.assert_allclose(units,agent.replay_buffer.actions[:count,0],rtol=0,atol=1.2e-7)
        for segment in (r for r in table(dest/'episode_returns.csv')):
            episode=int(segment['episode'])
            data=control_trace(dest/'solver_train'/f'episode_{episode:06d}'/'bridge_trace.csv')
            actions=np.column_stack([data[f'action_{k}_normalized'][::2] for k in ACTION_NAMES])
            # Slice directly by the independently verified Monitor decision ledger.
            start=0 if episode==1 else stop
            stop=start+int(segment['decisions'])
            emitted=np.array([[float(r[f'final_{k}']) for k in ACTION_NAMES] for r in log[start:stop]])
            np.testing.assert_allclose(emitted,actions,atol=1e-12,rtol=0)
        manifest['frozen_tensor_sha256']=frozen.initial_digest
    evidence=['completion_schedule.json','episode_returns.csv','training_exposure.csv','train_monitor.csv',
              'training_logs/progress.csv','solver_train/episode_outcomes.jsonl','solver_train/episode_scenarios.jsonl']
    if arm=='C':
        evidence+=['training_residual_actions.csv','initial_model.zip']
    manifest.update(completed_episodes=sum(i['completed'] for i in exposure.values()),milestones=callback.saved,
                    final_model_sha256=sha(dest/'final_model.zip'),evidence_sha256={name:sha(dest/name) for name in evidence},
                    training_data=dict(collected_decisions=count,gradient_updates=int(agent._n_updates),
                        replay_buffer_sha256=sha(dest/'replay_buffer.pkl'),exposure_by_scenario=exposure))
    verify_replay_rewards(dest,manifest)
    write_json(dest/'manifest.json',manifest,exclusive=True)
    print(f'{label} complete: {manifest["completed_episodes"]} episodes, {count} real decisions',flush=True)


def run_composite(frozen, residual, case, bridge, output, *, seed=42):
    env=CarSimMPCEnv(bridge,case['config'],case['simfile'],output/'solver')
    total=0.
    gate=condition_gate(case['speed_kmh'],case['road_mu']) if residual is not None else 0.
    try:
        observation,_=env.reset(seed=seed)
        with (output/'action_components.csv').open('x',encoding='utf-8',newline='') as fp:
            writer=csv.writer(fp)
            writer.writerow(['decision','x_m','ey_m','reward',*component_fields(),*(f'obs_{i}' for i in range(20))])
            for count in range(1,241):
                parts=policy_step(frozen,residual,observation,gate)
                previous=observation
                observation,reward,term,trunc,info=env.step(parts['final'])
                total+=reward
                writer.writerow([count,info['x_m'],info['ey_m'],reward,*component_values(parts),*previous])
                if term or trunc:
                    break
            else:
                raise RuntimeError('Native playback exceeded 240 CarSim decisions')
        env.export_report('residual_tqc')
    finally:
        env.close()
    trace=output/'solver'/'episode_000001'/'bridge_trace.csv'
    return dict(trace=str(trace),terminated=term,truncated=trunc,failed=info['failed'],decisions=count,**{'return':total})


def protection(case, new, original):
    trace=Path(new['trace'])
    raw=control_trace(trace)
    ref=control_trace(original['trace'])
    fields=('time_s','x_m','y_m','vx_mps','ey_m','epsi_rad','steer_rad','actual_steer_rad',
            'yaw_rate_radps','measured_beta_rad','body_ay_mps2',*ACTION_NAMES,
            *(f'action_{k}_normalized' for k in ACTION_NAMES),
            *(f'target_{k}' for k in ACTION_NAMES))
    gaps={k:float(np.max(np.abs(raw[k]-ref[k]))) if len(raw[k])==len(ref[k]) else None for k in fields}
    passed=bool(new['legal'] and original['legal']=='True' and all(v==0 for v in gaps.values()))
    return dict(scenario_id=case['scenario_id'],speed_kmh=case['speed_kmh'],road_mu=case['road_mu'],
                gate=case['gate'],samples=len(raw['ey_m']),reference_samples=len(ref['ey_m']),passed=passed,
                reference_sha256=original['trace_sha256'],trace_sha256=new['trace_sha256'],**gaps)


def preflight(root):
    plan,lock,baseline,path,native,cases=restore(root)
    frozen=FrozenActor(path)
    evidence=[]
    for sig,case in cases.items():
        # Zero residual and protected bypass both route the exact archived base actor.
        probe_case=dict(case,speed_kmh=case['speed_kmh'],road_mu=case['road_mu'])
        class Zero:
            def predict(self, observation, deterministic):
                return np.zeros(4,dtype=np.float32), None

        result=run_composite(frozen,Zero(),probe_case,plan['bridge'],root/'zero_preflight'/case['scenario_id'])
        metrics,_=replay_row(result,case,case['config'])
        evidence.append(protection(case,metrics,native[sig,'tqc']))
    frozen.require_unchanged()
    write_table(root/'zero_initial_parity.csv',evidence)
    if not all(r['passed'] for r in evidence):
        raise ValueError('Zero-initialized composition does not reproduce the sealed TQC')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--study',type=Path)
    parser.add_argument('--bridge',type=Path)
    parser.add_argument('--arm',choices=('B','C'))
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.arm:
        train(args.run,args.arm,args.seed)
    elif args.preflight:
        preflight(args.run)
    elif args.study and args.bridge:
        initialize(args.run,args.study,args.bridge)
    else:
        parser.error('Specify --study and --bridge, --preflight, or --arm')
