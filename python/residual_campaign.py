"""Run the fixed-budget residual, optimizer and quantile CarSim comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle

import numpy as np

from algorithms import ALGORITHMS as MODELS, tqc_target_probe
from dataset_manager import read_json, sha, write_json
from fast_adaptation import ALGORITHMS, run_trials, training_lock
from joint_horizon_report import compare_budget
from multi_case import load_study, replay_study, verify_training_runs
from publish_report import table, write_table
from report import control_trace
from residual_adaptation import PRIMARY, SECONDARY, prepare_followup
from targeted_tracking import checkpoint_at, checkpoint_replays


MILESTONES = (600,1200,1800,2400,3000)
DECAY = 'training.optimizer_rate_schedule=late_decay_v1'


def safely_train(study, bridge, algorithms=ALGORITHMS):
    folder=study.parent
    replay=folder/'replay'
    if (replay/'replay_lock.json').is_file():
        return replay
    completed=[algo for algo in algorithms if (folder/algo/'final_model.zip').is_file()]
    if len(completed)==len(algorithms):
        replay_study(study,[folder/a for a in algorithms],replay,bridge,algorithms=algorithms)
    elif not completed and not any((folder/a).exists() for a in algorithms):
        run_trials([(study,algorithms)],bridge,parallel_algorithms=True)
    else:
        raise RuntimeError(f'Trial is unfinished or interrupted: {folder}')
    return replay


def verified_rows(study, bridge, algorithms=ALGORITHMS):
    lock,_,_=load_study(study,bridge=bridge)
    replay=study.parent/'replay'
    facts=read_json(replay/'replay_lock.json')
    models=verify_training_runs(study,lock,[study.parent/a for a in algorithms],algorithms=algorithms)
    path=replay/'policy_replay_metrics.csv'
    if facts['study_lock_sha256']!=sha(study) or facts['policy_replay_metrics_sha256']!=sha(path) or facts['models']!=models:
        raise ValueError(f'Replay and model inventory changed: {replay}')
    rows=table(path)
    if len(rows)!=6*len(algorithms) or len({(r['scenario_id'],r['controller']) for r in rows})!=len(rows):
        raise ValueError(f'Incomplete replay evidence: {replay}')
    return rows


def score(rows, reference, algorithm):
    pair={(r['scenario_id'],r['controller']):r for r in reference}
    selected=[r for r in rows if r['controller']==algorithm]
    if len(selected)!=6:
        raise ValueError('An algorithm comparison requires all six cases')
    metrics=(*PRIMARY,*SECONDARY)
    gains=np.array([[100*(1-float(r[k])/float(pair[r['scenario_id'],algorithm][k])) for k in metrics]
                    for r in selected])
    average=gains.mean(axis=0)
    detail={k:float(v) for k,v in zip(metrics,average,strict=True)}
    return dict(algorithm=algorithm,safe=all(r['legal']=='True' and r['qp_failures']=='0' for r in selected),
                mean_primary_gain_pct=float(gains[:,:len(PRIMARY)].mean()),
                worst_primary_gain_pct=float(gains[:,:len(PRIMARY)].min()),**detail)


def train_arm(template, root, protocol, bridge, label, *, algorithms=ALGORITHMS, overrides=None, formal=False):
    folder=root/label
    study=folder/'study_lock.json'
    if not study.is_file():
        study=training_lock(template,folder,protocol,phase=label,seed=read_json(protocol)['seed'],
                            overrides=overrides,episodes_per_case=500 if formal else 100)
        if formal:
            lock=read_json(study)
            lock['episode_milestones']=list(MILESTONES[:-1])
            # Preserve the actual episode snapshots without retaining thousands of extra model copies.
            lock['checkpoint_interval']=1000
            write_json(study,lock)
    safely_train(study,bridge,algorithms)
    return study


def tqc_diagnostics(study, rows, drop):
    run=study.parent/'tqc'
    manifest=read_json(run/'manifest.json')
    source=run/'replay_buffer.pkl'
    if manifest['training_data']['replay_buffer_sha256']!=sha(source):
        raise ValueError('The trained TQC replay buffer changed')
    with source.open('rb') as file:
        buffer=pickle.load(file)
    latest={}; start=0
    for row in table(run/'episode_returns.csv'):
        end=start+int(row['decisions'])
        if row['completed']=='True':
            latest[row['scenario_id']]=(start,end)
        start=end
    if start!=buffer.size():
        raise ValueError('TQC replay buffer and episode ledger disagree')
    output=[]
    for r in rows:
        start,end=latest[r['scenario_id']]
        transitions=[dict(observation=buffer.observations[i,0],next_observation=buffer.next_observations[i,0],
                          reward=float(buffer.rewards[i,0]),terminated=bool(buffer.dones[i,0]),
                          truncated=bool(buffer.timeouts[i,0])) for i in range(start,end)]
        diag=tqc_target_probe(run/'final_model.zip',transitions,draws=8)
        if diag['drop_per_critic']!=drop or diag['next_quantiles']['retained']!=3*(25-drop):
            raise ValueError('Loaded TQC target clipping differs from the planned candidate')
        control=control_trace(r['trace'])
        stride=2
        saturated={f'{k}_saturation':float(np.mean(np.abs(control[f'action_{k}_normalized'][::stride])>=.98))
                   for k in ('np','q_y','q_psi','r_delta')}
        output.append({k:r[k] for k in ('scenario_id','speed_kmh','road_mu','legal','qp_failures','model_sha256',
                                        *PRIMARY,*SECONDARY)} |
                      dict(drop=drop,alpha=diag['alpha'],native_training_transitions=len(transitions),
                           diagnostic='trained critic targets on the final completed training episode for the case') |
                      diag['next_quantiles'] | saturated)
    return output


def run(root, fixed_bridge, fixed_controller, legacy_bridge, historical_3000):
    root=root.resolve(strict=True)
    source_path=root/'protocol.json'
    source_protocol=read_json(source_path)
    reference=Path(source_protocol['reference_study'])
    if sha(reference)!=source_protocol['reference_sha256']:
        raise ValueError('Arm A changed')
    old_rows=verified_rows(reference,legacy_bridge)
    definitions={'A':(reference,legacy_bridge),
                 'B':(root/'B_600'/'study_lock.json',legacy_bridge),
                 'B_fixed16':(root/'B_fixed16_600'/'study_lock.json',fixed_bridge)}
    collected={name:verified_rows(study,bridge) for name,(study,bridge) in definitions.items()}
    trial_evidence=lambda name: [dict(arm=name,**score(collected[name],old_rows,a)) for a in ALGORITHMS]
    first=[s for name in ('B','B_fixed16') for s in trial_evidence(name)]
    explore=any(all(s['safe'] for s in first if s['arm']==name) and any(
        s['mean_primary_gain_pct']>0 for s in first if s['arm']==name) for name in ('B','B_fixed16'))
    protocol=root/'mechanism_protocol.json'
    frozen=dict(seed=source_protocol['seed'],reference_sha256=sha(reference),residual_protocol_sha256=sha(source_path),
                pilot_episodes_per_case=100,formal_episodes_per_case=500,milestones=list(MILESTONES),
                neutral_research_gate=explore,initial_arms=first,
                environment_rule='Require six safe replays for each algorithm. Choose the largest pooled mean '
                'percent gain over the six primary A metrics; the original A environment is eligible.',
                optimizer_rule='A constant and a late-decay 600-episode trial for each algorithm. Select one '
                'configuration per algorithm by safety then average six-case primary gain over the common standard.',
                td3_final_check='Train both constant and late-decay independently for 3000 episodes regardless of '
                'their pilot ordering. Primary model uses the selection frozen at 600 episodes.',
                tqc_drops=[1,2,3],tqc_quantiles=25,tqc_critics=3,
                formal_goal='Per algorithm +5% mean Peak and MAE versus historical 3000, <=2% local regression, safe.',
                independent_validation=False)
    if protocol.is_file():
        if read_json(protocol)!=frozen:
            raise ValueError('Frozen mechanism plan differs')
    else:
        write_json(protocol,frozen,exclusive=True)

    if explore and (root/'C'/'study_lock.json').is_file():
        template=prepare_followup(root,'C',fixed_bridge,fixed_controller)
        candidate=train_arm(template,root,protocol,fixed_bridge,'C_600')
        definitions['C']=(candidate,fixed_bridge)
        collected['C']=verified_rows(candidate,fixed_bridge)
    rows=[s for name in definitions for s in trial_evidence(name)]
    if 'C' not in definitions:
        rows.append(dict(arm='C',status='research_gate_not_met' if not explore else 'native_preflight_rejected'))
    write_table(root/'initialization_ablation.csv',rows)
    stages=[(name,float(np.mean([s['mean_primary_gain_pct'] for s in trial_evidence(name)])))
            for name in definitions if all(s['safe'] for s in trial_evidence(name))]
    if not stages:
        raise RuntimeError('No common environment passed the safety gate')
    selected=max(stages,key=lambda item:item[1])[0]
    template,bridge=definitions[selected]
    baseline=collected[selected]
    write_json(root/'selected_environment.json',dict(arm=selected,candidates=stages,study_lock_sha256=sha(template)))
    options={a:[(0,[],score(baseline,baseline,a))] for a in ALGORITHMS}
    tqc_rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        decay=pool.submit(train_arm,template,root,protocol,bridge,'late_decay_600',
                          overrides={a:[DECAY] for a in ALGORITHMS})
        drops={}
        for drop in (1,3):
            change=f'tqc.drop={drop}'
            drops[drop]=pool.submit(train_arm,template,root,protocol,bridge,f'tqc_drop{drop}_600',
                                    algorithms=('tqc',),overrides={'tqc':[change]})
        tqc_rows.extend(tqc_diagnostics(template,[r for r in baseline if r['controller']=='tqc'],2))
        write_table(root/'tqc_quantile_ablation.csv',tqc_rows)
        for drop,future in drops.items():
            trial=future.result()
            observed=verified_rows(trial,bridge,('tqc',))
            options['tqc'].append((drop+1,[f'tqc.drop={drop}'],score(observed,baseline,'tqc')))
            tqc_rows.extend(tqc_diagnostics(trial,observed,drop))
            write_table(root/'tqc_quantile_ablation.csv',tqc_rows)
        decay_lock=decay.result()
    decay_rows=verified_rows(decay_lock,bridge)
    for algo in ALGORITHMS:
        options[algo].append((1,[DECAY],score(decay_rows,baseline,algo)))
    setting={a:max((e for e in options[a] if e[2]['safe']),
                   key=lambda e:(e[2]['mean_primary_gain_pct'],-e[0]))[1] for a in ALGORITHMS}
    settings_path=root/'formal_selection.json'
    selection=dict(seed=frozen['seed'],arm=selected,overrides=setting,
                   options={a:[list(e) for e in entries] for a,entries in options.items()})
    if not settings_path.is_file():
        write_json(settings_path,selection,exclusive=True)
    elif read_json(settings_path)!=selection:
        raise ValueError('Formal candidate selection no longer matches its frozen record')
    other=['training.optimizer_rate_schedule=constant'] if setting['td3'] else [DECAY]
    with ThreadPoolExecutor(max_workers=2) as pool:
        primary=pool.submit(train_arm,template,root,settings_path,bridge,'formal_3000',
                            overrides=setting,formal=True)
        alternate=pool.submit(train_arm,template,root,settings_path,bridge,'td3_counterpart_3000',
                              algorithms=('td3',),overrides={'td3':other},formal=True)
        formal,competitor=primary.result(),alternate.result()
    comparison=[]; past=table(historical_3000/'policy_replay_metrics.csv')
    if sha(historical_3000/'policy_replay_metrics.csv')!=read_json(historical_3000/'replay_lock.json')['policy_replay_metrics_sha256']:
        raise ValueError('Historical 3000-episode replay evidence changed')
    final=verified_rows(formal,bridge)
    compare_budget(final,past,root/'formal_vs_historical_3000.csv',episodes=3000)
    for name,study in (('selected',formal),('counterpart',competitor)):
        folder=root/f'{name}_td3_milestones'
        if not (folder/'replay_lock.json').is_file():
            checkpoint_replays([(name,study,bridge,MILESTONES)],folder,algorithms=('td3',))
        lock,_,_=load_study(study,bridge=bridge)
        evidence=verify_training_runs(study,lock,[study.parent/'td3'],algorithms=('td3',))['td3']
        checkpoints={}
        for episode in MILESTONES:
            info=checkpoint_at(study.parent/'td3',evidence,episode,3000)
            model=MODELS['td3'].load(info['model'],device='cpu')
            checkpoints[str(episode)]=dict(schedule=getattr(model,'optimizer_rate_schedule','constant'),
                actor_lr=model.actor.optimizer.param_groups[0]['lr'],critic_lr=model.critic.optimizer.param_groups[0]['lr'],
                policy_delay=model.policy_delay,target_policy_noise=model.target_policy_noise)
        comparison.extend(dict(r,**checkpoints[r['milestone']]) for r in table(folder/'checkpoint_metrics.csv'))
    write_table(root/'td3_decay_comparison.csv',comparison)
    write_json(root/'finished.json',dict(formal_study=str(formal),formal_study_sha256=sha(formal),
               formal_replay=str(formal.parent/'replay'),environment=selected,settings_sha256=sha(settings_path)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','fixed-bridge','fixed-controller','legacy-bridge','historical-3000'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    run(args.run,args.fixed_bridge,args.fixed_controller,args.legacy_bridge,args.historical_3000)
