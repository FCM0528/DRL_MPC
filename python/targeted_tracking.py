"""Locked training-stage replays and targeted two-wave tracking experiments."""
import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from algorithms import ALGORITHMS as MODEL_TYPES, quantile_summary, tqc_target_probe
from dataset_manager import read_json, sha, write_json
from evaluate import write_rows
from fast_adaptation import ALGORITHMS, ERRORS, peak_events, read_rows, replay_row, run_trials, training_lock
from multi_case import load_study, replay_study, verify_training_runs
from phase_reward import constraint_potential, cumulative_wave_errors
from phase_study import build_environment
from report import control_trace
from run_policy import run_policy

CONSTRAINT_WEIGHTS=(.25,.30,.10)  # Peak, MAE, RMSE
PRIMARY=('peak1','mae1','peak2','mae2','peak_y_m','mae_y_m')


def checkpoint_at(run, evidence, milestone, total):
    """Use an exact episode snapshot when available, otherwise the last saved decision at or before the milestone."""
    ledger=read_rows(run/'episode_returns.csv')
    completed=np.flatnonzero([r['completed']=='True' for r in ledger])
    if len(completed)!=total:
        raise ValueError(f'Expected {total} completed CarSim episodes: {run}')
    episode_steps=np.cumsum([int(row['decisions']) for row in ledger])
    target=int(episode_steps[completed[milestone-1]])
    exact=run/'milestones'/f'episode_{milestone}.zip'
    if milestone==total:
        model,decision,digest=run/'final_model.zip',target,evidence['final_sha256']
    elif exact.is_file():
        model,decision,digest=exact,target,evidence['milestones'][str(milestone)]['sha256']
        if evidence['milestones'][str(milestone)]['decisions']!=target:
            raise ValueError('Snapshot decision differs from the CarSim completion ledger')
    else:
        candidates=[(int(Path(name).stem.split('_')[2]),name,digest) for name,digest in evidence['checkpoints'].items()]
        decision,name,digest=max(c for c in candidates if c[0]<=target)
        model=run/name
    if sha(model)!=digest:
        raise ValueError(f'Checkpoint does not match its sealed hash: {model}')
    represented=int(np.searchsorted(episode_steps[completed],decision,side='right'))
    return dict(milestone=milestone,model=str(model),model_sha256=digest,decision=decision,
                target_decision=target,completed_at_checkpoint=represented)


def checkpoint_replays(cohorts, output, *, algorithms=ALGORITHMS):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    plan=[]
    for name,path,bridge,stages in cohorts:
        path,bridge=Path(path).resolve(strict=True),Path(bridge).resolve(strict=True)
        lock,_,baseline=load_study(path,bridge=bridge)
        sources=verify_training_runs(path,lock,[path.parent/a for a in algorithms],algorithms=algorithms)
        archived=path.parent/'replay'/'replay_lock.json'
        if archived.is_file():
            prior=read_json(archived)['models']
            if {algo:prior[algo] for algo in algorithms}!=sources:
                raise ValueError(f'Checkpoint inventory does not match the earlier sealed replay: {path}')
        for milestone in stages:
            selected={algo:checkpoint_at(path.parent/algo,sources[algo],milestone,6*lock['episodes_per_case'])
                      for algo in algorithms}
            fallback=any(item['completed_at_checkpoint']!=milestone for item in selected.values())
            if fallback and len({(item['decision'],item['target_decision']) for item in selected.values()})!=1:
                raise ValueError('Algorithms do not have the same decision budget at this milestone')
            for algo,item in selected.items():
                for signature,case in lock['cases'].items():
                    base=baseline['cases'][signature]
                    plan.append(dict(cohort=name,algorithm=algo,**item,study=str(path),study_sha256=sha(path),
                                     bridge=str(bridge),bridge_sha256=lock['bridge_sha256'],case=case,
                                     physical_signature=signature,scenario_id=case['scenario_id'],
                                     speed_kmh=base['speed_kmh'],road_mu=base['road_mu']))
    write_json(output/'protocol.json',dict(scope='training_diagnostic',selection='fixed milestones; no per-case selection',
                                         replays=plan),exclusive=True)

    def replay(item):
        tags={k:v for k,v in item.items() if k not in ('case','bridge')}
        case=item['case']; algo=item['algorithm']
        destination=output/item['cohort']/str(item['milestone'])/item['scenario_id']/algo
        run=run_policy(algo,item['model'],item['bridge'],case['config'],case['simfile'],destination,
                       export_report=True,record_observations=algo in ('td3','tqc'))
        row,data=replay_row(run,case,case['config'])
        peaks=[tags|event for event in peak_events(data,case['bounds_m'])]
        reward={key:float(data[key].mean()) for key in data
                if key.startswith('reward_') and key.endswith('_loss')}
        row=tags|row|reward
        print(f'{item["cohort"]} ep{item["milestone"]} {algo} {item["scenario_id"]} safe={row["legal"]}',flush=True)
        return row,peaks

    with ThreadPoolExecutor(max_workers=3) as pool:
        completed=list(pool.map(replay,plan))
    write_rows(output/'checkpoint_metrics.csv',[r for r,_ in completed])
    write_rows(output/'peak_events.csv',[event for _,events in completed for event in events])
    seal_checkpoints(output)


def seal_checkpoints(output):
    plan=read_json(output/'protocol.json')['replays']
    rows=read_rows(output/'checkpoint_metrics.csv')
    identity=('cohort','scenario_id','algorithm','milestone','decision','model_sha256')
    ids=lambda records:{tuple(str(r[k]) for k in identity) for r in records}
    if len(plan)!=len(rows) or ids(plan)!=ids(rows) or len(ids(rows))!=len(rows):
        raise ValueError('Checkpoint replays differ from their frozen plan')
    if any(sha(r['trace'])!=r['trace_sha256'] or sha(r['model'])!=r['model_sha256'] for r in rows):
        raise ValueError('Checkpoint model or trace hash changed')
    audit=dict(metrics_sha256=sha(output/'checkpoint_metrics.csv'),peak_events_sha256=sha(output/'peak_events.csv'),
               protocol_sha256=sha(output/'protocol.json'))
    target=output/'replay_lock.json'
    if target.is_file():
        if audit!=read_json(target):
            raise ValueError('Checkpoint audit evidence changed')
    else:
        write_json(target,audit,exclusive=True)


def diagnose_checkpoints(source, output):
    import torch as th

    source,output=Path(source).resolve(),Path(output).resolve()
    seal_checkpoints(source)
    output.mkdir(parents=True,exist_ok=False)
    rows=read_rows(source/'checkpoint_metrics.csv')
    geometry={p['physical_signature']:p['case']['bounds_m'] for p in read_json(source/'protocol.json')['replays']}
    q_rows=[]; optimizers=[]; cost_rows=[]; actions=[]
    latest={group:max(int(row['milestone']) for row in rows if row['cohort']==group)
            for group in {r['cohort'] for r in rows}}
    models={}
    for row in rows:
        if int(row['milestone'])!=latest[row['cohort']]:
            continue
        trace=Path(row['trace']); keys=('cohort','algorithm','scenario_id','speed_kmh','road_mu','model_sha256')
        labels={name:row[name] for name in keys}
        data=control_trace(trace)
        bounds=geometry[row['physical_signature']]
        x=data['x_m']; positions=x[::2]
        dx=data['previous_x_m'] if 'previous_x_m' in data else np.r_[x[0],x[:-1]]
        growth=(np.abs(data['ey_m'])-np.abs(np.r_[0.,data['ey_m'][:-1]]))/np.maximum(x-dx,1e-6)
        algo=row['algorithm']
        for wave,(lo,hi) in enumerate(zip(bounds,bounds[1:]),1):
            segment=(x>=lo)&((x<hi) if wave==1 else (x<=hi))
            decision=(positions>=lo)&((positions<hi) if wave==1 else (positions<=hi))
            costs={k:float(v[segment].mean()) for k,v in data.items() if k.startswith('reward_') and k.endswith('_loss')}
            cost_rows.append(labels|dict(wave=wave,mean_positive_error_growth_m_per_m=
                                         float(np.maximum(0.,growth[segment]).mean()))|costs)
            for key in ('np','q_y','q_psi','r_delta'):
                request=data['action_'+key+'_normalized'][::2][decision]
                actual=data[key][::2][decision]
                target=data['target_'+key][::2][decision]
                actions.append(labels|dict(wave=wave,parameter=key,actual_mean=float(actual.mean()),
                    requested_mean=float(request.mean()),target_mean=float(target.mean()),
                    target_gap_mean=float(np.abs(target-actual).mean()),
                    limited_fraction=float(np.mean(~np.isclose(target,actual,rtol=1e-8,atol=1e-8)))))
        if algo not in ('td3','tqc'):
            continue
        model_path=row['model']
        if model_path not in models:
            models[model_path]=MODEL_TYPES[algo].load(model_path,device='cpu')
            current=models[model_path]
            current.policy.set_training_mode(False)
            actor_steps=sorted({int(item['step'].item()) for item in current.actor.optimizer.state.values() if 'step' in item})
            optimizers.append(dict(algorithm=algo,cohort=row['cohort'],model_sha256=row['model_sha256'],
                actual_gradient_updates=current._n_updates,actor_optimizer_steps=actor_steps,
                actor_lr=current.actor.optimizer.param_groups[0]['lr'],
                critic_lr=current.critic.optimizer.param_groups[0]['lr'],
                policy_delay=getattr(current,'policy_delay',None),target_noise=getattr(current,'target_policy_noise',None)))
        model=models[model_path]
        observation_file=trace.parents[2]/'observations.jsonl'
        applied=read_rows(observation_file.with_name('applied_actions.csv'))
        transitions=[json.loads(line) for line in observation_file.read_text(encoding='utf-8').splitlines()]
        rewards=np.asarray([item['reward'] for item in transitions])
        origin=np.r_[float(dx[0]),[float(item['x_m']) for item in applied[:-1]]]
        realized=np.empty(len(rewards))
        following=0.
        for i in range(len(rewards)-1,-1,-1):
            realized[i]=following=rewards[i]+model.gamma*following
        obs=th.as_tensor(np.asarray([t['observation'] for t in transitions],dtype=np.float32))
        act=th.as_tensor(np.asarray([t['action'] for t in transitions],dtype=np.float32))
        with th.no_grad():
            values=model.critic(obs,act)
        for wave,(lo,hi) in enumerate(zip(bounds,bounds[1:]),1):
            mask=(x>=lo)&((x<hi) if wave==1 else (x<=hi))
            peak_station=float(x[mask][np.argmax(np.abs(data['ey_m'][mask]))])
            for region,selected in (('wave',(origin>=lo)&(origin<hi)),
                                    ('5m_before_peak',(origin>=max(lo,peak_station-5.))&(origin<peak_station))):
                if not selected.any():
                    continue
                common=labels|dict(wave=wave,region=region,peak_station_m=peak_station,
                                   samples=int(selected.sum()),realized_reward_only=float(realized[selected].mean()))
                if algo=='td3':
                    q1,q2=(q.numpy().ravel()[selected] for q in values)
                    q_rows.append(common|dict(q1_mean=float(q1.mean()),q2_mean=float(q2.mean()),
                        mean_absolute_disagreement=float(np.abs(q1-q2).mean()),
                        mean_q_minus_realized=float(np.minimum(q1,q2).mean()-realized[selected].mean())))
                else:
                    numeric=values.numpy()[selected]
                    drop=model.top_quantiles_to_drop_per_net
                    summary=quantile_summary(numeric,drop)
                    differences={f'drop_{i}_same_value_truncated_mean':quantile_summary(numeric,i)['truncated_mean'] for i in (1,2,3)}
                    q_rows.append(common|summary|differences|dict(
                        mean_q_minus_realized=float(numeric.mean()-realized[selected].mean()),
                        alpha=float(model.log_ent_coef.exp().detach()) if model.log_ent_coef is not None else float(model.ent_coef_tensor),
                        target_entropy=model.target_entropy))
        if algo=='tqc':
            probe=tqc_target_probe(model_path,transitions,draws=8)
            write_json(output/f'tqc_{row["cohort"]}_{row["scenario_id"]}.json',probe,exclusive=True)
    write_rows(output/'critic_values.csv',q_rows)
    write_rows(output/'wave_reward.csv',cost_rows)
    write_rows(output/'wave_actions.csv',actions)
    write_json(output/'optimizers.json',optimizers,exclusive=True)


def locked_final_rows(study, folder=None):
    folder=Path(folder) if folder else Path(study).parent/'replay'
    path=folder/'policy_replay_metrics.csv'
    evidence=read_json(folder/'replay_lock.json')
    if evidence['policy_replay_metrics_sha256']!=sha(path) or evidence['study_lock_sha256']!=sha(study):
        raise ValueError('Final replay table changed')
    for row in read_rows(path):
        if sha(row['trace'])!=row['trace_sha256']:
            raise ValueError('Final replay trace changed')
        yield row


def offline_reward(retained, prior_c, baseline, bounds):
    inputs=[]
    for name,study in (('retained600',retained),('v3_600',prior_c)):
        inputs.extend((name,r['controller'],r['physical_signature'],r['trace']) for r in locked_final_rows(study))
    for sig,case in baseline['cases'].items():
        inputs.extend(('static',role,sig,case['baselines'][role]['trace']) for role in ('strong','neutral'))
    def quadrature(signature,path):
        case=baseline['cases'][signature]
        data=control_trace(path)
        x=data['x_m']
        if 'previous_x_m' not in data:
            data['previous_x_m']=np.r_[x[0],x[:-1]]
        neutral=case['baselines']['neutral']['metrics']
        refs=[[neutral[f'{key}{i}'] for i in (1,2)] for key in ('mae','rmse','peak')]
        return data,cumulative_wave_errors(data,bounds[signature],refs)

    scales={}
    for signature,case in baseline['cases'].items():
        _,(linear,square,_)=quadrature(signature,case['baselines']['neutral']['trace'])
        scales[signature]=[linear.sum(axis=0).tolist(),np.sqrt(square.sum(axis=0)).tolist()]
    rows=[]
    for group,algorithm,signature,path in inputs:
        case=baseline['cases'][signature]
        data,(linear,square,peaks)=quadrature(signature,path)
        absolute=linear.sum(axis=0)
        squared=square.sum(axis=0)
        mae=absolute/scales[signature][0]
        rmse=np.sqrt(squared)/scales[signature][1]
        v3=.25*absolute.sum()+.075*squared.sum()+.25*absolute.max()+.15*peaks[-1].sum()+.20*peaks[-1].max()
        constraint=constraint_potential(linear,square,peaks,CONSTRAINT_WEIGHTS,scales[signature])[-1]
        original=float(data['reward_heading_loss'].mean()) if 'reward_heading_loss' in data else None
        rows.append(dict(cohort=group,controller=algorithm,physical_signature=signature,scenario_id=case['scenario_id'],
            speed_kmh=case['speed_kmh'],road_mu=case['road_mu'],trace=str(path),trace_sha256=sha(path),
            peak1_ratio=float(peaks[-1,0]),peak2_ratio=float(peaks[-1,1]),mae1_ratio=float(mae[0]),
            mae2_ratio=float(mae[1]),rmse1_ratio=float(rmse[0]),rmse2_ratio=float(rmse[1]),
            v3_wave_loss=float(v3),v4_wave_loss=float(v3+constraint.sum()),
            constraint_wave1=float(constraint[0]),constraint_wave2=float(constraint[1]),heading_loss=original))
    return rows,scales


def score_final(candidate, reference, comparison, baselines):
    def summarize(rows):
        ratios=[]
        improved=0
        for row in rows:
            base=baselines['cases'][row['physical_signature']]['baselines']['neutral']['metrics']
            ratios.extend(float(row[key])/base[key] for key in PRIMARY)
            improved+=all(float(row[key])<base[key] for key in ERRORS[:6])
        return dict(worst_primary=max(ratios),dual_wave_count=improved,
                    safe=len(rows)==18 and all(r['legal']=='True' for r in rows))

    by={(r['physical_signature'],r['controller']):r for r in reference}
    regressions=[]
    for row in candidate:
        old=by[row['physical_signature'],row['controller']]
        for key in PRIMARY[:4]:
            ratio=float(row[key])/float(old[key])
            if ratio>1.10:
                regressions.append(dict(algorithm=row['controller'],scenario_id=row['scenario_id'],metric=key,ratio=ratio))
    new,old,v3=map(summarize,(candidate,reference,comparison))
    promote=(new['safe'] and new['worst_primary']<=.98*old['worst_primary'] and
             new['worst_primary']<v3['worst_primary'] and
             new['dual_wave_count']>=max(old['dual_wave_count'],v3['dual_wave_count']) and not regressions)
    return dict(v4=new,retained=old,v3=v3,regressions=regressions,promoted=promote)


def reward_trial(retained, prior_c, output, bridge, controller, *, train, reuse_v3=None):
    retained,prior_c,output,bridge,controller=map(lambda p:Path(p).resolve(),(retained,prior_c,output,bridge,controller))
    source,_,base=load_study(retained)
    phased,_,_=load_study(prior_c)
    if (source['action_execution']!=phased['action_execution'] or source['observation_dim']!=20 or
            phased['observation_dim']!=28 or
            any(c['action_envelope']!=phased['cases'][sig]['action_envelope'] for sig,c in source['cases'].items())):
        raise ValueError('Expected the retained execution and v3 cumulative reward contract')
    output.mkdir(parents=True,exist_ok=False)
    protocol=output/'protocol.json'
    write_json(protocol,dict(retained=str(retained),retained_sha256=sha(retained),prior_c=str(prior_c),
        prior_c_sha256=sha(prior_c),weights=dict(zip(('peak','mae','rmse'),CONSTRAINT_WEIGHTS,strict=True)),
        seed=42,budget_per_case=500,check_episodes=[600,1800,3000],selection_split='training_diagnostic',
        precheck='v4 preserves the first wave and charges the low-grip C-TQC second wave more than retained',
        adoption='all safe; worst primary improves at least 2% vs retained and improves vs v3; '
                 'dual-wave count no lower than either; no wave Peak or MAE regresses >10% vs retained',
        normalization='same frozen Neutral station quadrature for constraint MAE/RMSE only; legacy v3 terms unchanged',
        bridge_sha256=sha(bridge),controller_sha256=sha(controller)),exclusive=True)
    offline,scales=offline_reward(retained,prior_c,base,{s:r['bounds_m'] for s,r in phased['cases'].items()})
    write_rows(output/'reward_offline.csv',offline)
    write_json(output/'constraint_references.json',scales,exclusive=True)
    low={r['cohort']:r for r in offline if r['road_mu']==.6 and r['controller']=='tqc'}
    for row in offline:
        if not 0<=row['constraint_wave1']+row['constraint_wave2']<=row['v3_wave_loss']:
            raise ValueError('Wide offline reward magnitude regression for frozen coefficient candidate')
        if row['controller']=='neutral':
            np.testing.assert_allclose([row['mae1_ratio'],row['mae2_ratio'],row['rmse1_ratio'],row['rmse2_ratio']],1.,
                                       atol=1e-12,rtol=0)
            if row['constraint_wave1']+row['constraint_wave2']>1e-12:
                raise ValueError('Frozen Neutral should sit on the constraint boundary')
    if not (low['v3_600']['constraint_wave1']<=low['retained600']['constraint_wave1'] and
            low['v3_600']['constraint_wave2']>low['retained600']['constraint_wave2']):
        raise ValueError('Frozen v4 candidate failed the low-friction wave attribution check')
    if reuse_v3:
        v3,v3_bridge,status=map(lambda p:Path(p).resolve(),reuse_v3)
        locked_v3,_,_=load_study(v3,bridge=v3_bridge)
        if (locked_v3['seed']!=source['seed'] or locked_v3['episodes_per_case']!=500 or
            locked_v3['episode_milestones']!=[600,1800] or locked_v3['reward_scheme']!=phased['reward_scheme'] or
            locked_v3['baseline_map_sha256']!=source['baseline_map_sha256'] or
            locked_v3['action_execution']!=source['action_execution'] or
            any(c['config_chain_sha256']!=phased['cases'][s]['config_chain_sha256'] for s,c in locked_v3['cases'].items())):
            raise ValueError('Existing v3 study cannot serve as a matched reference')
        preflight=Path(locked_v3['parent_preflight'])
        (output/'v3').mkdir()
        for name in ('preflight.csv','reward_numeric_audit.csv','phase_observation_audit.csv'):
            shutil.copy2(preflight.parent/name,output/'v3'/name)
        write_json(output/'reused_v3.json',dict(study=str(v3),sha256=sha(v3),bridge=str(v3_bridge)),exclusive=True)
        templates={}
    else:
        v3_bridge=bridge
        templates={'v3':build_environment(prior_c,output/'v3',bridge,controller,'reference')}
    templates['v4']=build_environment(prior_c,output/'v4',bridge,controller,'v4',
        constraint_weights=CONSTRAINT_WEIGHTS,constraint_scales=scales)
    if not all(read_json(path)['preflight_safe'] for path in templates.values()):
        raise ValueError('Native reward and safety preflight failed')
    if not train:
        return
    locks=[]
    for name,path in templates.items():
        study=training_lock(path,output/f'{name}_3000',protocol,phase=f'targeted_{name}_3000',episodes_per_case=500)
        lock=read_json(study)
        lock.update(episode_milestones=[600,1800])
        write_json(study,lock)
        locks.append(study)
    run_trials([(study,ALGORITHMS) for study in locks],bridge)
    if reuse_v3:
        v4=locks[0]
        runs=[v3.parent/a for a in ALGORITHMS]
        while not all((run/'manifest.json').is_file() and 'completed_episodes' in read_json(run/'manifest.json') for run in runs):
            if status.is_file():
                raise RuntimeError('Existing v3 driver exited before completing the matched reference')
            time.sleep(15)
    else:
        v3,v4=locks
    finish_trial(output,v3,v4,v3_bridge,bridge)


def finish_trial(output,v3,v4,v3_bridge,v4_bridge):
    """Complete sealed policy replays from finished runs, even after an audit interruption."""
    output,v3,v4,v3_bridge,v4_bridge=map(lambda p:Path(p).resolve(strict=True),(output,v3,v4,v3_bridge,v4_bridge))
    protocol=read_json(output/'protocol.json')
    retained=Path(protocol['retained'])
    if sha(retained)!=protocol['retained_sha256'] or sha(v4_bridge)!=protocol['bridge_sha256']:
        raise ValueError('Finalizer inputs differ from the frozen protocol')
    source,_,base=load_study(retained)
    folders={}
    for label,study,b in (('v3',v3,v3_bridge),('v4',v4,v4_bridge)):
        lock,_,_=load_study(study,bridge=b)
        if (lock['reward_scheme']!=f'joint_tracking_wave_balance_{label}' or lock['episodes_per_case']!=500 or
                lock['episode_milestones']!=[600,1800] or lock['baseline_map_sha256']!=source['baseline_map_sha256']):
            raise ValueError('Finalization requires the two locked 3000-episode trials')
        runs=[study.parent/a for a in ALGORITHMS]
        verify_training_runs(study,lock,runs)
        default=study.parent/'replay'
        folder=default if (not default.exists() or (default/'replay_lock.json').is_file()) else study.parent/'replay_verified'
        if not (folder/'replay_lock.json').is_file():
            replay_study(study,runs,folder,b)
        folders[label]=folder
    result=score_final(list(locked_final_rows(v4,folders['v4'])),list(locked_final_rows(retained)),
                       list(locked_final_rows(v3,folders['v3'])),base)
    selected=v4 if result['promoted'] else retained
    write_json(output/'decision.json',result|dict(selected=str(selected),selected_sha256=sha(selected),
        selected_replay=str(folders['v4'] if result['promoted'] else retained.parent/'replay'),
        v3_replay=str(folders['v3']),v4_replay=str(folders['v4']),
        matched_v3=str(v3),matched_v3_sha256=sha(v3),candidate_v4=str(v4),candidate_v4_sha256=sha(v4)),exclusive=True)
    checkpoint_replays([(p.parent.name,p,b,(600,1800,3000)) for p,b in ((v3,v3_bridge),(v4,v4_bridge))],
                       output/'milestone_replay')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--history',nargs=5,metavar=('LONG','FAST','C','OLD_BRIDGE','PHASE_BRIDGE'))
    modes.add_argument('--reward',nargs=4,metavar=('FAST','C','BRIDGE','CONTROLLER'))
    modes.add_argument('--diagnose',type=Path,metavar='CHECKPOINT_REPLAYS')
    modes.add_argument('--finish',nargs=4,metavar=('V3','V4','V3_BRIDGE','V4_BRIDGE'))
    parser.add_argument('--reuse-v3',nargs=3,metavar=('LOCK','BRIDGE','DRIVER_EXIT'))
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.history:
        long,fast,prior_c,old_bridge,phase_bridge=args.history
        checkpoint_replays([('original3000',long,old_bridge,(100,300,600,1800,3000)),
                            ('retained600',fast,old_bridge,(100,300,600)),
                            ('v3_600',prior_c,phase_bridge,(100,300,600))],args.out)
    elif args.reward:
        reward_trial(*args.reward[:2],args.out,*args.reward[2:],train=args.train,reuse_v3=args.reuse_v3)
    elif args.finish:
        finish_trial(args.out,*args.finish)
    else:
        diagnose_checkpoints(args.diagnose,args.out)


if __name__=='__main__':
    main()
