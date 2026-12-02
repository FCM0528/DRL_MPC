"""Evaluate sealed all-six training runs and attribute incremental action effects."""
import argparse
from pathlib import Path
import pickle

import numpy as np

from action_mapping import BRIDGE_NAMES
from condition_aware_diagnostics import event_rows
from condition_aware_evaluate import LATERAL
from condition_aware_experiment import checked_cases, load_reference, protection
from dataset_manager import read_json, sha, write_json
from fast_adaptation import replay_row
from multi_case import load_study, verify_replay_rewards, verify_training_runs
from publish_report import table, write_table
from rate_aware_experiment import ALGORITHMS, MODES, crosscheck, require_preflight
from report import control_trace
from run_policy import run_policy
from scenario import controller_policy_signature


FOCUS = {(70.,.6):1, (75.,.8):2, (80.,.8):1}
PRIMARY = LATERAL[:6]


def safe(row, limits):
    values = [row['peak_measured_ay_mps2'], row['peak_measured_beta_deg']]
    return bool(row['terminated'] and not row['truncated'] and not row['failed'] and
                row['distance_m']>=120 and row['qp_failures']==limits['qp_failures'] and
                np.isfinite(values).all() and 0<=values[0]<=limits['ay_g']*9.80665 and 0<=values[1]<=limits['beta_deg'])


def run_lock(root, variant, runs):
    path=root/'contracts'/variant/'study_lock.json'
    lock,_,_=load_study(path)
    require_preflight(lock)
    sealed=verify_training_runs(path,lock,list(runs.values()),algorithms=tuple(runs))
    for algorithm, folder in runs.items():
        manifest=read_json(folder/'manifest.json')
        if controller_policy_signature(next(iter(manifest['case_contracts'].values()))['config']).get(
                'rl.action_execution_mode',MODES['absolute']) != MODES[variant]:
            raise ValueError('Experiment evaluation model/action version mismatch')
        sealed[algorithm]['replay_reward_audit']=verify_replay_rewards(folder, manifest)
        sealed[algorithm]['training_audit']=audit_training_actions(folder, manifest)
    return lock,sealed


def audit_training_actions(folder, manifest):
    audits={}
    with (folder/'replay_buffer.pkl').open('rb') as fp:
        replay=pickle.load(fp)
    cursor=0
    rules={r['scenario_id']:(r,controller_policy_signature(r['config']))
           for r in manifest['case_contracts'].values()}
    for row in table(folder/'episode_returns.csv'):
        directory=folder/'solver_train'/f'episode_{int(row["episode"]):06d}'
        trace=directory/'bridge_trace.csv'
        case,contract=rules[row['scenario_id']]
        if sha(trace)!=row['trace_sha256']:
            raise ValueError('Training native trace changed')
        native=directory/'action_execution.csv'
        if row.get('action_execution_sha256') and sha(native)!=row['action_execution_sha256']:
            raise ValueError('Training native action ledger changed')
        rows=crosscheck(trace,control_trace(trace),contract,case)
        decisions=int(row['decisions'])
        if len(rows)!=4*decisions:
            raise ValueError('Training action ledger does not account for all online decisions')
        emitted=np.array([r['actor'] for r in rows]).reshape(decisions,4)
        np.testing.assert_allclose(replay.actions[cursor:cursor+decisions,0],emitted,atol=1.2e-7,rtol=0)
        cursor+=decisions
        for r in rows:
            a=audits.setdefault((row['scenario_id'],r['parameter']),
                dict(scenario_id=row['scenario_id'],parameter=r['parameter'],decisions=0,boundary_clips=0,
                     at_boundary=0,mean_request_gap=0.,max_abs_delta=0.,max_abs_log_delta=0.))
            a['decisions']+=1
            a['boundary_clips']+=r['boundary_clipped']
            a['at_boundary']+=r['at_boundary']
            a['mean_request_gap']+=r['absolute_gap']
            a['max_abs_delta']=max(a['max_abs_delta'],abs(r['delta']))
            a['max_abs_log_delta']=max(a['max_abs_log_delta'],abs(r['log_delta']))
    if cursor!=replay.size():
        raise ValueError('The native action ledger must cover all saved replay actions')
    for a in audits.values():
        a['mean_request_gap']/=a['decisions']
        a['boundary_clip_fraction']=a['boundary_clips']/a['decisions']
        a['at_boundary_fraction']=a['at_boundary']/a['decisions']
    write_table(folder/'training_action_audit.csv',list(audits.values()))
    return sha(folder/'training_action_audit.csv')


def measured_model(plan, root, model, algorithm, label, cases, old=None):
    rows=[]; actions=[]
    for sig,case in cases.items():
        raw=run_policy(algorithm,model,plan['bridge'],case['config'],case['simfile'],
                       root/label/case['scenario_id'],seed=plan['seed'],export_report=True)
        metrics,data=replay_row(raw,case,case['config'])
        measured=safe(metrics,plan['safety'])
        if metrics['legal'] != measured:
            raise ValueError('Replay legality differs from frozen safety thresholds')
        if old and not protection(case,metrics,old[sig,'tqc'])['passed']:
            raise ValueError('Frozen reference changed')
        tags=dict(physical_signature=sig,scenario_id=case['scenario_id'],controller=label,
                  speed_kmh=case['speed_kmh'],road_mu=case['road_mu'],model_sha256=sha(model))
        rows.append(tags | metrics)
        ledger=crosscheck(metrics['trace'],data,controller_policy_signature(case['config']),case)
        actions.extend(dict(controller=label,**item) for item in ledger)
        print(f'{label} {case["speed_kmh"]:g}/{case["road_mu"]:g}: legal={measured}',flush=True)
    return rows,actions


def check_acceptance(metrics, plan):
    original={r['scenario_id']:r for r in metrics if r['controller']=='frozen_tqc'}
    targets=plan['experiment']
    rows=[]
    for r in metrics:
        if r['controller']=='frozen_tqc':
            continue
        reference=original[r['scenario_id']]
        wave=FOCUS.get((r['speed_kmh'],r['road_mu']))
        focus={f'peak{wave}',f'mae{wave}'} if wave else set()
        for metric in LATERAL:
            value, prior=r[metric],reference[metric]
            gain=1-value/prior if value is not None and prior else None
            required=targets['primary_gain'] if metric in focus else (
                     -targets['other_max_regression'] if not wave and metric in PRIMARY else None)
            rows.append(dict(scenario_id=r['scenario_id'],controller=r['controller'],speed_kmh=r['speed_kmh'],
                             road_mu=r['road_mu'],focus_wave=wave,metric=metric,baseline_m=prior,candidate_m=value,
                             gain_pct=100*gain if gain is not None else None,legal=r['legal'],
                             lower_bound_gain_pct=100*required if required is not None else None,
                             passed=bool(gain is not None and gain>=required) if required is not None else None))
    verdict={}
    for a in ALGORITHMS:
        data=[r for r in rows if r['controller']==a]
        required=[r for r in data if r['passed'] is not None]
        verdict[a]=dict(accepted=any(data) and all(r['legal'] for r in data) and all(r['passed'] for r in required),
                        safety_all=all(r['legal'] for r in data),
                        failed_checks=[r for r in required if not r['passed']])
    return rows,verdict


def parameter_statistics(actions, cases):
    grouped={}
    for row in actions:
        lo,split,hi=cases[row['scenario_id']]['bounds_m']
        x=row['start_x_m']
        wave='wave1' if lo<=x<split else 'wave2' if split<=x<=hi else 'outside_waves'
        for window in ('full',wave):
            group=row['controller'],row['scenario_id'],row['parameter'],window
            grouped.setdefault(group,[]).append(row)
    result=[]
    for (controller,scenario,parameter,window), rows in grouped.items():
        values=lambda k:np.array([r[k] for r in rows])
        clipping=values('boundary_clipped')
        gap=values('absolute_gap')
        request=values('request')
        executed=values('executed')
        prior=values('prior')
        result.append(dict(controller=controller,scenario_id=scenario,parameter=parameter,window=window,
                 decisions=len(rows),boundary_clips=int(clipping.sum()),boundary_clip_fraction=float(clipping.mean()),
                 at_boundary_fraction=float(values('at_boundary').mean()),
                 request_gap_median=float(np.median(gap)),request_gap_mean=float(gap.mean()),request_gap_max=float(gap.max()),
                 request_execution_gap_fraction=float(np.mean(~np.isclose(request,executed,rtol=1e-10,atol=1e-10))),
                 unused_request_fraction=float(np.mean(~np.isclose(request,prior,rtol=1e-10,atol=1e-10)
                                                   & np.isclose(executed,prior,rtol=1e-10,atol=1e-10))),
                 mean_abs_delta_per_s=float(np.abs(values('delta_per_s')).mean()),
                 mean_abs_log_delta_per_s=float(np.abs(values('log_delta_per_s')).mean())))
    return result


def diagnose(metrics, actions, cases, improvement):
    statistics=parameter_statistics(actions,cases)
    focus=[]
    worst=[]
    timing=[]
    for label in ('frozen_tqc',*ALGORITHMS):
        group=[r for r in metrics if r['controller']==label]
        row=max(group,key=lambda r:r['peak_y_m'])
        worst.append({k:row[k] for k in ('controller','scenario_id','speed_kmh','road_mu',*LATERAL,'legal')})
        for row in group:
            wave=FOCUS.get((row['speed_kmh'],row['road_mu']))
            if not wave:
                continue
            audit=[r for r in statistics if r['controller']==label and r['scenario_id']==row['scenario_id'] and
                   r['window']==f'wave{wave}']
            gain=[r for r in improvement if r['controller']==label and r['scenario_id']==row['scenario_id']]
            data=control_trace(row['trace'])
            timing.extend(event_rows(data,cases[row['scenario_id']]['bounds_m'],wave,
                                     {k:row[k] for k in ('controller','scenario_id','speed_kmh','road_mu','trace_sha256')}))
            lo,hi=cases[row['scenario_id']]['bounds_m'][wave-1:wave+1]
            segment=np.flatnonzero((data['x_m']>=lo)&(data['x_m']<(hi if wave==1 else hi+1e-12)))
            if not len(segment):
                continue
            peak=segment[np.argmax(np.abs(data['ey_m'][segment]))]
            focus.append(dict(controller=label,scenario_id=row['scenario_id'],speed_kmh=row['speed_kmh'],
                  road_mu=row['road_mu'],wave=wave,peak_x_m=float(data['x_m'][peak]),
                  **{k:float(data[k][peak]) for k in BRIDGE_NAMES},peak_m=row[f'peak{wave}'],mae_m=row[f'mae{wave}'],
                  peak_gain_pct=next((r['gain_pct'] for r in gain if r['metric']==f'peak{wave}'),None),
                  mae_gain_pct=next((r['gain_pct'] for r in gain if r['metric']==f'mae{wave}'),None),
                  max_axis_boundary_clip_fraction=max(r['boundary_clip_fraction'] for r in audit),
                  max_axis_unused_request_fraction=max(r['unused_request_fraction'] for r in audit)))
    return statistics,focus,worst,timing


def evaluate(root, phase):
    plan=read_json(root/'protocol.json')
    formal, baselines, original, reference=load_reference(Path(plan['frozen_study']),Path(plan['historical_bridge']))
    physical=checked_cases(formal,baselines,original)
    out=root/f'evaluation_{phase}'
    if phase=='main':
        lock,sealed=run_lock(root,'full',{a:root/'main'/a for a in ALGORITHMS})
        variants=[('frozen_tqc','tqc',original,physical,reference)] + [
            (a,a,root/'main'/a/'final_model.zip',lock['cases'],None) for a in ALGORITHMS]
    else:
        main=root/'evaluation_main'
        prior=read_json(main/'evaluation_lock.json')
        if any(sha(main/k)!=value for k,value in prior['evidence'].items()):
            raise ValueError('Ablation requires intact completed main evaluation')
        sealed={}
        variants=[]
        for v in ('absolute','np_only','weights_only'):
            folder=root/'ablation'/v
            lock,record=run_lock(root,v,{'tqc':folder})
            sealed[v]=record['tqc']
            variants.append((v,'tqc',folder/'final_model.zip',lock['cases'],None))
    out.mkdir(exist_ok=False)
    rows=[]; actions=[]
    for label,algorithm,model,cases,parent in variants:
        native={sig:row | {k:physical[sig][k] for k in ('speed_kmh','road_mu','gate')} for sig,row in cases.items()}
        measured,ledger=measured_model(plan,out,model,algorithm,label,native,parent)
        rows.extend(measured); actions.extend(ledger)
        write_table(out/'metrics.csv',rows)
        write_table(out/'parameter_trajectory.csv',actions)
    evidence=['metrics.csv','parameter_trajectory.csv']
    if phase=='main':
        improvement,judgment=check_acceptance(rows,plan)
        write_table(out/'improvement.csv',improvement)
        signals,events,worst,timing=diagnose(rows,actions,{c['scenario_id']:c for c in physical.values()},improvement)
        write_table(out/'action_execution_metrics.csv',signals)
        write_table(out/'focus_diagnostics.csv',events)
        write_table(out/'parameter_event_timing.csv',timing)
        write_json(out/'worst_cases.json',worst,exclusive=True)
        write_json(out/'judgment.json',dict(algorithms=judgment,formal_model_replaced=False),exclusive=True)
        evidence+=['improvement.csv','judgment.json','action_execution_metrics.csv','focus_diagnostics.csv',
                   'worst_cases.json','parameter_event_timing.csv']
        for a,item in judgment.items():
            checks=item['failed_checks']
            worst=min((r for r in checks if r['gain_pct'] is not None),key=lambda r:r['gain_pct'],default=None)
            print(f'{a}: accepted={item["accepted"]}, failed thresholds={len(checks)}, worst={worst}',flush=True)
    else:
        write_table(out/'action_execution_metrics.csv',parameter_statistics(
                   actions,{c['scenario_id']:c for c in physical.values()}))
        evidence.append('action_execution_metrics.csv')
    write_json(out/'evaluation_lock.json',dict(training=sealed,protocol_sha256=sha(root/'protocol.json'),
               evidence={n:sha(out/n) for n in evidence}),exclusive=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('main','ablation'))
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.run.resolve(strict=True),args.phase)
