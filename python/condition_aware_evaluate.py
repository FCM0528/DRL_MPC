"""Audit matched real training, replay all checkpoints and apply the frozen gates."""
import argparse
from pathlib import Path

import numpy as np
import torch

from algorithms import quantile_summary
from condition_aware_diagnostics import event_rows
from condition_aware_experiment import (PRIMARY, SECONDARY, STAGES, identity, protection, restore, run_composite)
from condition_aware_tqc import ACTION_NAMES, ConditionAwareResidualTQC, FrozenActor
from dataset_manager import read_json, sha, write_json
from fast_adaptation import replay_row
from publish_report import table, write_table


LATERAL = (*PRIMARY, 'rmse1', 'rmse2', 'rmse_y_m')


def verified_runs(root, seed, plan):
    runs={}
    suffix='' if seed==plan['seed'] else f'_seed{seed}'
    for arm in ('B','C'):
        dest=root/(arm+suffix)
        m=read_json(dest/'manifest.json')
        if (m['arm']!=arm or m['seed']!=seed or m['completed_episodes']!=600 or
                m['protocol_sha256']!=sha(root/'protocol.json') or
                m['initial_replay_size']!=0 or m['optimizer_reused'] or m['critic_reused']!=(arm=='B') or
                sha(dest/'final_model.zip')!=m['final_model_sha256'] or
                any(sha(dest/k)!=value for k,value in m['evidence_sha256'].items()) or
                set(m['case_contracts'])!=set(plan['hard_cases'])):
            raise ValueError(f'Unverified native training outcome for {arm}')
        data=m['training_data']
        if sha(dest/'replay_buffer.pkl')!=data['replay_buffer_sha256']:
            raise ValueError(f'The measured replay buffer changed for {arm}')
        for d in data['exposure_by_scenario'].values():
            if d['episodes']!=200 or d['completed']!=200:
                raise ValueError('Paired arms must complete the same native case exposure')
        runs[arm]=(dest,m)
    left,right=(m for _,m in runs.values())
    schedule_key='completion_schedule.json'
    keys=('collected_decisions','gradient_updates')
    if (left['evidence_sha256'][schedule_key]!=right['evidence_sha256'][schedule_key] or
            any(left['training_data'][k]!=right['training_data'][k] for k in keys) or
            any(left['training_data']['exposure_by_scenario'][sig]['decisions']!=
                right['training_data']['exposure_by_scenario'][sig]['decisions']
                for sig in left['training_data']['exposure_by_scenario']) or
            any(left['milestones'][k]['decisions']!=right['milestones'][k]['decisions']
                for k in left['milestones'])):
        raise ValueError('Online CarSim decisions, gradients or physical schedule differ between B and C')
    return runs


def diagnostic_rows(components, model, case, stage):
    d=lambda k:np.array([float(r[k]) for r in components])
    x=d('x_m')
    reward=d('reward')
    gate=d('gate')
    station=np.r_[0.,x[:-1]]
    windows={'full':np.ones(len(station),bool)}
    for i in (1,2):
        lo,hi=case['bounds_m'][i-1:i+1]
        windows[f'wave{i}']=(station>=lo)&(station<hi) if i==1 else (station>=lo)&(station<=hi)
    deltas=np.column_stack([d('delta_'+a) for a in ACTION_NAMES])
    clipped=np.column_stack([d('clipped_'+a) for a in ACTION_NAMES])
    effective=np.column_stack([d('effective_'+a) for a in ACTION_NAMES])
    penalty=.01*np.square(deltas).sum(axis=1)
    obs=np.column_stack([d(f'obs_{i}') for i in range(20)])
    units=np.column_stack([d('unit_'+a) for a in ACTION_NAMES])
    with torch.inference_mode():
        values=model.critic(torch.as_tensor(obs,dtype=torch.float32),
                            torch.as_tensor(units,dtype=torch.float32)).numpy()
        alpha=float(model.log_ent_coef.exp().item())
    future=0.; realized=np.empty(len(reward))
    for i in range(len(reward)-1,-1,-1):
        realized[i]=future=reward[i]+model.gamma*future
    outputs=[]; critics=[]
    for label,mask in windows.items():
        if not mask.any():
            continue
        tags=dict(scenario_id=case['scenario_id'],speed_kmh=case['speed_kmh'],road_mu=case['road_mu'],
                  stage=stage,window=label,gate=case['gate'],samples=int(mask.sum()))
        for i,name in enumerate(ACTION_NAMES):
            intended=gate[mask]*deltas[mask,i]
            outputs.append(dict(tags,action=name,delta_mean=float(deltas[mask,i].mean()),
                delta_abs_mean=float(np.abs(deltas[mask,i]).mean()),delta_abs_max=float(np.abs(deltas[mask,i]).max()),
                effective_abs_mean=float(np.abs(effective[mask,i]).mean()),
                clipped_fraction=float(clipped[mask,i].mean()),
                clipping_dead_zone_fraction=float(np.mean((np.abs(intended)>1e-9)&(np.abs(effective[mask,i])<=1e-9))),
                hypothetical_regularizer_total=float(penalty[mask].sum()),
                regularizer_pct_of_abs_v2=float(100*penalty[mask].sum()/max(1e-15,np.abs(reward[mask]).sum()))))
        if case['gate']>0:
            q=quantile_summary(values[mask],2)
            critics.append(dict(tags,**q,alpha=alpha,realized_reward_only=float(realized[mask].mean()),
                                critic_minus_realized=float(q['mean']-realized[mask].mean())))
    return outputs,critics


def acceptance(rows, reference, cases, parity, protocol):
    thresholds=protocol['acceptance']
    hard=[]; decisions=[]
    for arm in ('B','C'):
        for sig,case in cases.items():
            wave=case['focus_wave']
            if not wave:
                continue
            prior=reference[sig,'tqc']
            final=next(r for r in rows if r['physical_signature']==sig and r['arm']==arm and r['stage']==600)
            if not final['legal'] or any(final[key] is None for key in LATERAL):
                passed=False
            else:
                focus={f'peak{wave}',f'mae{wave}'}
                gains={k:1-float(final[k])/float(prior[k]) for k in LATERAL}
                passed=(min(gains[k] for k in focus)>=thresholds['focus_peak_and_mae_min_gain'] and
                        min(gains[k] for k in set(LATERAL)-focus)>=-thresholds['other_lateral_max_loss'])
            for key in LATERAL:
                hard.append(dict(arm=arm,scenario_id=case['scenario_id'],speed_kmh=case['speed_kmh'],
                                 road_mu=case['road_mu'],focus_wave=wave,metric=key,reference_m=float(prior[key]),
                                 measured_m=final[key],gain_pct=100*(1-float(final[key])/float(prior[key]))
                                 if final[key] is not None else None,legal=final['legal'],case_passed=passed))
            decisions.append(dict(arm=arm,scenario_id=case['scenario_id'],passed=passed))
    final_c=[r for r in rows if r['arm']=='C' and r['stage']==600]
    accept_c=(all(r['passed'] for r in decisions if r['arm']=='C') and
              all(r['legal'] for r in final_c) and all(r['passed'] for r in parity))
    return hard,dict(residual_accepted=accept_c,seed43_authorized_by_preregistered_gate=accept_c,
                     case_acceptance=decisions,all_final_legal=all(r['legal'] for r in rows if r['stage']==600))


def evaluate(root, seed=None):
    plan,_,baseline,model_path,native,cases=restore(root)
    seed=plan['seed'] if seed is None else seed
    runs=verified_runs(root,seed,plan)
    out=root/f'evaluation_seed{seed}'; out.mkdir(exist_ok=False)
    frozen=FrozenActor(model_path)
    rows=[]; parity=[]; action_metrics=[]; values=[]; events=[]
    for stage in STAGES:
        for arm,(folder,manifest) in runs.items():
            evidence=manifest['milestones'].get(str(stage))
            path=folder/'milestones'/f'episode_{stage}.zip' if evidence else folder/'final_model.zip'
            expected=evidence['sha256'] if evidence else manifest['final_model_sha256']
            if sha(path)!=expected:
                raise ValueError(f'{arm} checkpoint differs from the native training ledger')
            named=ConditionAwareResidualTQC.load(path,device='cpu') if arm=='C' else None
            actor=frozen if arm=='C' else FrozenActor(path)
            for sig,case in cases.items():
                target=out/arm/str(stage)/case['scenario_id']
                result=run_composite(actor,named,case,plan['bridge'],target,seed=seed)
                metrics,trace=replay_row(result,case,case['config'])
                group=identity(baseline['cases'][sig]) | dict(arm=arm,stage=stage,model_sha256=expected,
                          gate=case['gate'] if arm=='C' else 0.,seed=seed,
                          training_decisions=evidence['decisions'] if evidence else manifest['training_data']['collected_decisions'],
                          components=str(target/'action_components.csv'),components_sha256=sha(target/'action_components.csv'))
                rows.append(group|metrics)
                if arm=='C':
                    samples=table(target/'action_components.csv')
                    for k in ACTION_NAMES:
                        np.testing.assert_array_equal([float(r['final_'+k]) for r in samples],
                                                      trace['action_'+k+'_normalized'][::2])
                    if case['gate']==0:
                        parity.append(dict(stage=stage,seed=seed,**protection(case,metrics,native[sig,'tqc'])))
                    a,v=diagnostic_rows(samples,named,case,stage)
                    action_metrics.extend(a)
                    values.extend(v)
                if stage==600 and case['focus_wave']:
                    events.extend(event_rows(trace,case['bounds_m'],case['focus_wave'],
                                             dict(group,trace_sha256=metrics['trace_sha256'])))
                print(f'{arm} {stage} {case["speed_kmh"]:g}/{case["road_mu"]:g}: safe={metrics["legal"]}',flush=True)
                write_table(out/'policy_replay_metrics.csv',rows)
            actor.require_unchanged()
    write_table(out/'protected_case_parity.csv',parity)
    write_table(out/'residual_action_metrics.csv',action_metrics)
    write_table(out/'residual_value_diagnostics.csv',values)
    write_table(out/'final_parameter_events.csv',events)
    hard,judgment=acceptance(rows,native,cases,parity,plan)
    write_table(out/'hard_case_improvement.csv',hard)
    write_json(out/'judgment.json',judgment,exclusive=True)
    fields=('policy_replay_metrics.csv','protected_case_parity.csv','residual_action_metrics.csv',
            'residual_value_diagnostics.csv','final_parameter_events.csv','hard_case_improvement.csv','judgment.json')
    write_json(out/'replay_lock.json',dict(protocol_sha256=sha(root/'protocol.json'),seed=seed,
               training_sha256={a:sha(p/'manifest.json') for a,(p,_) in runs.items()},
               evidence_sha256={name:sha(out/name) for name in fields}),exclusive=True)
    return judgment


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    evaluate(args.run.resolve(strict=True),args.seed)
