"""Prepare and run matched-budget CarSim residual adaptation experiments."""
import argparse
import math
from pathlib import Path

import numpy as np

from dataset_manager import read_json, sha, write_json
from evaluate import reward_terms, write_rows
from evaluate_dual import full4_horizon
from fast_adaptation import ALGORITHMS, BRIDGE_NAMES, replay_row, run_trials, step_replay, training_lock
from multi_case import ini_delta, load_study, parameter_point
from parity import check_neutral_parity
from publish_report import table
from report import control_trace
from scenario import controller_policy_signature, resolve_config_value, snapshot_config
from scenario_strong import PARAMETERS
from train import controller_config_hashes


RANGES = {60:(20,36),65:(22,36),70:(28,44),75:(28,44),80:(28,48)}
ARMS = {'B':('weak',0), 'B_fixed16':('weak',16), 'C':('neutral',16)}
WEIGHTS = BRIDGE_NAMES[1:]
PRIMARY = ('peak1','peak2','mae1','mae2','peak_y_m','mae_y_m')
SECONDARY = ('rmse1','rmse2','rmse_y_m','rmse_heading_deg')
VERSION = 'case_residual_adaptation_v1'


def identity(base):
    return {k:base[k] for k in ('scenario_id','physical_signature','speed_kmh','road_mu')}


def load_parent(lock):
    path = Path(lock['residual_parent'])
    if sha(path)!=lock['residual_parent_sha256']:
        raise ValueError('Original Weak-initialized study changed')
    parent = read_json(path)
    if (parent['horizon_contract_version']!='case_conditioned_joint_horizon_v1' or
            parent['baseline_map_sha256']!=lock['baseline_map_sha256'] or set(parent['cases'])!=set(lock['cases'])):
        raise ValueError('Residual contract does not share the original fixed baseline')
    return parent


def recenter(values, center):
    lo,hi = values[0],values[-1]
    if center==lo:
        lo = math.floor(center)-1
    if center==hi:
        hi = math.ceil(center)+1
    if not 0<lo<center<hi:
        raise ValueError('Neutral lies outside the inherited positive action envelope')
    return (lo,center,hi)


def config_changes(original, role, scale, low, high, fixed):
    delta = {'rl.min_np':low,'rl.max_np':high}
    if scale:
        delta['rl_reward.np_change_scale_steps']=scale
    if role=='neutral':
        point=parameter_point(fixed[role]['config'])
        delta.update(zip(PARAMETERS.values(),point,strict=True))
        for name,center in zip(WEIGHTS,point[1:],strict=True):
            key=f'rl.{name}_values'
            delta[key]=', '.join(format(x,'.17g') for x in recenter(original[key],center))
    return delta


def validate_policy_case(lock, case, parent, fixed):
    role,scale=ARMS[lock['residual_arm']]
    if case['initialization_role']!=role or case['initialization_contract']!=f'case_{role}_residual_v1':
        raise ValueError('Unexpected residual initialization')
    origin=controller_policy_signature(parent['config'])
    found=controller_policy_signature(case['config'])
    h=case['horizon']
    delta=config_changes(origin,role,scale,h['np_min'],h['np_max'],fixed)
    for k,v in delta.items():
        origin[k]=tuple(float(x.strip()) for x in str(v).split(','))
    anchors=[parameter_point(b['config'])[0] for b in fixed.values()]
    if (origin!=found or not 20<=h['np_min']<=min(anchors)<=max(anchors)<=h['np_max']<=48 or
            case['weak_np']!=parameter_point(fixed['weak']['config'])[0] or
            any(not row['legal'] or sha(row['trace'])!=row['trace_sha256'] for row in case['endpoint_probes']) or
            {row['endpoint_np'] for row in case['endpoint_probes']}!={h['np_min'],h['np_max']}):
        raise ValueError('Residual action envelope or its native evidence changed')


def transition_window(data, tags, split):
    ref=data['psi_rad']-data['epsi_rad']
    xdot=data['vx_mps']*np.cos(data['psi_rad'])-data['vy_mps']*np.sin(data['psi_rad'])
    ydot=data['vx_mps']*np.sin(data['psi_rad'])+data['vy_mps']*np.cos(data['psi_rad'])
    ey_dot=ydot-np.tan(ref)*xdot
    fields=('time_s','x_m','ey_m','epsi_rad','e_course_rad','yaw_rate_radps','measured_beta_rad','steer_rad',
            'actual_steer_rad','reference_curvature_inv_m',*BRIDGE_NAMES,*('target_'+k for k in BRIDGE_NAMES))
    mask=np.abs(data['x_m']-split)<=10
    return [dict(tags,relative_x_m=data['x_m'][i]-split,ey_dot_mps=ey_dot[i],
                 **{key:data[key][i] for key in fields}) for i in np.flatnonzero(mask)]


def audit_a(source, bridge, output, history, base):
    replay=source.parent/'replay'
    lock=read_json(replay/'replay_lock.json')
    rows=table(replay/'policy_replay_metrics.csv')
    if (lock['study_lock_sha256']!=sha(source) or
            lock['policy_replay_metrics_sha256']!=sha(replay/'policy_replay_metrics.csv') or len(rows)!=18):
        raise ValueError('A requires the exact eighteen frozen final traces')
    audits=[]; states=[]
    for row in rows:
        sig=row['physical_signature']; case=history['cases'][sig]; trace=Path(row['trace'])
        if sha(trace)!=row['trace_sha256']:
            raise ValueError('Changed A trace')
        data=control_trace(trace)
        cfg=Path(case['config'])
        contract=controller_policy_signature(cfg)
        lo,hi=(int(contract[k][0]) for k in ('rl.min_np','rl.max_np'))
        weight=float(resolve_config_value(cfg,'rl_reward','w_np_change'))
        delta=np.abs(data['np']-np.r_[case['weak_np'],data['np'][:-1]])
        original=weight*np.clip(delta/(hi-lo),0,1)**2
        fixed=weight*np.clip(delta/16,0,1)**2
        steer=float(resolve_config_value(trace.with_name('effective_config.ini'),'constraints','max_steer_deg'))
        terms,_=reward_terms(data,cfg,np.deg2rad(steer))
        np.testing.assert_allclose(terms['parameter_switch'],data['reward_parameter_switch_loss'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(terms['total'],data['reward_total_loss'],rtol=0,atol=1e-8)
        tag=dict(identity(base['cases'][sig]),algorithm=row['controller'],trace_sha256=row['trace_sha256'])
        for label,mask in (('all',np.ones(len(delta),dtype=bool)),
                           ('wave1',(data['x_m']>=case['bounds_m'][0])&(data['x_m']<case['bounds_m'][1])),
                           ('wave2',(data['x_m']>=case['bounds_m'][1])&(data['x_m']<=case['bounds_m'][2]))):
            total=data['reward_total_loss'][mask].sum()
            audits.append(dict(tag,segment=label,original_span=hi-lo,matched_move_multiplier=(16/(hi-lo))**2,
                               np_changes=int(np.count_nonzero(delta[mask])),
                               mean_np_loss=float(original[mask].mean()),
                               recorded_np_total_pct=float(100*original[mask].sum()/total),
                               frozen16_np_total_pct=float(100*fixed[mask].sum()/total),
                               weight_switch_total_pct=float(100*(terms['parameter_switch'][mask]-original[mask]).sum()/total),
                               rms_observation_np=float(np.sqrt(np.mean((2*(data['np'][mask]-lo)/(hi-lo)-1)**2))),
                               obs_unit_per_step=2/(hi-lo),negative_np_action_extent=case['weak_np']-lo,
                               positive_np_action_extent=hi-case['weak_np'],
                               **{f'{k}_log_half_span':.5*math.log(contract[f'rl.{k}_values'][-1]/
                                                                  contract[f'rl.{k}_values'][0]) for k in WEIGHTS}))
        if float(row['road_mu'])==.6:
            states.extend(transition_window(data,tag,case['bounds_m'][1]))
    write_rows(output/'np_reward_scale_audit.csv',audits)
    write_rows(output/'low_grip_transition.csv',states)


def prepare_arm(source, output, name, bridge, controller, *, ranges=None, scans=()):
    history,_,base=load_study(source)
    folder=output/name
    folder.mkdir(exist_ok=False)
    role,scale=ARMS[name]
    entries={}; audit=[]; envelopes=[]; probes=[]; baseline_checks=[]
    for sig,case in history['cases'].items():
        fixed=base['cases'][sig]['baselines']
        tag=identity(base['cases'][sig])
        h=base['cases'][sig]['horizon']; weak=parameter_point(fixed['weak']['config'])
        chosen=parameter_point(fixed[role]['config'])
        original=controller_policy_signature(case['config'])
        old=(h['np_min'],h['np_max'])
        requested=RANGES[tag['speed_kmh']] if ranges is None else tuple(ranges[sig])
        low,high=requested
        sim=case['simfile']
        work=folder/'cases'/tag['scenario_id']
        original_copy=snapshot_config(case['config'],work/'config')
        if scans:
            from joint_horizon_baselines import safe_run

            for p in requested:
                matches=[r for r in scans if r['physical_signature']==sig and int(r['nc'])==h['nc'] and int(r['np'])==p]
                if not matches:
                    strong=parameter_point(fixed['strong']['config'])
                    measured=safe_run(controller,sim,work/f'fixed_horizon_{p}',fixed['strong']['config'],
                                      case['bounds_m'],'strong', (p,h['nc'],*strong[1:]),p)
                    baseline_checks.append(dict(tag,**measured))
        for attempt in range(3):
            if not low<chosen[0]<high:
                raise ValueError('Action range does not contain the initialization strictly')
            changes=config_changes(original,role,scale,low,high,fixed)
            cfg=ini_delta(original_copy,f'{name}_{attempt}.ini',changes)
            safety=[]
            for sign,endpoint in ((-1,low),(1,high)):
                action=np.array([sign,0.,0.,0.])
                result=step_replay(bridge,dict(case,config=cfg),work/f'endpoint_{attempt}_{endpoint}',action)
                m,data=replay_row(result,case,cfg)
                if not np.all(data['target_np']==endpoint) or endpoint not in data['np']:
                    raise ValueError('Full closed-loop probe failed to exercise the endpoint')
                m.update(tag,arm=name,attempt=attempt,np_min=low,np_max=high,endpoint_np=endpoint)
                safety.append(m); probes.append(m)
            if all(row['legal'] for row in safety):
                break
            if ranges is not None:
                raise ValueError(f'Shared range failed {name} probe for {tag}')
            next_low=old[0] if not safety[0]['legal'] else low
            next_high=old[1] if not safety[1]['legal'] else high
            if tag['speed_kmh']==80 and not safety[1]['legal'] and high==48:
                next_high=44
            if (next_low,next_high)==(low,high):
                raise ValueError(f'Unsafe endpoint without a narrower planned fallback: {tag}')
            low,high=next_low,next_high
        else:
            raise ValueError(f'No tested safe action range: {tag}')
        parity=check_neutral_parity(bridge,controller,cfg,sim,work/'parity',200,require_complete=True)
        trace=work/'parity'/'bridge'/'episode_000001'/'bridge_trace.csv'
        data=control_trace(trace); comparator=control_trace(fixed[role]['trace'])
        for k in ('x_m','ey_m','epsi_rad','steer_rad',*BRIDGE_NAMES):
            np.testing.assert_allclose(data[k],comparator[k],rtol=0,atol=1e-7)
        full4_horizon(data,controller_policy_signature(cfg))
        config_path=next((work/'parity'/'fixed').glob('*/effective_config.ini'))
        steer=float(resolve_config_value(config_path,'constraints','max_steer_deg'))
        terms,_=reward_terms(data,cfg,np.deg2rad(steer))
        delta=float(np.max(np.abs(terms['total']-data['reward_total_loss'])))
        np.testing.assert_allclose(terms['total'],data['reward_total_loss'],rtol=0,atol=1e-10)
        audit.append(dict(tag,arm=name,term='total',max_absolute_error=delta,zero_action_center=role,
                          parity_sha256=sha(trace),**parity))
        final=controller_policy_signature(cfg)
        envelopes.append(dict(tag,arm=name,initialization=role,initial_np=chosen[0],nc=h['nc'],np_min=low,np_max=high,
                              requested_min=requested[0],requested_max=requested[1],np_change_scale=scale or high-low,
                              **{f'{k}_{bound}':final[f'rl.{k}_values'][i] for k in WEIGHTS
                                 for bound,i in (('min',0),('center',len(final[f'rl.{k}_values'])//2),('max',-1))}))
        entries[sig]=dict(case,config=str(cfg),config_chain_sha256=controller_config_hashes(cfg),parity=parity,
                          parity_trace=str(trace),parity_sha256=sha(trace),action_probe_trace=safety[0]['trace'],
                          action_probe_sha256=safety[0]['trace_sha256'],endpoint_probes=safety,initial_np=chosen[0],
                          horizon=dict(nc=h['nc'],np_min=low,np_max=high),initialization_role=role,
                          initialization_contract=f'case_{role}_residual_v1')
        for k in BRIDGE_NAMES:
            values=(low,chosen[0],high) if k=='np' else final[f'rl.{k}_values']
            entries[sig]['action_envelope'][k]=dict(case['action_envelope'][k],minimum=values[0],maximum=values[-1],
                                                   center=values[len(values)//2])
        print(f'{name} {tag["speed_kmh"]:g} mu={tag["road_mu"]:g} {low}–{high}; {role} parity passed',flush=True)
    write_rows(folder/'np_range_audit.csv',envelopes)
    write_rows(folder/'safety_probes.csv',probes)
    if baseline_checks:
        write_rows(folder/'supplemental_fixed_scans.csv',baseline_checks)
    reward=folder/'reward_numeric_audit.csv'
    write_rows(reward,audit)
    parent=Path(history.get('parent_preflight',source))
    lock=read_json(parent)
    lock.update(horizon_contract_version=VERSION,residual_arm=name,residual_parent=str(parent),
                residual_parent_sha256=sha(parent),cases=entries,reward_audit_sha256=sha(reward),
                bridge_sha256=sha(bridge),controller_sha256=sha(controller))
    path=folder/'study_lock.json'
    write_json(path,lock,exclusive=True)
    load_study(path,bridge=bridge)
    return path


def start(source, scan_root, output, bridge, controller):
    source,scan_root,output,bridge,controller=(p.resolve() for p in (source,scan_root,output,bridge,controller))
    history,_,base=load_study(source,bridge=bridge)
    output.mkdir(parents=True,exist_ok=False)
    paths=[scan_root/n for n in ('np_nc_joint_sweep.csv','np_nc_local_search.csv','np_nc_pareto_candidates.csv')]
    scans=table(paths[0])+table(paths[1])
    if len(scans)!=857 or len({r['scenario_id'] for r in table(paths[2])})!=6:
        raise ValueError('The archived joint horizon scan inventory changed')
    protocol=output/'protocol.json'
    write_json(protocol,dict(version=VERSION,reference_study=str(source),reference_sha256=sha(source),
               scan_sha256={p.name:sha(p) for p in paths},baseline_map_sha256=history['baseline_map_sha256'],
               ranges=RANGES,arms=ARMS,seed=history['seed'],episodes_per_case=100,
               endpoint_safety='Both real endpoint requests using original weight centers; 80 km/h upper cap can '
               'fall from 48 to 44 then to the old upper bound. Other failed extremes fall back to the old bound.',
               advancement='All cases must be safe for each algorithm. Compare six-case means of primary lateral '
               'errors and both wave means. Any safe arm with positive mean lateral improvement in at least one '
               'algorithm warrants bounded mechanism research. Final target is +5% Peak and MAE and <=2% local loss.',
               mechanism=dict(tqc_drops=[1,2,3],td3_late_decay=True,ddpg_late_decay=True,tqc_late_decay=True),
               formal_episodes_per_case=500),exclusive=True)
    audit_a(source,bridge,output,history,base)
    template=prepare_arm(source,output,'B',bridge,controller,scans=scans)
    lock=training_lock(template,output/'B_600',protocol,phase='residual_B',seed=history['seed'])
    run_trials([(lock,ALGORITHMS)],bridge,parallel_algorithms=True)


def prepare_followup(output, name, bridge, controller, *, train=False):
    output,bridge,controller=(p.resolve(strict=True) for p in (output,bridge,controller))
    plan=read_json(output/'protocol.json')
    source=Path(plan['reference_study'])
    if sha(source)!=plan['reference_sha256']:
        raise ValueError('The frozen reference changed')
    first=read_json(output/'B'/'study_lock.json')
    ranges={sig:(c['horizon']['np_min'],c['horizon']['np_max']) for sig,c in first['cases'].items()}
    lock=output/name/'study_lock.json'
    if not lock.is_file():
        lock=prepare_arm(source,output,name,bridge,controller,ranges=ranges)
    if train:
        trial=training_lock(lock,output/f'{name}_600',output/'protocol.json',
                           phase='residual_'+name,seed=plan['seed'])
        run_trials([(trial,ALGORITHMS)],bridge,parallel_algorithms=True)
        return trial
    return lock


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('output','bridge','controller'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--scan-root',type=Path)
    parser.add_argument('--followup',choices=('B_fixed16','C'))
    parser.add_argument('--train',action='store_true')
    args=parser.parse_args()
    if args.followup:
        prepare_followup(args.output,args.followup,args.bridge,args.controller,train=args.train)
    elif args.source and args.scan_root:
        start(args.source,args.scan_root,args.output,args.bridge,args.controller)
    else:
        parser.error('a new experiment requires --source and --scan-root')
