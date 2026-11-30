"""Complete the matched v2 fast-execution baseline and audit convergence."""
import argparse
from pathlib import Path

import numpy as np

from dataset_manager import read_json, sha, write_json
from evaluate import write_rows
from fast_adaptation import ALGORITHMS, BRIDGE_NAMES, read_rows, run_trials, training_lock
from multi_case import load_study, parameter_point, replay_study, verify_training_runs
from parity import check_neutral_parity
from report import control_trace
from scenario import resolve_config_value
from targeted_tracking import checkpoint_replays, diagnose_checkpoints


MILESTONES=(600,1200,1800,2400,3000)
PRIMARY=('peak_y_m','mae_y_m','peak1','mae1','peak2','mae2')
SECONDARY=('rmse_y_m','rmse1','rmse2')


def check_reference(path, bridge):
    spec,_,base=load_study(path,bridge=bridge)
    if (base['version']!='all6_static_baselines_v3' or spec['reward_scheme']!='joint_tracking_wave_balance_v2' or
            spec['observation_dim']!=20 or spec.get('replay_sampling') not in (None,'uniform') or
            spec['action_execution']!={'version':'fixed_log_slew_v2','weight_ratio':1.30,'np_steps':2} or
            spec.get('training_overrides')):
        raise ValueError('Expected the locked v2 version with 1.30 weight slew and the standard algorithms')
    for sig,case in spec['cases'].items():
        entry=base['cases'][sig]
        if (case['action_envelope']['np']['minimum'],case['action_envelope']['np']['maximum'])!=(28,44):
            raise ValueError('Prediction horizon differs from the frozen 28–44 range')
        fixed=entry['baselines']['weak']['config']
        if any(not np.isclose(case['action_envelope'][key]['weak_center'],value,rtol=1e-12,atol=0)
               for key,value in zip(BRIDGE_NAMES,parameter_point(fixed),strict=True)):
            raise ValueError('Action center differs from Weak MPC')
        if (int(resolve_config_value(fixed,'mpc','nc'))!=13 or
                float(resolve_config_value(fixed,'mpc','dt_s'))!=.04 or case['parity']['decision_steps']!=2):
            raise ValueError('Prediction/control horizon or sample period is not frozen')
    return spec,base


def initialize(reference, output, bridge, controller):
    spec,base=check_reference(reference,bridge)
    if sha(controller)!=spec['controller_sha256']:
        raise ValueError('Fixed-mode executable differs from the frozen controller')
    output.mkdir(parents=True,exist_ok=False)
    protocol=output/'protocol.json'
    write_json(protocol,dict(reference=str(reference),reference_sha256=sha(reference),seed=42,
        algorithms=list(ALGORITHMS),episodes_per_case=500,milestones=list(MILESTONES),
        selected_policy='final_training_diagnostic unless a separate frozen development set is available',
        phases='train standard first; late decay requires observed regression and independent validation',
        primary=list(PRIMARY),secondary=list(SECONDARY),ranking_margin_pct=2,
        bridge_sha256=sha(bridge),controller_sha256=sha(controller)),exclusive=True)
    rows=[]
    for sig,case in spec['cases'].items():
        path=output/'parity'/case['scenario_id']
        result=check_neutral_parity(bridge,controller,case['config'],case['simfile'],path,200,require_complete=True)
        trace=path/'bridge'/'episode_000001'/'bridge_trace.csv'
        data=control_trace(trace)
        weak=control_trace(base['cases'][sig]['baselines']['weak']['trace'])
        for field in ('x_m','ey_m','epsi_rad','steer_rad',*BRIDGE_NAMES):
            np.testing.assert_allclose(data[field],weak[field],rtol=0,atol=1e-7)
        rows.append(dict(scenario_id=case['scenario_id'],trace=str(trace),trace_sha256=sha(trace),**result))
        print(f'{case["scenario_id"]} real zero-action parity passed',flush=True)
    write_rows(output/'zero_action_parity.csv',rows)
    study=training_lock(reference,output/'standard',protocol,phase='v2_fast_standard_3000',episodes_per_case=500)
    lock=read_json(study)
    lock['episode_milestones']=list(MILESTONES[:-1])
    write_json(study,lock)
    return study


def finish(output,bridge):
    study=output/'standard'/'study_lock.json'
    spec,_,_=load_study(study,bridge=bridge)
    runs=[study.parent/a for a in ALGORITHMS]
    evidence=verify_training_runs(study,spec,runs)
    lengths=[read_json(run/'manifest.json')['training_data']['collected_decisions'] for run in runs]
    if len(set(lengths))!=1:
        raise ValueError('Algorithms did not share the actual decision budget')
    replay=study.parent/'replay'
    if replay.exists() and not (replay/'replay_lock.json').is_file():
        replay=study.parent/'replay_verified'
    if not (replay/'replay_lock.json').is_file():
        replay_study(study,runs,replay,bridge)
    milestone_path=output/'milestone_replay'
    if not (milestone_path/'replay_lock.json').is_file():
        checkpoint_replays([('v2_fast_3000',study,bridge,MILESTONES)],milestone_path)
    if not (output/'diagnostics').exists():
        diagnose_checkpoints(milestone_path,output/'diagnostics')
    write_json(output/'finished.json',dict(study=str(study),study_sha256=sha(study),models=evidence,replay=str(replay),
        final_metrics_sha256=sha(replay/'policy_replay_metrics.csv'),
        milestones_sha256=sha(milestone_path/'checkpoint_metrics.csv')),exclusive=True)


def prepare_late_decay(standard,selection,output,bridge):
    from development_validation import load_calibration
    from train import load_training_settings

    standard,selection=map(lambda p:Path(p).resolve(strict=True),(standard,selection))
    completed=read_json(standard/'finished.json')
    source=Path(completed['study'])
    spec,_,_=load_study(source,bridge=bridge)
    if sha(source)!=completed['study_sha256'] or spec.get('study_phase')!='v2_fast_standard_3000':
        raise ValueError('Late decay requires the completed locked standard study')
    decision=read_json(selection)
    metrics=selection.with_name('checkpoint_metrics.csv')
    if (decision['scope']!='retrospective_development_validation' or decision['validation_for_gradients'] or
            sha(decision['plan'])!=decision['plan_sha256'] or sha(metrics)!=decision['metrics_sha256']):
        raise ValueError('Late decay requires sealed independent validation outcomes')
    plan=read_json(decision['plan'])
    calibration=load_calibration(plan['calibration'])
    if sha(plan['calibration'])!=decision['calibration_sha256']:
        raise ValueError('Independent calibration changed')
    td3=[row for row in read_rows(metrics) if row['algorithm']=='td3' and row['study_sha256']==completed['study_sha256']
         and int(row['milestone']) in (1800,3000)]
    stages={episode:{r['physical_signature']:r for r in td3 if int(r['milestone'])==episode} for episode in (1800,3000)}
    if (len(td3)!=2*len(calibration['cases']) or
            any(set(table)!=set(calibration['cases']) for table in stages.values()) or
            any(r['legal']!='True' or sha(r['model'])!=r['model_sha256'] or sha(r['trace'])!=r['trace_sha256'] for r in td3)):
        raise ValueError('Require complete legal independent TD3 replays at 1800 and 3000')
    fields=('peak1','mae1','peak2','mae2')
    regressions=[dict(case=key,metric=field,ratio=float(row[field])/float(stages[1800][key][field]))
                 for key,row in stages[3000].items() for field in fields
                 if float(row[field])>1.10*float(stages[1800][key][field])]
    if not regressions:
        raise ValueError('No independent TD3 wave Peak or MAE regression above 10%')
    config=Path(__file__).resolve().parents[1]/'configs'/'rl_training_late_decay_v1.ini'
    base=load_training_settings(spec['training_config'])
    candidate=load_training_settings(config)
    if candidate!=base|{'optimizer_rate_schedule':'late_decay_v1'}:
        raise ValueError('Optimizer candidate changes a setting beyond its schedule')
    output.mkdir(parents=True,exist_ok=False)
    protocol=output/'protocol.json'
    write_json(protocol,dict(standard=str(source),standard_sha256=sha(source),
        development_selection=str(selection),development_selection_sha256=sha(selection),
        regressions=regressions,milestones=list(MILESTONES),seed=42),exclusive=True)
    study=training_lock(source,output/'candidate',protocol,phase='v2_fast_late_decay_3000',episodes_per_case=500)
    candidate_lock=read_json(study)
    candidate_lock.update(training_config=str(config),training_config_sha256=sha(config),episode_milestones=list(MILESTONES[:-1]))
    write_json(study,candidate_lock)
    return study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bridge',type=Path,required=True)
    p.add_argument('--controller',type=Path)
    p.add_argument('--finish',action='store_true')
    p.add_argument('--prepare-late-decay',nargs=2,type=Path,metavar=('STANDARD_RUN','DEV_SELECTION'))
    a=p.parse_args()
    output=a.out.resolve()
    bridge=a.bridge.resolve(strict=True)
    if a.prepare_late_decay:
        if a.finish or a.reference or a.controller:
            p.error('set only the completed standard run and validation selection for the optimizer candidate')
        print(prepare_late_decay(*a.prepare_late_decay,output,bridge))
        return
    if not a.finish:
        if not a.reference or not a.controller:
            p.error('a new run requires a frozen reference and fixed controller')
        study=initialize(a.reference.resolve(strict=True),output,bridge,a.controller.resolve(strict=True))
        run_trials([(study,ALGORITHMS)],bridge,parallel_algorithms=True)
    finish(output,bridge)


if __name__=='__main__':
    main()
