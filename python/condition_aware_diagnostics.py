"""Peak-event auditing and a fixed, causal set of actual CarSim interventions."""
import argparse
from pathlib import Path

import numpy as np

from condition_aware_experiment import restore
from condition_aware_tqc import ACTION_NAMES
from dataset_manager import sha, write_json
from fast_adaptation import inverse_action, replay_row
from publish_report import write_table
from report import control_trace
from residual_adaptation import PRIMARY, SECONDARY, identity
from run_policy import run_policy


# No factors or activation stations depend on a realized peak or future state.
FROZEN_INTERVENTIONS = {
    (70.,.6): (('qy_04','qy',.4),('qy_08','qy',.8),('rdelta_08','rdelta',.8),
               ('np_08','np',.8),('qpsi_rdelta_08','qpsi_rdelta',.8),('qy_rdelta_08','qy_rdelta',.8)),
    (75.,.8): (('rdelta_04','rdelta',.4),('rdelta_08','rdelta',.8),('qpsi_08','qpsi',.8),
               ('qpsi_rdelta_04','qpsi_rdelta',.4),('qpsi_rdelta_08','qpsi_rdelta',.8),('np_08','np',.8)),
    (80.,.8): (('rdelta_04','rdelta',.4),('rdelta_08','rdelta',.8),('qy_04','qy',.4),
               ('qy_08','qy',.8),('qy_rdelta_08','qy_rdelta',.8),('np_08','np',.8)),
}
EVENT_FIELDS = ('time_s','x_m','ey_m','epsi_rad','e_course_rad','yaw_rate_radps','measured_beta_rad',
                'steer_rad','actual_steer_rad','body_ay_mps2','reference_curvature_inv_m',
                *ACTION_NAMES,*(f'target_{key}' for key in ACTION_NAMES))


def event_rows(data, bounds, wave, tags):
    start,end=bounds[wave-1:wave+1]
    x,t=data['x_m'],data['time_s']
    region=(x>=start)&((x<end) if wave==1 else (x<=end))
    indices=np.flatnonzero(region)
    if indices.size==0:
        return []
    peak=indices[np.argmax(np.abs(data['ey_m'][indices]))]
    psi=data['psi_rad']; ref=psi-data['epsi_rad']
    dx=data['vx_mps']*np.cos(psi)-data['vy_mps']*np.sin(psi)
    dy=data['vx_mps']*np.sin(psi)+data['vy_mps']*np.cos(psi)
    rate=dy-np.tan(ref)*dx
    output=[]
    for lead in (0.,.2,.4,.8):
        idx=int(np.abs(t[:peak+1]-(t[peak]-lead)).argmin())
        output.append(dict(tags,wave=wave,requested_lead_s=lead,actual_lead_s=t[peak]-t[idx],
                           peak_abs_m=abs(data['ey_m'][peak]),peak_station_m=x[peak],ey_dot_mps=rate[idx],
                           **{key:data[key][idx] for key in EVENT_FIELDS}))
    return output


def modification(mode, strong, neutral):
    def apply(action):
        if mode in ('qy','qy_rdelta'):
            action[1]=max(action[1],strong[1])
        if mode in ('rdelta','qy_rdelta','qpsi_rdelta'):
            action[3]=action[3]+.5*(min(action[3],neutral[3])-action[3])
        if mode in ('qpsi','qpsi_rdelta'):
            action[2]=.5*(action[2]+strong[2])
        if mode=='np':
            action[0]=.5*(action[0]+strong[0])
        return action
    return apply


def diagnose(root):
    plan,_,baseline,model,reference,cases=restore(root)
    folder=root/'interventions'; folder.mkdir(exist_ok=False)
    candidates={}
    events=[]
    for sig,case in cases.items():
        wave=case['focus_wave']
        if wave is None:
            continue
        base=baseline['cases'][sig]
        source=reference[sig,'tqc']
        events.extend(event_rows(control_trace(source['trace']),case['bounds_m'],wave,
                                 dict(identity(base),arm='A',trace_sha256=source['trace_sha256'])))
        begin,end=case['bounds_m'][wave-1:wave+1]
        planned=FROZEN_INTERVENTIONS[case['speed_kmh'],case['road_mu']]
        candidates[sig]=[dict(name=name,mode=mode,lead_s=lead,start_m=max(0.,begin-case['speed_kmh']*lead/3.6),
                              stop_m=end) for name,mode,lead in planned]
    write_json(folder/'protocol.json',dict(base_model_sha256=sha(model),budget_per_case=6,
               intervention_source='current station and immutable geometry only',
               weights='Qy floor at Strong, Rdelta halfway toward a Neutral cap, Qpsi and Np halfway toward Strong',
               paired_reference='formal TQC final, training_diagnostic',cases=candidates),exclusive=True)
    write_table(root/'parameter_event_audit.csv',events)
    results=[]
    for sig,items in candidates.items():
        case=cases[sig]; base=baseline['cases'][sig]; reference_row=reference[sig,'tqc']
        env=case['action_envelope']
        targets={role:inverse_action([env[k]['references'][role]['value'] for k in ACTION_NAMES],env)
                 for role in ('strong','neutral')}
        for item in items:
            replay=run_policy('tqc',model,plan['bridge'],case['config'],case['simfile'],
                folder/case['scenario_id']/item['name'],seed=plan['seed'],export_report=True,
                diagnostic_source_config=case['config'],intervention_window=(item['start_m'],item['stop_m']),
                action_override=modification(item['mode'],targets['strong'],targets['neutral']))
            measured,data=replay_row(replay,case,case['config'])
            info=dict(identity(base),**item,focus_wave=case['focus_wave'],model_sha256=sha(model))
            gains={f'{key}_gain_pct':100*(1-measured[key]/float(reference_row[key]))
                   for key in (*PRIMARY,*SECONDARY) if measured[key] is not None}
            results.append(info | measured | gains)
            events.extend(event_rows(data,case['bounds_m'],case['focus_wave'],
                         dict(info,arm='intervention',trace_sha256=measured['trace_sha256'])))
            write_table(root/'intervention_results.csv',results)
            write_table(root/'parameter_event_audit.csv',events)
            print(case['speed_kmh'],case['road_mu'],item['name'],measured['legal'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    diagnose(parser.parse_args().run.resolve(strict=True))
