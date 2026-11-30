"""Audit fixed-budget historical CarSim horizon requests from locked replays."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np

from dataset_manager import read_json, sha
from publish_report import table, write_table
from report import control_trace


def longest_seconds(flags, dt):
    return dt * max((sum(1 for _ in group) for flag,group in itertools.groupby(flags) if flag),default=0)


def audit(study, replay, milestones, destination):
    study_lock = read_json(study)
    final_lock = read_json(replay/'replay_lock.json')
    finished = read_json(study.parent.parent/'finished.json')
    final_path = replay/'policy_replay_metrics.csv'
    milestones_path = milestones/'checkpoint_metrics.csv'
    if (final_lock['study_lock_sha256']!=sha(study) or final_lock['policy_replay_metrics_sha256']!=sha(final_path)
            or finished['study_sha256']!=sha(study) or finished['milestones_sha256']!=sha(milestones_path)):
        raise ValueError('Historical control data differs from frozen evidence')
    bounds = {v['scenario_id']:v for v in study_lock['cases'].values()}
    ledger = [*table(final_path),*(r for r in table(milestones_path) if int(r['milestone'])<3000)]
    if len(ledger)!=90:
        raise ValueError('Expected 18 final and 72 intermediate replays')
    execution, occupancy, events = [], [], []
    for row in ledger:
        source = Path(row['trace'])
        if sha(source)!=row['trace_sha256']:
            raise ValueError('Historical control trace changed')
        case = bounds[row['scenario_id']]
        low,high = (case['action_envelope']['np'][key] for key in ('minimum','maximum'))
        before,split,after = case['bounds_m']
        data = control_trace(source)
        x,t = data['x_m'],data['time_s']
        w1,w2 = (x>=before)&(x<split),(x>=split)&(x<=after)
        identity = dict(scenario_id=row['scenario_id'],speed_kmh=row['speed_kmh'],road_mu=row['road_mu'],
                        controller=row.get('controller') or row['algorithm'],episodes=int(row.get('milestone',3000)),
                        model_sha256=row['model_sha256'],trace_sha256=row['trace_sha256'])
        windows = [('full',np.ones(len(x),dtype=bool)),('wave1',w1),('wave2',w2)]
        for wave,mask in enumerate((w1,w2),1):
            indices = np.flatnonzero(mask)
            peak = indices[np.abs(data['ey_m'][mask]).argmax()]
            pre_peak = (t>=t[peak]-.5)&(t<=t[peak])
            windows.append((f'pre_peak{wave}',pre_peak))
            for i in np.flatnonzero(pre_peak):
                events.append(dict(identity,wave=wave,time_from_peak_s=t[i]-t[peak],
                    **{key:data[key][i] for key in ('time_s','x_m','ey_m','epsi_rad','steer_rad','np','target_np',
                                     'q_y','q_psi','r_delta','body_ay_mps2','measured_beta_rad','qp_failed')}))
        decision = np.arange(len(x))%case['parity']['decision_steps']==0
        for name,mask in windows:
            actual, target = data['np'][mask],data['target_np'][mask]
            commanded = decision[mask]
            delta = np.diff(actual)
            e = dict(identity,window=name,control_samples=len(actual),requested_min=int(target.min()),
                     requested_max=int(target.max()),executed_min=int(actual.min()),executed_max=int(actual.max()),
                     executed_mean=float(actual.mean()),executed_std=float(actual.std()),
                     executed_histogram=json.dumps(dict(sorted(Counter(map(int,actual)).items()))),
                     target_error_mean_steps=float(np.abs(target-actual).mean()),
                     slew_limited_decisions_fraction=float(np.mean(target[commanded]!=actual[commanded])),
                     reversal_count=int(np.count_nonzero(np.diff(np.sign(delta[delta != 0])))))
            execution.append(e)
            summary = dict(identity,window=name)
            for label,bound,condition in (('lower',low,actual<=low+1),('upper',high,actual>=high-1)):
                summary.update({f'{label}_np':bound, f'executed_at_{label}_fraction':float(np.mean(actual==bound)),
                    f'near_{label}_fraction':float(np.mean(condition)),
                    f'target_at_{label}_fraction':float(np.mean(target==bound)),
                    f'target_{label}_longest_s':longest_seconds(target==bound,.04),
                    f'executed_{label}_longest_s':longest_seconds(actual==bound,.04)})
            occupancy.append(summary)
    destination.mkdir(parents=True,exist_ok=True)
    for name,rows in (('np_execution_audit.csv',execution),('np_boundary_occupancy.csv',occupancy),
                      ('np_peak_event_audit.csv',events)):
        write_table(destination/name,rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('study','replay','milestones','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    audit(args.study,args.replay,args.milestones,args.output)
