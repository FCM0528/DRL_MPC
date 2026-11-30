"""Closed-loop station-window interventions on the frozen arm A policies."""
import argparse
from pathlib import Path

import numpy as np

from dataset_manager import read_json, sha, write_json
from evaluate import write_rows
from fast_adaptation import ALGORITHMS, inverse_action, replay_row
from multi_case import load_study, parameter_point, verify_training_runs
from publish_report import table
from residual_adaptation import PRIMARY, identity, transition_window
from run_policy import run_policy


def intervene(root, bridge):
    root,bridge=root.resolve(strict=True),bridge.resolve(strict=True)
    source=Path(read_json(root/'protocol.json')['reference_study'])
    original,_,base=load_study(source,bridge=bridge)
    models=verify_training_runs(source,original,[source.parent/a for a in ALGORITHMS])
    sig,=tuple(sig for sig,item in base['cases'].items() if item['road_mu']==.6)
    case=original['cases'][sig]; fixed=base['cases'][sig]
    split=case['bounds_m'][1]
    arms={
        'upper_np_before_divider':((0,), (1.,), (split-10,split+15)),
        'neutral_qy_before_divider':((1,), None, (split-10,split+15)),
        'neutral_weights_before_divider':((1,2,3), None, (split-10,split+15)),
        'neutral_weights_after_divider':((1,2,3), None, (split,split+15)),
    }
    axis=case['action_envelope']
    point=parameter_point(fixed['baselines']['neutral']['config'])
    neutral_action=inverse_action(point,axis)
    folder=root/'mechanism'
    folder.mkdir(exist_ok=False)
    write_json(folder/'protocol.json',dict(reference_sha256=sha(source),scenario_id=case['scenario_id'],
               crossing_x_m=split,arms=arms,neutral_request=neutral_action.tolist(),
               budget=len(arms)*len(ALGORITHMS),seed=original['seed']),exclusive=True)
    comparison={r['controller']:r for r in table(source.parent/'replay'/'policy_replay_metrics.csv')
                if r['physical_signature']==sig}
    ledger=[]; transition=[]
    tag=identity(fixed)
    for algo in ALGORITHMS:
        model=Path(models[algo]['path'])/'final_model.zip'
        for label,(indices,targets,window) in arms.items():
            target=targets if targets else neutral_action[list(indices)]

            def override(action):
                action[list(indices)]=target
                return action

            result=run_policy(algo,model,bridge,case['config'],case['simfile'],folder/algo/label,
                              seed=original['seed'],export_report=True,diagnostic_source_config=case['config'],
                              action_override=override,intervention_window=window)
            metrics,data=replay_row(result,case,case['config'])
            row=dict(tag,algorithm=algo,arm=label,start_m=window[0],stop_m=window[1],model_sha256=sha(model))
            prior=comparison[algo]
            gains={f'{k}_delta':float(metrics[k])-float(prior[k]) for k in (*PRIMARY,'rmse_heading_deg')}
            ledger.append(row|metrics|gains)
            transition.extend(transition_window(data,row,split))
            write_rows(root/'low_grip_intervention.csv',ledger)
            write_rows(root/'low_grip_intervention_states.csv',transition)
            print(algo,label,metrics['legal'],f'Peak2 Δ={gains["peak2_delta"]:+.6f} m',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--bridge',type=Path,required=True)
    args=parser.parse_args()
    intervene(args.run,args.bridge)
