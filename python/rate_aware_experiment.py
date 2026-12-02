"""Freeze a matched native action-mapping study, then audit its CarSim preflight."""
import argparse
import csv
from pathlib import Path

import numpy as np

from action_mapping import (ABSOLUTE_EXECUTION, BRIDGE_NAMES, INCREMENTAL_EXECUTION, NP_EXECUTION,
                            WEIGHT_EXECUTION, execute_rate_action, rate_action_audit, rate_action_center)
from condition_aware_experiment import checked_cases, load_reference, protection, run_composite, write_archive_check
from condition_aware_tqc import FrozenActor
from dataset_manager import read_json, sha, write_json
from fast_adaptation import replay_row
from multi_case import ACTION_VERSION, REWARD_MODE, ini_delta, load_study, verify_training_runs
from publish_report import archived_sha, table, write_table
from scenario import controller_policy_signature, snapshot_config
from train import controller_config_hashes


VERSION = 'rate_aware_incremental_study_v1'
MODES = dict(absolute=ABSOLUTE_EXECUTION, np_only=NP_EXECUTION,
             weights_only=WEIGHT_EXECUTION, full=INCREMENTAL_EXECUTION)
ALGORITHMS = ('ddpg', 'td3', 'tqc')
MILESTONES = [100, 200, 300, 400, 500]
PROTECTED_ARCHIVE = 'all6_condition_aware_residual_tqc_20261201_094705'
PILOT_ARCHIVE = 'all6_joint_horizon_optimization_20261130_155326_verified_pilot_rebuild'


def bound_paths(protocol, bindings):
    for key, digest in bindings.items():
        if sha(protocol[key]) != protocol[digest]:
            raise ValueError(f'Changed or missing locked artifact: {key}')


def load_rate_study(lock, bridge):
    plan_path = Path(lock['campaign_protocol'])
    if sha(plan_path) != lock['campaign_protocol_sha256']:
        raise ValueError('Campaign protocol changed')
    plan = read_json(plan_path)
    bound_paths(plan, {key: key+'_sha256' for key in ('pilot_lock', 'bridge', 'frozen_model')})
    if bridge and Path(bridge).resolve() != Path(plan['bridge']).resolve():
        raise ValueError('Expected the experiment Release bridge')
    parent, dataset, baselines = load_study(plan['pilot_lock'])
    mode = MODES[lock['variant']]
    expected = parent | dict(version=VERSION, bridge_sha256=plan['bridge_sha256'], episodes_per_case=100,
                             episode_milestones=MILESTONES, action_mapping_version=ACTION_VERSION if
                             mode==ABSOLUTE_EXECUTION else mode, safety=plan['safety'])
    if (any(lock.get(k)!=v for k,v in expected.items() if k!='cases') or
            set(lock['cases'])!=set(parent['cases'])):
        raise ValueError('Variant changes the preregistered training budget or source')
    for sig, row in lock['cases'].items():
        original = parent['cases'][sig]
        if ({k:v for k,v in row.items() if k not in ('config','config_chain_sha256')} !=
                {k:v for k,v in original.items() if k not in ('config','config_chain_sha256')}):
            raise ValueError('Variant changed a native case or non-action metadata')
        expected_config = controller_policy_signature(original['config'])
        if mode != ABSOLUTE_EXECUTION:
            expected_config['rl.action_execution_mode'] = mode
        if (controller_policy_signature(row['config']) != expected_config or
                controller_config_hashes(Path(row['config'])) != row['config_chain_sha256']):
            raise ValueError('Variant must change only the action-execution selector')
    return lock, dataset, baselines


def initialize(root, provenance, pilot_lock, bridge):
    root, provenance, pilot_lock, bridge = (Path(p).resolve() for p in (root, provenance, pilot_lock, bridge))
    native = read_json(provenance)
    published = Path('reports/published')/PROTECTED_ARCHIVE
    public = read_json(published/'protocol.json')
    sources = ('source_study_sha256', 'base_model_sha256', 'source_replay_sha256',
               'baseline_map_sha256', 'bridge_sha256')
    if any(native[k]!=public[k] for k in sources):
        raise ValueError('Local frozen reference differs from published provenance')
    bound_paths(native, {'source_study':'source_study_sha256','base_model':'base_model_sha256','bridge':'bridge_sha256'})
    formal, frozen_baselines, model, _ = load_reference(Path(native['source_study']), Path(native['bridge']),
                                                          verify_models=True)
    frozen_cases = checked_cases(formal, frozen_baselines, model)
    pilot, _, _ = load_study(pilot_lock)
    if (pilot['dataset_hash'] != formal['dataset_hash'] or
            pilot['baseline_map_sha256'] != formal['baseline_map_sha256'] or
            pilot['training_config_sha256'] != formal['training_config_sha256'] or
            pilot['reward_scheme'] != REWARD_MODE or pilot['seed'] != 42 or pilot['episodes_per_case']!=100 or
            any(controller_policy_signature(row['config']) != controller_policy_signature(frozen_cases[k]['config']) or
                row['parsfile_sha256'] != frozen_cases[k]['parsfile_sha256'] for k,row in pilot['cases'].items())):
        raise ValueError('The 600-episode budget reference does not share the frozen physical and action contract')
    old_runs = verify_training_runs(pilot_lock, pilot, [pilot_lock.parent/a for a in ALGORITHMS])
    safety_path = Path('reports/published')/PILOT_ARCHIVE/'protocol.json'
    safety_entry = next(line.split('  ',1)[0] for line in safety_path.with_name('SHA256SUMS').read_text(
        encoding='utf-8').splitlines() if line.endswith('  protocol.json'))
    if archived_sha(safety_path) != safety_entry:
        raise ValueError('Published safety protocol changed')
    safety = read_json(safety_path)
    root.mkdir(parents=True, exist_ok=False)
    write_archive_check(published, root/'history_check.json')
    budget={arm:read_json(Path(item['path'])/'manifest.json')['training_data'] for arm,item in old_runs.items()}
    protocol = dict(version=VERSION, base_commit='b35e747451271d7e244293db9c4ec09f9cd4bcda',
                    native_provenance=str(provenance), native_provenance_sha256=sha(provenance),
                    frozen_study=native['source_study'], frozen_study_sha256=native['source_study_sha256'],
                    frozen_model=str(model), frozen_model_sha256=sha(model),
                    historical_bridge=native['bridge'], historical_bridge_sha256=native['bridge_sha256'],
                    bridge=str(bridge), bridge_sha256=sha(bridge), pilot_lock=str(pilot_lock),
                    pilot_lock_sha256=sha(pilot_lock), dataset_sha256=pilot['dataset_manifest_sha256'],
                    solver_sha256=pilot['solver_sha256'], baseline_map_sha256=pilot['baseline_map_sha256'],
                    training_config_sha256=pilot['training_config_sha256'], seed=42, episodes_per_case=100,
                    reward=REWARD_MODE, milestones=[*MILESTONES,600], modes=MODES,
                    observation=dict(profile='road_preview_joint',dimension=20,executed_indices=[11,17,18,19]),
                    rates=dict(np_per_decision=2,weight_ratio=1.08,decision_s=.08,ts=.04),
                    safety=dict(ay_g=safety['ay_limit_g'],beta_deg=safety['beta_limit_deg'],
                                qp_failures=safety['qp_failures_limit'],source=str(safety_path),sha256=safety_entry),
                    original_pilot_budget={a:{k:counts[k] for k in ('collected_decisions','gradient_updates')}
                                           for a,counts in budget.items()},
                    optimizer='Original joint-horizon 600-episode pilot configuration and per-algorithm settings.',
                    experiment=dict(main=list(ALGORITHMS),ablation='TQC only, fresh A/B/C, reuse matched full D',
                                    comparison='Every 600-episode final model on the same six native cases',
                                    primary_gain=.10, other_max_regression=.02, formal_replacement_automatic=False))
    target = root/'protocol.json'
    write_json(target, protocol, exclusive=True)
    for variant,mode in MODES.items():
        folder = root/'contracts'/variant
        folder.mkdir(parents=True)
        cases={}
        for sig,row in pilot['cases'].items():
            config=snapshot_config(row['config'], folder/row['scenario_id'])
            if mode!=ABSOLUTE_EXECUTION:
                config=ini_delta(config,'rate_aware.ini',{'rl.action_execution_mode':mode})
            cases[sig]=dict(row,config=str(config),config_chain_sha256=controller_config_hashes(config))
        write_json(folder/'study_lock.json', pilot | dict(version=VERSION, variant=variant, cases=cases,
                   bridge_sha256=sha(bridge), episode_milestones=MILESTONES,
                   action_mapping_version=ACTION_VERSION if mode==ABSOLUTE_EXECUTION else mode,
                   campaign_protocol=str(target),campaign_protocol_sha256=sha(target),safety=protocol['safety']),exclusive=True)


def require_preflight(study):
    protocol=Path(study['campaign_protocol'])
    root=protocol.parent
    sealed=read_json(root/'preflight_lock.json')
    if (sealed['protocol_sha256'] != sha(protocol) or
            any(sha(root/name)!=value for name,value in sealed['evidence'].items())):
        raise ValueError('Real-CarSim action/parity preflight must be complete and unchanged before training')


class Probe:
    def __init__(self, contract):
        self.contract = contract
        self.state = rate_action_center(contract)
        self.commands = ([0.]*4, [1.,1.,-1.,1.], [.25,.8,-.8,.8], [-.25,-1.,1.,-1.],
                         [-1.,-1.,1.,-1.], [-1.,-1.,1.,-1.], [0.]*4)
        self.index = 0

    def action(self, obs):
        _, _, low, high = execute_rate_action([0.]*4, self.state, self.contract)
        center = rate_action_center(self.contract)
        spans = np.maximum(np.log(high[1:]/center[1:]),np.log(center[1:]/low[1:]))
        expected = np.r_[2*(self.state[0]-low[0])/(high[0]-low[0])-1,np.log(self.state[1:]/center[1:])/spans]
        np.testing.assert_allclose(obs[[11,17,18,19]],expected,rtol=0,atol=1e-7)
        action = np.asarray(self.commands[self.index] if self.index<len(self.commands) else [0.]*4,dtype=np.float32)
        _,self.state,_,_=execute_rate_action(action,self.state,self.contract)
        self.index+=1
        return action


def crosscheck(trace, data, contract, case):
    prior,actor,requested,executed,low,high = rate_action_audit(data,contract)
    mode=contract.get('rl.action_execution_mode',ABSOLUTE_EXECUTION)
    native=Path(trace).with_name('action_execution.csv')
    stride=int(contract['rl.decision_steps'][0])
    dt=float(contract['mpc.dt_s'][0])*stride
    increment=np.array([mode in (NP_EXECUTION,INCREMENTAL_EXECUTION),
                        *([mode in (WEIGHT_EXECUTION,INCREMENTAL_EXECUTION)]*3)])
    delta=executed-prior
    log_delta=np.log(executed/prior)
    clipped=((requested<low)|(requested>high)) & increment
    at_boundary=np.isclose(executed,low,rtol=1e-10,atol=0)|np.isclose(executed,high,rtol=1e-10,atol=0)
    columns=dict(prior=prior,actor=actor,request=requested,executed=executed,delta=delta,log_delta=log_delta,
                 delta_per_s=delta/dt,log_delta_per_s=log_delta/dt,boundary_clipped=clipped,at_boundary=at_boundary)
    count=len(actor)
    simulation=Path(trace).with_name('simulation.csv')
    start=None
    if simulation.is_file():
        with simulation.open(encoding='utf-8',newline='') as fp:
            start=float(next(csv.DictReader(fp))['X_carsim_m'])
    stations=np.r_[start,data['x_m'][stride-1::stride]][:count]
    if mode!=ABSOLUTE_EXECUTION:
        actual=table(native)
        if [r['parameter'] for r in actual]!=list(BRIDGE_NAMES)*count:
            raise ValueError(f'Invalid C++ action ledger dimensions: {native}')
        np.testing.assert_array_equal([int(row['decision']) for row in actual],np.repeat(np.arange(1,count+1),4))
        native_stations=np.array([float(row['start_x_m']) for row in actual])
        if start is None:
            stations[0]=native_stations[0]
        np.testing.assert_allclose(native_stations,np.repeat(stations.astype(float),4),rtol=0,atol=5.1e-10)
        stations[0]=native_stations[0]
        np.testing.assert_allclose([float(row['start_time_s']) for row in actual],
                                   np.repeat(np.arange(count)*dt,4),rtol=0,atol=1e-10)
        for key,value in columns.items():
            np.testing.assert_allclose([float(r[key]) for r in actual],value.ravel(),rtol=1e-11,atol=2e-10)
    return [dict(scenario_id=case['scenario_id'],decision=i+1,start_time_s=i*dt,start_x_m=stations[i],
                 parameter=name,**{k:m[i,j].item() for k,m in columns.items()},
                 absolute_gap=float(abs(requested[i,j]-executed[i,j])))
            for i in range(count) for j,name in enumerate(BRIDGE_NAMES)]


def preflight(root):
    plan=read_json(root/'protocol.json')
    locked, base, model, reference=load_reference(Path(plan['frozen_study']),Path(plan['historical_bridge']))
    old=checked_cases(locked,base,model)
    frozen=FrozenActor(model)
    rows=[]; audit=[]
    for sig,case in old.items():
        playback=run_composite(frozen,None,case,plan['bridge'],root/'preflight'/'frozen'/case['scenario_id'])
        measured,_=replay_row(playback,case,case['config'])
        parity=protection(case,measured,reference[sig,'tqc'])
        if not parity['passed']:
            raise ValueError('Release bridge changed historical CarSim playback')
        rows.append(dict(mode='frozen',**parity))
    for variant in ('full','np_only','weights_only'):
        lock,_,_=load_study(root/'contracts'/variant/'study_lock.json',bridge=plan['bridge'])
        for sig,case in lock['cases'].items():
            contract=controller_policy_signature(case['config'])
            probe=Probe(contract)
            item=case | {k:old[sig][k] for k in ('speed_kmh','road_mu','gate')}
            replay=run_composite(probe,None,item,plan['bridge'],root/'preflight'/variant/case['scenario_id'])
            measured,data=replay_row(replay,item,item['config'])
            audit.extend(dict(variant=variant,**r) for r in crosscheck(measured['trace'],data,contract,item))
            if not measured['legal']:
                raise ValueError(f'{variant} preflight failed: {case["scenario_id"]}')
            rows.append(dict(mode=variant,scenario_id=case['scenario_id'],speed_kmh=item['speed_kmh'],
                             road_mu=item['road_mu'],passed=True,trace_sha256=measured['trace_sha256']))
    frozen.require_unchanged()
    write_table(root/'preflight.csv',rows)
    write_table(root/'preflight_actions.csv',audit)
    write_json(root/'preflight_lock.json',dict(protocol_sha256=sha(root/'protocol.json'),
               evidence={k:sha(root/k) for k in ('preflight.csv','preflight_actions.csv')}),exclusive=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('init','preflight'))
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--provenance',type=Path)
    parser.add_argument('--pilot-lock',type=Path)
    parser.add_argument('--bridge',type=Path)
    args=parser.parse_args()
    if args.stage=='init':
        initialize(args.run,args.provenance,args.pilot_lock,args.bridge)
    else:
        preflight(args.run.resolve(strict=True))
