"""Replay the frozen and final residual policies on native Browser exports."""
import argparse
from pathlib import Path

import numpy as np

from condition_aware_evaluate import LATERAL, verified_runs
from condition_aware_experiment import restore, run_composite
from condition_aware_tqc import ACTION_NAMES, ConditionAwareResidualTQC, FrozenActor, condition_gate
from dataset_manager import physical_fields, read_json, sha, write_json
from development_validation import nearest_anchor, reward_deltas, verify_adaptation
from dual_segment import measure
from fast_adaptation import replay_row
from multi_case import ROLES, ini_delta, parameter_point
from publish_report import table, write_table
from report import control_trace
from scenario import snapshot_config, snapshot_scenario
from scenario_sets import describe_case
from scenario_strong import collect, independent_errors, require_reproduction


DEVELOPMENT_CASES = {'case_625_mu08': (62.5, .8), 'case_775_mu08': (77.5, .8), 'case_70_mu07': (70., .7)}
METRICS = (*LATERAL, 'rmse_heading_deg', 'steering_rate_rms_degps', 'peak_measured_ay_mps2',
           'peak_measured_beta_deg', 'distance_m', 'qp_failures', 'legal', 'trace', 'trace_sha256')


def calibrate(root, controller):
    _, lock, baselines, _, _, training_cases = restore(root)
    if sha(controller) != lock['controller_sha256']:
        raise ValueError('Expected the locked release controller for fixed MPC calibration')
    contract = ('vehicle_sha256', 'io_sha256', 'reference_numeric_sha256')
    reference = describe_case(next(iter(training_cases.values()))['simfile'])
    cases = {}
    for label, (speed, mu) in DEVELOPMENT_CASES.items():
        source = root/'browser_native'/label
        if not source.is_dir():
            continue
        native = describe_case(source/'simfile.sim', parsfile_override=source/'Run_all.par')
        physical = physical_fields(native)
        sig = native['experiment_signature']
        if ((physical['target_speed_kmh'], physical['road_friction']) != (speed, mu) or
                (physical['start_station_m'], physical['end_station_m']) != (0., 120.) or
                not physical['reference_valid'] or sig in training_cases or
                any(reference[k] != native[k] for k in contract)):
            raise ValueError(f'{label}: incompatible or non-independent CarSim Browser export')
        cases[label] = dict(speed_kmh=speed, road_mu=mu, gate=condition_gate(speed, mu),
                            physical_signature=sig, source={k: native[k] for k in
                            ('parsfile', 'parsfile_sha256', 'simfile', 'simfile_sha256', *contract)},
                            anchor=nearest_anchor(baselines['cases'], speed, mu), native=native)
    if not cases:
        raise ValueError('No native development cases were exported')
    out = root/'independent'
    out.mkdir(exist_ok=False)
    rows = []
    for label, case in cases.items():
        dest = out/label
        sim = snapshot_scenario(case.pop('native'), dest/'source')
        anchor = case['anchor']
        bounds = training_cases[anchor]['bounds_m']
        case.update(scenario_id=label, simfile=str(sim), simfile_sha256=sha(sim), bounds_m=bounds, baselines={})
        for role in ROLES:
            config = snapshot_config(baselines['cases'][anchor]['baselines'][role]['config'], dest/'configs'/role)
            metrics = collect(controller, sim, dest/role, config, bounds, parameter_point(config), 120.)
            metrics.update(measure(control_trace(metrics['trace']), bounds, include_mae=True))
            independent = independent_errors(Path(metrics['trace']), bounds, full_metrics=True, include_mae=True)
            require_reproduction(metrics, independent, tuple(k for k, v in independent.items() if v is not None))
            case['baselines'][role] = dict(metrics=metrics, trace=metrics['trace'])
            rows.append(dict(scenario_id=label, speed_kmh=case['speed_kmh'], road_mu=case['road_mu'],
                             controller=role, **{k: metrics[k] for k in METRICS}))
        case['fixed_legal'] = all(f['metrics']['legal'] for f in case['baselines'].values())
        base = snapshot_config(training_cases[anchor]['config'], dest/'configs'/'policy')
        config = ini_delta(base, 'development_neutral.ini', reward_deltas(base, case))
        verify_adaptation(base, config, case)
        case.update(config=str(config), config_sha256=sha(config))
        write_table(out/'fixed_metrics.csv', rows)
    write_json(out/'calibration.json', dict(cases=cases, all_fixed_legal=all(r['legal'] for r in rows),
               source_protocol_sha256=sha(root/'protocol.json'), controller_sha256=sha(controller),
               anchor_rule='Nearest frozen speed/friction. Copy fixed parameters and update only the policy reward reference from native Neutral.',
               fixed_metrics_sha256=sha(out/'fixed_metrics.csv')), exclusive=True)


def evaluate(root):
    plan, _, _, model, _, _ = restore(root)
    out = root/'independent'
    calibration = read_json(out/'calibration.json')
    if (calibration['source_protocol_sha256'] != sha(root/'protocol.json') or
            calibration['fixed_metrics_sha256'] != sha(out/'fixed_metrics.csv')):
        raise ValueError('Independent fixed MPC calibration changed')
    folder, run = verified_runs(root, plan['seed'], plan)['C']
    residual = ConditionAwareResidualTQC.load(folder/'final_model.zip', device='cpu')
    base = FrozenActor(model)
    rows = []
    transitions = []
    blocked = []
    for label, case in calibration['cases'].items():
        if not case['fixed_legal']:
            blocked.append(label)
            continue
        for artifact in ('simfile', 'config'):
            if sha(case[artifact]) != case[artifact+'_sha256']:
                raise ValueError(f'Changed {label} {artifact}')
        baseline, data = {}, {}
        for arm, policy in (('A', None), ('C', residual)):
            dest = out/label/arm
            raw = run_composite(base, policy, case, plan['bridge'], dest)
            metrics, data[arm] = replay_row(raw, case, case['config'])
            components = dest/'action_components.csv'
            samples = table(components)
            row_gate = case['gate'] if arm == 'C' else 0.
            np.testing.assert_array_equal([float(r['gate']) for r in samples], np.full(len(samples), row_gate))
            for key in ACTION_NAMES:
                np.testing.assert_array_equal([float(r['final_'+key]) for r in samples], data[arm]['action_'+key+'_normalized'][::2])
            baseline[arm] = metrics
            rows.append(dict(scenario_id=label, speed_kmh=case['speed_kmh'], road_mu=case['road_mu'],
                             gate=row_gate, controller=arm, components=str(components), components_sha256=sha(components),
                             **{k: metrics[k] for k in METRICS}))
        if case['gate'] == 0:
            for key in ('time_s', 'x_m', 'y_m', 'ey_m', 'epsi_rad', 'actual_steer_rad', 'vx_mps', *ACTION_NAMES,
                        *(f'action_{k}_normalized' for k in ACTION_NAMES)):
                np.testing.assert_array_equal(data['A'][key], data['C'][key])
        transitions.append(dict(scenario_id=label, speed_kmh=case['speed_kmh'], road_mu=case['road_mu'],
            gate=case['gate'], zero_gate_parity=True if case['gate'] == 0 else None,
            both_legal=all(m['legal'] for m in baseline.values()), **{
                key+'_gain_pct': 100*(1-baseline['C'][key]/baseline['A'][key])
                for key in LATERAL if baseline['A'][key] and baseline['C'][key] is not None}))
    base.require_unchanged()
    if not rows:
        raise ValueError('Every native development case failed the fixed MPC safety gate')
    write_table(out/'policy_metrics.csv', rows)
    write_table(out/'transitions.csv', transitions)
    missing = sorted(DEVELOPMENT_CASES.keys()-calibration['cases'].keys())
    write_json(root/'independent_validation.json', dict(completed=not missing and not blocked,
               cases=transitions, missing_cases=missing, safety_blocked_cases=blocked,
               all_policies_legal=all(row['legal'] for row in rows),
               scope='Three calibrated Browser-native development points excluded from training and model selection.',
               frozen_model_sha256=sha(model), residual_model_sha256=run['final_model_sha256'],
               evidence_sha256={name: sha(out/name) for name in ('calibration.json', 'fixed_metrics.csv',
                                                               'policy_metrics.csv', 'transitions.csv')}), exclusive=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--calibrate', type=Path, help='Locked C++ MPC controller executable')
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    if args.calibrate:
        calibrate(root, args.calibrate.resolve(strict=True))
    else:
        evaluate(root)
