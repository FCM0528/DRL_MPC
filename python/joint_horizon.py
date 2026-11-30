"""Run and retain the measured CarSim joint-horizon experiment."""
import argparse
from itertools import product
import math
from pathlib import Path
import subprocess

import numpy as np

from baseline_calibration import STEER_ABSOLUTE
from dataset_manager import load_dataset, read_json, sha, write_json
from dual_segment import measure
from evaluate import fixed_episode, write_rows
from multi_case import load_baselines, parameter_point
from report import _trace, control_trace
from scenario import resolve_config_value, snapshot_scenario
from scenario_strong import PARAMETERS, STEERING_GATES, independent_errors, require_reproduction
from evaluate_dual import stable_legal


PRIMARY = ('peak1', 'peak2', 'mae1', 'mae2', 'peak_y_m', 'mae_y_m')
OBJECTIVES = (*PRIMARY, 'rmse_y_m')
COARSE_NP = tuple(range(20, 57, 4))
COARSE_NC = (5, 7, 9, 11, 13)
WEIGHT_SCALES = (
    (.8, 1, 1), (1.2, 1, 1), (1, .8, 1), (1, 1.2, 1), (1, 1, .8), (1, 1, 1.2),
    (.8, .8, 1.2), (.8, 1.2, .8), (1.2, .8, .8), (1.2, 1.2, 1.2),
    (.8, 1.2, 1.2), (1.2, .8, 1.2),
)


def rank(row, reference):
    ratios = [row[k] / reference[k] for k in OBJECTIVES]
    return (*sorted(ratios[:6], reverse=True), ratios[-1], row['rmse_heading_deg'],
            row['steering_rate_rms_degps'], row['candidate'])


def pareto(rows):
    legal = [row for row in rows if row['legal']]
    matrix = np.array([[row[k] for k in OBJECTIVES] for row in legal])
    return [row for row, values in zip(legal, matrix)
            if not np.any(np.all(matrix <= values, axis=1) & np.any(matrix < values, axis=1))]


def eligible_gain(row, reference):
    gains = {k: 1 - row[k] / reference[k] for k in OBJECTIVES}
    return (min(gains.values()) >= -.02 and np.mean([gains[k] for k in PRIMARY]) >= .01
            and all(gains[f'peak{i}'] + gains[f'mae{i}'] > 0 for i in (1, 2)))


def point(row):
    return (row['np'], row['nc'], row['q_y'], row['q_psi'], row['r_delta'])


def execute(controller, sim, target, cfg, bounds, values):
    np_, nc, *weights = values
    overrides = dict(zip(PARAMETERS.values(), (np_, *weights), strict=True))
    overrides['mpc.nc'] = nc
    result = fixed_episode(controller, sim, target, cfg, overrides=overrides, require_complete=False)
    trace = Path(result['trace'])
    actual_config = trace.with_name('effective_config.ini')
    if int(resolve_config_value(actual_config, 'mpc', 'nc')) != nc:
        raise ValueError('Executed Nc differs from requested Nc')
    if float(resolve_config_value(actual_config, 'mpc', 'dt_s')) != .04:
        raise ValueError('Executed sample period differs from 0.04 s')
    data = control_trace(trace)
    for name, value in zip(PARAMETERS, (np_, *weights), strict=True):
        if not np.all(data[name] == value):
            raise ValueError(f'Executed {name} differs from requested setting')
    raw = _trace(trace)
    times = raw['qp_solve_ms'][raw['is_command'] == 1]
    rate = np.rad2deg(np.diff(data['steer_rad']) / np.diff(data['time_s']))
    accel = np.diff(rate) / np.diff(data['time_s'])[1:]
    result.update(measure(data, bounds, include_mae=True),
                  trace=str(trace), trace_sha256=sha(trace),
                  steering_rate_rms_degps=float(np.sqrt(np.mean(rate**2))),
                  steering_rate_peak_degps=float(np.max(np.abs(rate))),
                  steering_acceleration_rms_degps2=float(np.sqrt(np.mean(accel**2))),
                  mpc_solve_mean_ms=float(times.mean()),
                  mpc_solve_p95_ms=float(np.percentile(times, 95)),
                  mpc_solve_p99_ms=float(np.percentile(times, 99)),
                  mpc_solve_max_ms=float(times.max()))
    require_reproduction(result, independent_errors(trace, bounds, full_metrics=True, include_mae=True),
                         (*OBJECTIVES, 'rmse_heading_deg'))
    return result


def gates(row, reference=None):
    issues = []
    if not row['terminated'] or row['distance_m'] < 120:
        issues.append('incomplete')
    if row['qp_failures']:
        issues.append('qp_nonconvergence')
    if not stable_legal(row):
        issues.append('stability_or_completion')
    if any(row[k] > limit for k, limit in STEER_ABSOLUTE.items()):
        issues.append('absolute_steering')
    # p99 provides a robust deadline check; isolated worst samples also have a limit.
    if row['mpc_solve_p99_ms'] >= 40 or row['mpc_solve_max_ms'] >= 80:
        issues.append('solve_deadline')
    if any(row[k] is None or not math.isfinite(row[k]) for k in OBJECTIVES):
        issues.append('missing_tracking_metrics')
    if reference:
        if row['rmse_heading_deg'] > 1.25 * reference['rmse_heading_deg']:
            issues.append('heading_limit')
        if any(row[k] > limit * reference[k] for k, limit in STEERING_GATES.items()):
            issues.append('relative_steering')
    return issues


def scan_case(root, plan, case, historical):
    base = historical['baselines']['strong']['config']
    identity = {k: historical[k] for k in ('scenario_id', 'physical_signature', 'speed_kmh', 'road_mu')}
    work = root / 'cases' / identity['scenario_id']
    sim = snapshot_scenario(case, work / 'source')
    limits = historical['bounds_m']
    np0, *weights = parameter_point(base)
    journal = []
    reference = None

    def run(values, stage, cfg=base):
        assert 5 <= values[1] <= 13 and 20 <= values[0] <= 56 and values[1] <= values[0]
        candidate = len(journal) + 1
        target = work / f'{candidate:04d}'
        row = dict(identity, candidate=candidate, stage=stage, np=values[0], nc=values[1],
                   q_y=values[2], q_psi=values[3], r_delta=values[4], dt_s=.04)
        try:
            row.update(execute(plan['controller'], sim, target, cfg, limits, values))
            issues = gates(row, reference if stage in ('coarse', 'local', 'weights') else None)
        except (ValueError, RuntimeError, OSError, ZeroDivisionError) as error:
            issues = [f'{type(error).__name__}: {error}']
        row.update(legal=not issues, failure_reason='; '.join(issues))
        journal.append(row)
        write_rows(work / 'candidates.csv', journal)
        return row

    reference = run((np0, 13, *weights), 'historical_strong')
    if not reference['legal']:
        raise RuntimeError(f'Historical Strong replay failed gates. See {work}')
    require_reproduction(reference, historical['baselines']['strong']['metrics'], OBJECTIVES)
    coarse = [run((np_, nc, *weights), 'coarse') for np_, nc in product(COARSE_NP, COARSE_NC)]
    frontier = pareto(coarse)
    seen = {point(row) for row in coarse}
    anchors = []
    for nc in COARSE_NC:
        group = [row for row in frontier if row['nc'] == nc]
        group = group or [row for row in coarse if row['legal'] and row['nc'] == nc]
        if group:
            anchors.append(min(group, key=lambda row: rank(row, reference)))
    local = []
    for anchor in anchors:
        for np_, nc in product(range(anchor['np']-2, anchor['np']+3), range(anchor['nc']-1, anchor['nc']+2)):
            values = (np_, nc, *weights)
            if 20 <= np_ <= 56 and 5 <= nc <= 13 and values not in seen:
                seen.add(values)
                local.append(run(values, 'local'))
    fixed_weights = [reference, *coarse, *local]
    weight_rows = []
    for family in ([row for row in fixed_weights if row['legal'] and row['nc'] == 13],
                   [row for row in fixed_weights if row['legal'] and row['nc'] != 13]):
        heads = sorted(family, key=lambda row: rank(row, reference))
        for anchor in list({point(row): row for row in reversed(heads)}.values())[-2:]:
            for scales in WEIGHT_SCALES:
                values = (*point(anchor)[:2], *(round(w*s) for w,s in zip(weights, scales, strict=True)))
                if values not in seen:
                    seen.add(values)
                    weight_rows.append(run(values, 'weights'))
    joint = [*fixed_weights, *weight_rows]
    choices = [row for row in joint if row['legal'] and eligible_gain(row, reference)]
    recommendation = min(choices, key=lambda row: rank(row, reference), default=reference)
    benchmark = min((row for row in choices if row['nc'] == 13),
                    key=lambda row: rank(row, reference), default=reference)
    print(f"{identity['scenario_id']} Np={recommendation['np']} Nc={recommendation['nc']} "
          f"({len(coarse)} coarse, {len(local)} local, {len(weight_rows)} weights)", flush=True)
    return dict(identity=identity, historical=historical, bounds=limits, candidates=journal,
                frontier=pareto(joint), reference=reference, recommendation=recommendation,
                benchmark=benchmark, run=run, sim=sim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('reference', 'controller', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    source = read_json(args.reference)
    dataset, sets = load_dataset(source['dataset_manifest'])
    old = load_baselines(source['baseline_case_map'], dataset)
    controller = args.controller.resolve(strict=True)
    if sha(controller) != source['controller_sha256']:
        raise ValueError('Use the verified historical fixed controller binary')
    solvers = {resolve_config_value(c['baselines']['strong']['config'], 'carsim', 'solver_dll')
               for c in old['cases'].values()}
    solver, = solvers
    if sha(solver) != source['solver_sha256']:
        raise ValueError('Historical CarSim Solver binary differs')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(version='all6_joint_horizon_v1', controller=str(controller), controller_sha256=sha(controller),
                solver_sha256=sha(solver), historical_study_sha256=sha(args.reference),
                source_git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                baseline_map_sha256=sha(source['baseline_case_map']), coarse_np=COARSE_NP, coarse_nc=COARSE_NC,
                ts_s=.04, decision_s=.08, coarse_budget_per_case=50, local_budget_per_case=75,
                local_rule='Per Nc choose best ranked legal Pareto point or best legal point. Scan Np +/-2 and Nc +/-1 at unit step.',
                weights_budget_per_case=48, weight_scales=WEIGHT_SCALES,
                weight_rule='Two top distinct horizons each for Nc=13 and Nc<13, with the same 12 weight perturbations.',
                objectives=OBJECTIVES, acceptance='Mean primary gain >=1%, no objective worse by >2%, positive combined Peak and MAE gain in each segment.',
                ranking='Ascending worst-first ratios of six primary errors, then RMSE, heading, steering RMS and candidate ID.',
                heading_ratio=1.25, solve_p99_limit_ms=40, solve_max_limit_ms=80,
                ay_limit_g=.85, beta_limit_deg=5, qp_failures_limit=0,
                relative_steering=STEERING_GATES, absolute_steering=STEER_ABSOLUTE)
    write_json(root / 'protocol.json', plan, exclusive=True)
    cases = []
    for case in sorted(sets['train'], key=lambda c: (c['target_speed_kmh'], c['scenario_id'])):
        cases.append(scan_case(root, plan, case, old['cases'][case['experiment_signature']]))
        all_rows = [row for item in cases for row in item['candidates']]
        write_rows(root / 'np_nc_joint_sweep.csv', [r for r in all_rows if r['stage'] in ('coarse', 'historical_strong')])
        write_rows(root / 'np_nc_local_search.csv', [r for r in all_rows if r['stage'] in ('local', 'weights')])
        write_rows(root / 'np_nc_pareto_candidates.csv', [r for item in cases for r in item['frontier']])
        write_json(root / 'strong_diagnostics.json', [{k: c[k] for k in
                   ('identity', 'bounds', 'reference', 'recommendation', 'benchmark')} for c in cases])


if __name__ == '__main__':
    main()
