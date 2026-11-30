"""Calibrate, certify and bind the six joint-horizon controller configurations."""
import argparse
import math
from itertools import product
from pathlib import Path

import numpy as np

from baseline_calibration import LIMITS, MIN_SEPARATION, PREFERRED, calibration_status, soft_rank
from dataset_manager import load_dataset, read_json, sha, write_json
from evaluate import write_rows
from joint_horizon import OBJECTIVES, PRIMARY, eligible_gain, execute, gates, point
from multi_case import ROLES, ini_delta, load_baselines, parameter_point
from report import control_trace
from scenario import snapshot_config, resolve_config_value
from scenario_strong import PARAMETERS, require_reproduction
from train import controller_config_hashes


BASELINE_VERSION = 'all6_static_joint_horizon_v1'
SOFT_SCALES = (.75, .90, 1.1, 1.3)


def soft_search(role, strong, neutral, historical, horizons, run):
    anchor = parameter_point(historical['baselines'][role]['config'])
    chosen = [strong, neutral] if neutral else [strong]
    blocked = {point(row) for row in chosen}
    seed_np = sorted(horizons, key=lambda np_: (abs(np_-anchor[0]), np_))[:3]
    nearest = seed_np[0]
    weights = anchor[1:]
    queue = [(np_, strong['nc'], *weights) for np_ in seed_np]
    for coord, scale in product(range(3), SOFT_SCALES):
        perturb = list(weights)
        perturb[coord] = max(1, round(perturb[coord] * scale))
        queue.append((nearest, strong['nc'], *perturb))
    for t in (.15, .30, .45, .60, -.15, -.30, -.45, -.60):
        blended = [max(1, round(a * (b/a)**t))
                   for a,b in zip(weights, point(strong)[2:], strict=True)]
        queue.extend((np_, strong['nc'], *blended) for np_ in seed_np)
    rows = []

    def evaluate(values):
        if values in blocked:
            return
        blocked.add(values)
        row = run(role, values)
        if row['legal']:
            row.update(calibration_status(role, row, strong, neutral))
        else:
            row.update(target_met=False)
        rows.append(row)

    low, high = PREFERRED[role]
    for values in queue:
        evaluate(values)
        if rows and rows[-1]['target_met'] and low <= rows[-1]['lateral_gap_percent'] <= high:
            break
    near = sorted((row for row in rows if row.get('eligible')), key=lambda row: soft_rank(row,role))[:3]
    if any(row['target_met'] for row in near):
        near = near[:1]
    for center in near:
        np_, nc, *center_weights = point(center)
        for i, factor in product(range(3), (.95,1.05)):
            perturbed = center_weights.copy()
            perturbed[i] = max(1, round(perturbed[i] * factor))
            evaluate((np_, nc, *perturbed))
    passed = [row for row in rows if row['target_met']]
    return min(passed, key=lambda row: soft_rank(row, role), default=None), rows


def safe_run(controller, sim, destination, config, bounds, role, values, index):
    row = dict(controller=role, candidate=index, np=values[0], nc=values[1], q_y=values[2],
               q_psi=values[3], r_delta=values[4], dt_s=.04)
    try:
        row.update(execute(controller, sim, destination, config, bounds, values))
        issues = gates(row)
    except (ValueError, RuntimeError, OSError, ZeroDivisionError) as exc:
        issues = [f'{type(exc).__name__}: {exc}']
    row.update(legal=not issues, failure_reason='; '.join(issues))
    return row


def horizon_limits(rows, strong, historical):
    """Find measured legal fixed-weight horizons near the tracking tradeoff."""
    near = {int(row['np']) for row in rows if row['legal'] == 'True'
            and int(row['nc']) == strong['nc'] and row['stage'] in ('coarse','local')
            and all(float(row[k]) <= 1.15 * historical[k] for k in PRIMARY)}
    near.add(strong['np'])
    return (min(near), max(near))


def freeze(root, reference_path, controller):
    import csv

    root, controller = root.resolve(), controller.resolve()
    protocol = read_json(root / 'protocol.json')
    reference = read_json(reference_path)
    if sha(reference_path) != protocol['historical_study_sha256'] or sha(controller) != protocol['controller_sha256']:
        raise ValueError('Historical study or controller differs from the sweep protocol')
    dataset, _ = load_dataset(reference['dataset_manifest'])
    previous = load_baselines(reference['baseline_case_map'], dataset)
    diagnostics = read_json(root / 'strong_diagnostics.json')
    if len(diagnostics) != 6:
        raise ValueError('Wait for all six joint sweeps before freezing Strong')
    folder = root / 'baselines'
    folder.mkdir(exist_ok=False)
    design = dict(version=BASELINE_VERSION, parent_protocol_sha256=sha(root/'protocol.json'),
                  diagnostics_sha256=sha(root/'strong_diagnostics.json'), gap_targets_pct=LIMITS,
                  minimum_gap_pct=MIN_SEPARATION, soft_max_candidates=57, soft_scales=SOFT_SCALES,
                  soft_rule='Historical weight anchors, coordinate perturbations, then geometric blends toward/away '
                  'from Strong. Stop coarse when a preferred gap is reached. Refine up to three points.',
                  strong_rule='Joint candidate must meet the same gain gate versus historical and tuned Nc=13 to switch Nc.',
                  range_rule='Span measured legal same-Nc horizons with all six primary errors within 15% of historical Strong. '
                  'Fill singleton span from measured legal horizons. Preserve two Np steps of Weak headroom.',
                  failure_rule='Retain the complete historical triple if a new triple cannot be certified. '
                  'Keep all failed calibration rows and do not weaken tuned Strong to make a new triple pass.')
    write_json(folder/'protocol.json', design, exclusive=True)
    frozen = {}
    for d in diagnostics:
        ident = d['identity']
        case = ident['scenario_id']
        sig = ident['physical_signature']
        history = previous['cases'][sig]
        sim = root/'cases'/case/'source'/'simfile.sim'
        selected = d['recommendation']
        if selected['nc'] != 13 and not eligible_gain(selected, d['benchmark']):
            selected = d['benchmark']
        with (root/'cases'/case/'candidates.csv').open(encoding='utf-8', newline='') as fp:
            candidates = list(csv.DictReader(fp))
        low, high = horizon_limits(candidates, selected, d['reference'])
        if high-low < 4:
            measured = [int(r['np']) for r in candidates if r['legal']=='True' and int(r['nc'])==selected['nc']]
            low,high=min(measured),max(measured)
        frozen[sig] = dict(identity=ident, historical=history, sim=str(sim), bounds=d['bounds'],
                           strong=selected, historical_strong=d['reference'], low=low, high=high)
    write_json(folder/'strong_stage.json', frozen, exclusive=True)

    calibration = {sig: {'strong': item['strong']} for sig,item in frozen.items()}
    for role in ('neutral','weak'):
        rows = []
        for sig, item in frozen.items():
            history = item['historical']
            work = folder / item['identity']['scenario_id'] / role
            work.mkdir(parents=True, exist_ok=False)
            selected = calibration[sig]
            strong = selected['strong']
            neutral = selected.get('neutral')
            if point(strong) == point(item['historical_strong']) or (role == 'weak' and neutral is None):
                continue
            cfg = history['baselines']['strong']['config']
            offset = 2 if role=='weak' else 0
            horizons = range(item['low']+offset,item['high']+1-offset)
            if not horizons:
                continue
            count = 0

            def run(label, values):
                nonlocal count
                count += 1
                return safe_run(controller, item['sim'], work/f'{count:03d}', cfg, item['bounds'], label, values, count)

            winner, trials = soft_search(role, strong, neutral, history, horizons, run)
            rows.extend(dict(item['identity'], **row) for row in trials)
            if trials:
                write_rows(work/'candidates.csv', trials)
            if winner:
                selected[role] = winner
            print(f'{role} {item["identity"]["scenario_id"]}: {len(trials)} runs, passed={bool(winner)}',flush=True)
        if rows:
            write_rows(folder/f'{role}_candidates.csv', rows)
        write_json(folder/f'{role}_stage.json', calibration, exclusive=True)

    cases, metrics, configs = {}, [], []
    for sig, item in frozen.items():
        history = item['historical']
        selected = calibration[sig]
        adopt = set(selected) == set(ROLES)
        unchanged = point(selected['strong']) == point(item['historical_strong'])
        label = 'accepted_joint' if adopt else 'retained_historical'
        reason = ('joint Strong and calibrated Neutral/Weak passed' if adopt else
                  'no qualifying Strong gain' if unchanged else 'new Neutral/Weak calibration did not pass')
        ident = item['identity']
        case_folder = folder / ident['scenario_id'] / 'acceptance'
        low, high = (item['low'], item['high']) if adopt else (28,44)
        accepted = {}
        for index, role in enumerate(ROLES,1):
            old = history['baselines'][role]
            source = selected[role] if adopt else old['metrics']
            values = point(source) if adopt else (parameter_point(old['config'])[0], 13, *parameter_point(old['config'])[1:])
            base = snapshot_config(old['config'],case_folder/role/'config')
            changes = dict(zip(PARAMETERS.values(), (values[0],*values[2:]), strict=True))
            cfg = ini_delta(base,'joint_fixed.ini',changes | {'mpc.nc':values[1]})
            row = safe_run(controller,item['sim'],case_folder/role/'replay',cfg,item['bounds'],role,values,index)
            if not row['legal']:
                raise RuntimeError(f'Acceptance replay failed: {ident["scenario_id"]} {role} {row["failure_reason"]}')
            require_reproduction(row,source,OBJECTIVES)
            gap = dict(target_met=True, lateral_gap_percent=0., separation_percent=None)
            if role != 'strong':
                gap = calibration_status(role,row,accepted['strong']['metrics'],accepted.get('neutral',{}).get('metrics'))
                if not gap['target_met']:
                    raise RuntimeError(f'Acceptance gap failed: {ident["scenario_id"]} {role}')
            row.update(gap)
            accepted[role] = dict(config=str(cfg),config_chain_sha256=controller_config_hashes(cfg),
                                  metrics=row,selection=gap,trace=row['trace'],trace_sha256=row['trace_sha256'])
            metrics.append(dict(ident,**row,selection=label))
        strong = accepted['strong']['metrics']
        weak = accepted['weak']['metrics']
        np_, nc = strong['np'],strong['nc']
        assert low<weak['np']<high and all(low<=r['metrics']['np']<=high and r['metrics']['nc']==nc
                                           for r in accepted.values())
        speed = ident['speed_kmh']/3.6
        decision_steps = math.ceil((high-low)/2)
        configs.append(dict(ident,nc=nc,np_min=low,np_max=high,strong_np=np_,weak_np=weak['np'],
                       prediction_time_s=np_*.04,control_time_s=nc*.04,prediction_distance_m=speed*np_*.04,
                       control_distance_m=speed*nc*.04, np_span_decisions=decision_steps,
                       np_span_distance_m=decision_steps*.08*speed,decision_period_s=.08,
                       selection=label,reason=reason))
        cases[sig] = history | dict(simfile=item['sim'], baselines=accepted,
                                    horizon={k:configs[-1][k] for k in ('nc','np_min','np_max','selection','reason')})
    for name, rows in (('scenario_horizon_config.csv',configs),('baseline_metrics.csv',metrics),
                       ('baseline_parameters.csv',[{k:r[k] for k in ('scenario_id','physical_signature',
                        'speed_kmh','road_mu','controller','np','nc','q_y','q_psi','r_delta',
                        'dt_s','selection','lateral_gap_percent','separation_percent')} for r in metrics])):
        write_rows(root/name,rows)
    evidence = ('protocol.json','strong_stage.json','neutral_stage.json','weak_stage.json')
    mapping = dict(version=BASELINE_VERSION,dataset_hash=dataset['dataset_hash'],cases=cases,
                   solver_sha256=protocol['solver_sha256'],stage_sha256={name:sha(folder/name) for name in evidence},
                   table_sha256={name:sha(root/name) for name in ('scenario_horizon_config.csv',
                                 'baseline_metrics.csv','baseline_parameters.csv')})
    path = root/'baseline_case_map.json'
    write_json(path,mapping,exclusive=True)
    return path


def verify_case_map(path, value):
    root = path.parent
    if any(sha(root/'baselines'/name)!=digest for name,digest in value['stage_sha256'].items()) or any(
           sha(root/name)!=digest for name,digest in value['table_sha256'].items()):
        raise ValueError('Joint horizon baseline evidence changed')
    for case in value['cases'].values():
        h = case['horizon']
        for role, item in case['baselines'].items():
            cfg = item['config']
            np_ = parameter_point(cfg)[0]
            if (not 5<=h['nc']<=13 or not 20<=h['np_min']<=np_<=h['np_max']<=56
                    or (role=='weak' and not h['np_min']<np_<h['np_max'])
                    or int(resolve_config_value(cfg,'mpc','nc'))!=h['nc']
                    or float(resolve_config_value(cfg,'mpc','dt_s'))!=.04
                    or item['metrics']['nc']!=h['nc'] or not item['metrics']['target_met']):
                raise ValueError('Uncertified joint horizon baseline')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output','reference','controller'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    freeze(args.output,args.reference,args.controller)
