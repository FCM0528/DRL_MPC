"""Freeze real development cases before replaying shared all-six policy checkpoints."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import re

import numpy as np

from dataset_manager import DEVELOPMENT_VERSION, load_dataset, read_json, sha, write_json
from dual_segment import measure
from evaluate import write_rows
from fast_adaptation import ALGORITHMS, replay_row
from multi_case import CURVE_BOUNDS, ROLES, ini_delta, load_study, parameter_point, verify_training_runs
from parity import check_neutral_parity
from phase_reward import cumulative_wave_errors
from report import control_trace
from scenario import controller_policy_signature, snapshot_config, snapshot_scenario
from scenario_sets import describe_case
from scenario_strong import collect, independent_errors, require_reproduction
from train import controller_config_hashes


SCHEME = 'all6_retrospective_dev_v1'
PRIMARY = ('peak1', 'mae1', 'peak2', 'mae2', 'peak_y_m', 'mae_y_m')
WAVES = PRIMARY[:4]
ORDER = 'Complete and safe on every case; minimize worst normalized wave Peak/MAE, mean six normalized primary metrics, mean heading RMSE, mean steering-rate RMS, milestone'


def development_sources(manifest, study):
    locked, train, baseline = load_study(study)
    full, sets = load_dataset(manifest, verify_test_payload=False)
    if (full['dataset_version'] != DEVELOPMENT_VERSION or full['parent_dataset_hash'] != train['dataset_hash']
            or full['parent_manifest_sha256'] != sha(locked['dataset_manifest'])
            or full['train_scenarios'] != train['train_scenarios']
            or any(full['scenarios'][key] != train['scenarios'][key] for key in train['train_scenarios'])
            or len(sets['validation']) != 3 or sets['test']):
        raise ValueError('Development manifest must extend the exact locked six training cases with three independent cases')
    return locked, full, sets['validation'], baseline


def nearest_anchor(baselines, speed, friction):
    def key(signature):
        row = baselines[signature]
        distance = ((speed-row['speed_kmh'])/10.)**2 + ((friction-row['road_mu'])/.1)**2
        return round(distance, 12), row['road_mu'], -row['speed_kmh'], signature
    return min(baselines, key=key)


def freeze_calibration(manifest, study, controller, output):
    manifest, study, controller = map(lambda x: Path(x).resolve(strict=True), (manifest, study, controller))
    locked, full, native_cases, baseline = development_sources(manifest, study)
    if sha(controller) != locked['controller_sha256']:
        raise ValueError('Use the controller certified by the baseline study')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(scheme=SCHEME, study=str(study), study_sha256=sha(study), dataset=str(manifest),
        dataset_sha256=sha(manifest), dataset_hash=full['dataset_hash'], controller=str(controller),
        controller_sha256=sha(controller), calibration_rule='Nearest frozen speed/friction anchor; no policy or parameter search',
        split='validation', replay_buffer_interactions=False, cases={})
    for case in native_cases:
        ident = case['scenario_id']
        frozen = full['scenarios'][ident]
        anchor = nearest_anchor(baseline['cases'], frozen['target_speed_kmh'], frozen['road_friction'])
        plan['cases'][case['experiment_signature']] = dict(
            scenario_id=ident, speed_kmh=frozen['target_speed_kmh'], friction=frozen['road_friction'],
            anchor=anchor, parsfile_sha256=case['parsfile_sha256'], native_simfile_sha256=case['simfile_sha256'])
    write_json(output/'calibration_plan.json', plan, exclusive=True)
    rows = []
    for case in native_cases:
        item = plan['cases'][case['experiment_signature']]
        folder = output/item['scenario_id']
        sim = snapshot_scenario(case, folder/'source')
        item.update(simfile=str(sim), simfile_sha256=sha(sim), bounds_m=list(CURVE_BOUNDS), baselines={})
        for role in ROLES:
            source = baseline['cases'][item['anchor']]['baselines'][role]
            config = snapshot_config(source['config'], folder/'configs'/role)
            metrics = collect(controller, sim, folder/role, config, CURVE_BOUNDS, parameter_point(config), 120.)
            data = control_trace(metrics['trace'])
            metrics.update(measure(data, CURVE_BOUNDS, include_mae=True))
            expected = independent_errors(Path(metrics['trace']), CURVE_BOUNDS, full_metrics=True, include_mae=True)
            require_reproduction(metrics, expected, tuple(k for k,v in expected.items() if v is not None))
            item['baselines'][role] = dict(config=str(config), config_chain_sha256=controller_config_hashes(config),
                metrics=metrics, trace=metrics['trace'], trace_sha256=metrics['trace_sha256'])
            rows.append(dict(scenario_id=item['scenario_id'], role=role, speed_kmh=item['speed_kmh'],
                road_mu=item['friction'], anchor=item['anchor'], **metrics))
            write_rows(output/'calibration_metrics.csv', rows)
    if any(not row['legal'] for row in rows):
        raise ValueError('Native development calibration failed safety; preserve the evidence and do not evaluate policies')
    lock = output/'calibration_lock.json'
    write_json(lock, plan | dict(plan_sha256=sha(output/'calibration_plan.json'),
                               metrics_sha256=sha(output/'calibration_metrics.csv')), exclusive=True)
    return lock


def load_calibration(path):
    path = Path(path).resolve(strict=True)
    lock = read_json(path)
    if (lock['scheme'] != SCHEME or lock['split'] != 'validation' or lock['replay_buffer_interactions']
            or sha(lock['study']) != lock['study_sha256'] or sha(lock['dataset']) != lock['dataset_sha256']
            or sha(lock['controller']) != lock['controller_sha256']
            or sha(path.with_name('calibration_plan.json')) != lock['plan_sha256']
            or sha(path.with_name('calibration_metrics.csv')) != lock['metrics_sha256']):
        raise ValueError('Development calibration identity changed')
    _, full, natives, _ = development_sources(lock['dataset'], lock['study'])
    if (full['dataset_hash'] != lock['dataset_hash']
            or {case['experiment_signature'] for case in natives} != set(lock['cases'])):
        raise ValueError('Calibration does not match the accepted development manifest')
    for signature, item in lock['cases'].items():
        frozen = describe_case(item['simfile'])
        if (frozen['experiment_signature'] != signature or frozen['simfile_sha256'] != item['simfile_sha256']
                or frozen['parsfile_sha256'] != item['parsfile_sha256'] or tuple(item['bounds_m']) != CURVE_BOUNDS
                or set(item['baselines']) != set(ROLES)):
            raise ValueError('Changed native development case')
        for fixed in item['baselines'].values():
            if (not fixed['metrics']['legal'] or sha(fixed['trace']) != fixed['trace_sha256']
                    or controller_config_hashes(fixed['config']) != fixed['config_chain_sha256']):
                raise ValueError('Changed calibration config or real fixed baseline trace')
    return lock


def reward_deltas(source, case):
    metrics = case['baselines']['neutral']['metrics']
    mode = controller_policy_signature(source)['rl_reward.mode']
    kinds = ('peak', 'rmse') if mode == 'joint_tracking_wave_balance_v2' else ('peak', 'rmse', 'mae')
    if mode not in ('joint_tracking_wave_balance_v2', 'joint_tracking_wave_balance_v3', 'joint_tracking_wave_balance_v4'):
        raise ValueError('Unexpected wave reward version for development replay')
    deltas = {f'rl_reward.wave_{kind}_{i}_m': metrics[f'{kind}{i}'] for kind in kinds for i in (1,2)}
    if mode.endswith('_v4'):
        native = control_trace(case['baselines']['neutral']['trace'])
        native['previous_x_m'] = np.r_[native['x_m'][0], native['x_m'][:-1]]
        refs = [[metrics[f'{kind}{i}'] for i in (1,2)] for kind in ('mae','rmse','peak')]
        linear, squared, _ = cumulative_wave_errors(native, case['bounds_m'], refs)
        for kind, values in (('mae', linear.sum(axis=0)), ('rmse', np.sqrt(squared.sum(axis=0)))):
            deltas.update({f'rl_reward.wave_constraint_{kind}_scale_{i}': float(v) for i,v in enumerate(values,1)})
    return deltas


def verify_adaptation(anchor, derived, case):
    original = controller_policy_signature(anchor)
    expected = original | {k: (float(v),) for k,v in reward_deltas(anchor,case).items()}
    if controller_policy_signature(derived) != expected:
        raise ValueError('Development replay must retain the exact observation, mapping, reward version and execution settings')


def prepare_evaluation(calibration, cohorts, output, *, periodic=()):
    from targeted_tracking import checkpoint_at

    calibration = Path(calibration).resolve(strict=True)
    frozen = load_calibration(calibration)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if len({name for name,_,_ in cohorts}) != len(cohorts) or not set(periodic) <= {name for name,_,_ in cohorts}:
        raise ValueError('Duplicate or unknown cohort label')
    candidates = []
    cases = {}
    for label, study, bridge in cohorts:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}', label):
            raise ValueError('Invalid cohort label')
        study, bridge = map(lambda x: Path(x).resolve(strict=True), (study, bridge))
        lock, train, _ = load_study(study, bridge=bridge)
        full,_ = load_dataset(frozen['dataset'], verify_test_payload=False)
        if (train['dataset_hash'] != full['parent_dataset_hash'] or sha(lock['dataset_manifest']) != full['parent_manifest_sha256']
                or set(lock['cases'])&set(frozen['cases'])):
            raise ValueError('Cohort training and development cases do not match the sealed split')
        runs = verify_training_runs(study, lock, [study.parent/a for a in ALGORITHMS])
        budget = 6*lock['episodes_per_case']
        if label in periodic and budget != 3000:
            raise ValueError('Periodic long-study milestones require an exact 3000-episode budget')
        milestones = ((600,1200,1800,2400,3000) if label in periodic else
                      (600,1800,3000) if budget == 3000 else (100,300,600) if budget == 600 else ())
        if not milestones:
            raise ValueError('Supported checkpoint schedules cover the 600- or 3000-episode experiments')
        for mark in milestones:
            snapshots = {algo: checkpoint_at(study.parent/algo, runs[algo], mark, budget) for algo in ALGORITHMS}
            if (any(row['completed_at_checkpoint'] != mark for row in snapshots.values())
                    and len({(row['decision'], row['target_decision']) for row in snapshots.values()}) != 1):
                raise ValueError('The historical fallback checkpoint budget differs across algorithms')
            for algo, row in snapshots.items():
                candidates.append(dict(cohort=label, algorithm=algo, **row, study=str(study), study_sha256=sha(study),
                    bridge=str(bridge), bridge_sha256=lock['bridge_sha256'], manifest_sha256=runs[algo]['manifest_sha256']))
        cases[label] = {}
        for signature, case in frozen['cases'].items():
            anchor = lock['cases'][case['anchor']]
            config = snapshot_config(anchor['config'], output/'contracts'/label/case['scenario_id']/'config')
            cfg = ini_delta(config, 'development.ini', reward_deltas(config,case))
            verify_adaptation(anchor['config'], cfg, case)
            parity_out = output/'contracts'/label/case['scenario_id']/'parity'
            parity = check_neutral_parity(bridge, frozen['controller'], cfg, case['simfile'], parity_out, 200,
                                         require_complete=True)
            trace = parity_out/'bridge'/'episode_000001'/'bridge_trace.csv'
            data, weak = control_trace(trace), control_trace(case['baselines']['weak']['trace'])
            for key in ('x_m','ey_m','epsi_rad','steer_rad','np','q_y','q_psi','r_delta'):
                np.testing.assert_allclose(data[key], weak[key], rtol=0, atol=1e-7)
            cases[label][signature] = dict(case, config=str(cfg), config_chain_sha256=controller_config_hashes(cfg),
                training_anchor_config=anchor['config'], parity=parity, parity_trace=str(trace), parity_sha256=sha(trace))
    plan = output/'protocol.json'
    write_json(plan, dict(scheme=SCHEME, scope='retrospective_development_validation', ranking=ORDER,
        calibration=str(calibration), calibration_sha256=sha(calibration), validation_for_gradients=False,
        candidates=candidates, cases=cases), exclusive=True)
    return plan


def validate_development_replay(plan_path, algorithm, model, bridge, config, simfile):
    plan = read_json(plan_path)
    if (plan['scheme'] != SCHEME or plan['validation_for_gradients'] or
            sha(plan['calibration']) != plan['calibration_sha256']):
        raise ValueError('Uncertified development evaluation protocol')
    model = Path(model).resolve(strict=True)
    selected = [entry for entry in plan['candidates'] if entry['algorithm']==algorithm and Path(entry['model'])==model]
    signature = describe_case(simfile)['experiment_signature']
    matching = [(entry,plan['cases'][entry['cohort']].get(signature)) for entry in selected]
    try:
        (entry,case), = [(entry,c) for entry,c in matching if c is not None and Path(c['config'])==Path(config).resolve()]
    except ValueError as exc:
        raise ValueError('Policy, physical case or adapted config is outside the sealed development protocol') from exc
    manifest = next(parent/'manifest.json' for parent in model.parents if (parent/'manifest.json').is_file())
    training = read_json(manifest)
    calibration = read_json(plan['calibration'])
    original_case = calibration['cases'].get(signature)
    if original_case is None or any(case.get(k) != v for k,v in original_case.items()):
        raise ValueError('Development adaptation does not match the independent fixed calibration')
    if (signature in training['case_contracts'] or sha(manifest) != entry['manifest_sha256']
            or training['study_lock_sha256'] != entry['study_sha256'] or sha(entry['study']) != entry['study_sha256']
            or sha(model) != entry['model_sha256'] or sha(bridge) != entry['bridge_sha256']
            or sha(simfile) != case['simfile_sha256'] or not case['parity']['passed']
            or sha(case['parity_trace']) != case['parity_sha256']
            or controller_config_hashes(config) != case['config_chain_sha256']):
        raise ValueError('Development replay provenance changed or policy saw this case in training')
    original = training['case_contracts'][case['anchor']]
    if controller_config_hashes(case['training_anchor_config']) != original['config_chain_sha256']:
        raise ValueError('Development adaptation no longer matches the model training contract')
    verify_adaptation(case['training_anchor_config'], config, case)


def selection_score(rows, cases):
    if len(rows) != len(cases) or {row['physical_signature'] for row in rows} != set(cases):
        raise ValueError('Selection requires one full, shared-policy replay on every case')
    if not all(row['legal'] for row in rows):
        return None
    primary, waves = [], []
    for row in rows:
        reference = cases[row['physical_signature']]['baselines']['neutral']['metrics']
        try:
            normalized = {key: float(row[key])/float(reference[key]) for key in PRIMARY}
        except (ValueError, TypeError, ZeroDivisionError):
            return None
        primary.extend(normalized.values())
        waves.extend(normalized[key] for key in WAVES)
    heading = [row['rmse_heading_deg'] for row in rows]
    steering = [row['steering_rate_rms_degps'] for row in rows]
    if not all(math.isfinite(value) and value >= 0 for value in (*primary, *heading, *steering)):
        return None
    return max(waves), float(np.mean(primary)), float(np.mean(heading)), float(np.mean(steering))


def evaluate_development(plan_path, output):
    from run_policy import run_policy

    plan_path = Path(plan_path).resolve(strict=True)
    plan = read_json(plan_path)
    if plan['scheme'] != SCHEME or sha(plan['calibration']) != plan['calibration_sha256']:
        raise ValueError('Changed development protocol')
    frozen = load_calibration(plan['calibration'])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    choices = defaultdict(list)
    for entry in plan['candidates']:
        label, algorithm, mark = (entry[k] for k in ('cohort','algorithm','milestone'))
        case_rows = []
        cohort_cases = plan['cases'][label]
        if set(cohort_cases) != set(frozen['cases']):
            raise ValueError('Cohort must evaluate the same frozen set of development scenarios')
        for signature, case in cohort_cases.items():
            folder = output/label/algorithm/str(mark)/case['scenario_id']
            try:
                result = run_policy(algorithm, entry['model'], entry['bridge'], case['config'], case['simfile'], folder,
                                    export_report=True, development_plan=plan_path)
                metrics, _ = replay_row(result, case, case['config'])
            except (ValueError, RuntimeError, AssertionError) as exc:
                metrics = dict(legal=False, error=str(exc))
            row = entry | dict(scenario_id=case['scenario_id'], physical_signature=signature, config=case['config'],
                               config_chain_sha256=case['config_chain_sha256']) | metrics
            case_rows.append(row)
            rows.append(row)
            write_rows(output/'checkpoint_metrics.csv', rows)
        score = selection_score(case_rows, cohort_cases)
        choices[label,algorithm].append(dict(entry, eligible=score is not None, score=score))
    selected = []
    for (label, algorithm), group in choices.items():
        legal = [item for item in group if item['eligible']]
        finalists = [item for item in group if item['milestone']==max(x['milestone'] for x in group)]
        selected.append(dict(cohort=label, algorithm=algorithm, final=finalists[0],
                             best=min(legal, key=lambda row: (*row['score'],row['milestone'])) if legal else None,
                             candidates=group))
    result = output/'selection.json'
    write_json(result, dict(scope='retrospective_development_validation', policy_seen_in_training=False,
        validation_for_gradients=False, ranking=ORDER, plan=str(plan_path), plan_sha256=sha(plan_path),
        calibration_sha256=sha(plan['calibration']), metrics_sha256=sha(output/'checkpoint_metrics.csv'),
        selected=selected), exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze')
    for arg in ('manifest','study','controller','out'):
        freeze.add_argument('--'+arg,required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('--calibration',required=True)
    plan.add_argument('--cohort',nargs=3,action='append',required=True,metavar=('LABEL','STUDY','BRIDGE'))
    plan.add_argument('--periodic',action='append',default=[],help='Use all five milestones for this cohort label')
    plan.add_argument('--out',required=True)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--plan',required=True)
    evaluate.add_argument('--out',required=True)
    args = parser.parse_args()
    if args.command=='freeze':
        print(freeze_calibration(args.manifest,args.study,args.controller,args.out))
    elif args.command=='plan':
        print(prepare_evaluation(args.calibration,args.cohort,args.out,periodic=args.periodic))
    else:
        print(evaluate_development(args.plan,args.out))


if __name__=='__main__':
    main()
