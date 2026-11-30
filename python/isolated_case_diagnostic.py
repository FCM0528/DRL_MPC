"""Diagnose shared-policy interference on a frozen hard case with native CarSim."""
import argparse
import csv
import json
import math
from pathlib import Path

from dataset_manager import read_json, sha, write_json


ALGORITHMS = ('ddpg', 'td3', 'tqc')
HARD_CASES = ((70., .6), (80., .8))
WAVE_PRIMARY = ('peak1', 'mae1', 'peak2', 'mae2')
COMPARISON = (
    'peak_y_m', 'mae_y_m', 'rmse_y_m', 'peak1', 'mae1', 'rmse1',
    'peak2', 'mae2', 'rmse2', 'rmse_heading_deg', 'steering_rate_rms_degps',
)
EPISODES = 500
REFERENCE_EPISODE = 1800
REGRESSION_MULTIPLIER = 1.10


def regression_evidence(final, middle, neutral):
    """Check each wave separately against the fixed 1800 snapshot and Neutral."""
    findings = []
    for algo in ALGORITHMS:
        end = final[algo]
        mid = middle[algo]
        if any(row['legal'] != 'True' or row['terminated'] != 'True' or int(row['qp_failures']) != 0
               for row in (end, mid)):
            continue
        for metric in WAVE_PRIMARY:
            value = float(end[metric])
            if not math.isfinite(value) or value < 0:
                raise ValueError('Invalid shared lateral error for the diagnostic gate')
            for label, row in (('shared_episode_1800', mid), ('neutral_mpc', neutral)):
                reference = float(row[metric])
                if not math.isfinite(reference) or reference <= 0:
                    raise ValueError('Invalid reference lateral error for the diagnostic gate')
                if value > REGRESSION_MULTIPLIER * reference:
                    findings.append(dict(algorithm=algo, metric=metric, reference=label,
                                         final_m=value, reference_m=reference, ratio=value/reference,
                                         final_model_sha256=end['model_sha256']))
    return findings


def rows_by_identity(path, algorithm_key):
    with path.open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    by_case = {(row['scenario_id'], row[algorithm_key]): row for row in rows}
    if len(by_case) != len(rows):
        raise ValueError(f'Duplicate CarSim metrics in {path}')
    return by_case


def prepare(shared_root, bridge):
    from convergence_study import check_reference
    from multi_case import verify_training_runs
    from targeted_tracking import seal_checkpoints

    study = shared_root/'standard'/'study_lock.json'
    finished = read_json(shared_root/'finished.json')
    lock, baseline = check_reference(study, bridge)
    study_hash = sha(study)
    if (lock.get('study_phase') != 'v2_fast_standard_3000' or lock['episodes_per_case'] != EPISODES or
            lock['seed'] != 42 or REFERENCE_EPISODE not in lock['episode_milestones'] or
            Path(finished['study']).resolve(strict=True) != study or finished['study_sha256'] != study_hash):
        raise ValueError('Expected the completed standard six-case v2+1.30 study at seed 42')
    models = verify_training_runs(study, lock, [study.parent/algo for algo in ALGORITHMS])
    if models != finished['models']:
        raise ValueError('Shared model inventory changed after sealing the convergence study')
    replay = Path(finished.get('replay',study.parent/'replay'))
    final_path = replay/'policy_replay_metrics.csv'
    milestones = shared_root/'milestone_replay'
    middle_path = milestones/'checkpoint_metrics.csv'
    final_lock = read_json(replay/'replay_lock.json')
    final_hash = sha(final_path)
    mid_hash = sha(middle_path)
    if (final_lock['models'] != models or final_lock['study_lock_sha256'] != study_hash or
            final_lock['policy_replay_metrics_sha256'] != final_hash or
            finished['final_metrics_sha256'] != final_hash or finished['milestones_sha256'] != mid_hash or
            read_json(milestones/'replay_lock.json')['metrics_sha256'] != mid_hash):
        raise ValueError('Shared replay evidence changed after sealing the convergence study')
    seal_checkpoints(milestones)
    final = rows_by_identity(final_path, 'controller')
    with middle_path.open(newline='', encoding='utf-8-sig') as file:
        middle_rows = [row for row in csv.DictReader(file) if int(row['milestone']) == REFERENCE_EPISODE]
    middle = {(row['scenario_id'], row['algorithm']): row for row in middle_rows}
    expected = {(case['scenario_id'], algo) for case in lock['cases'].values() for algo in ALGORITHMS}
    if set(final) != expected or set(middle) != expected or len(middle_rows) != len(expected):
        raise ValueError('The sealed shared comparison must contain one row per case and algorithm')

    hard = {}
    for signature, case in lock['cases'].items():
        case_id = case['scenario_id']
        entry = baseline['cases'][signature]
        identity = (float(entry['speed_kmh']), float(entry['road_mu']))
        if identity not in HARD_CASES:
            continue
        if identity in hard:
            raise ValueError('Duplicate hard-case physical specification')
        end_rows = {algo: final[case_id, algo] for algo in ALGORITHMS}
        mid_rows = {algo: middle[case_id, algo] for algo in ALGORITHMS}
        for algo in ALGORITHMS:
            end, mid = end_rows[algo], mid_rows[algo]
            archived = models[algo]['milestones'][str(REFERENCE_EPISODE)]
            if (end['physical_signature'] != signature or mid['physical_signature'] != signature or
                    mid['study_sha256'] != study_hash or mid['bridge_sha256'] != lock['bridge_sha256'] or
                    end['model_sha256'] != models[algo]['final_sha256'] or
                    int(mid['completed_at_checkpoint']) != REFERENCE_EPISODE or
                    int(mid['decision']) != archived['decisions'] or mid['model_sha256'] != archived['sha256'] or
                    sha(end['trace']) != end['trace_sha256']):
                raise ValueError('Mismatched hard-case model, trace, or study lock')
        neutral = entry['baselines']['neutral']['metrics']
        hard[identity] = dict(case_id=case_id, signature=signature, speed_kmh=identity[0], road_mu=identity[1],
                              final=end_rows, middle=mid_rows, neutral=neutral,
                              triggers=regression_evidence(end_rows, mid_rows, neutral))
    if set(hard) != set(HARD_CASES):
        raise ValueError('Frozen shared study is missing one of the two designated hard cases')
    return dict(scope='single_case_training_diagnostic', allowed_for_shared_selection=False,
                study=str(study), study_sha256=study_hash, shared_finish_sha256=sha(shared_root/'finished.json'),
                bridge_sha256=lock['bridge_sha256'], final_metrics_sha256=final_hash, milestones_sha256=mid_hash,
                criterion='A legal shared final wave Peak or MAE is strictly above 110% of the '
                          'same checkpoint-1800 or calibrated Neutral metric for the same hard case.',
                seed=lock['seed'], episodes_per_case=EPISODES, algorithms=list(ALGORITHMS),
                hard_cases=[hard[key] for key in HARD_CASES]), lock, models


def exposure_counts(manifest, case_id):
    data = manifest['training_data']
    case = data['exposure_by_scenario'][case_id]
    return dict(case_completed_episodes=case['completed'], case_decisions=case['decisions'],
                total_decisions=data['collected_decisions'], gradient_updates=data['gradient_updates'],
                case_replay_samples=case['replay_samples'], total_replay_samples=data['final_replay_decisions'],
                case_replay_fraction=case['replay_samples']/data['final_replay_decisions'])


def verify_isolated(run, shared, plan, case, algo):
    from multi_case import verify_replay_rewards

    manifest = read_json(run/'manifest.json')
    source = manifest['training_data']
    scale = exposure_counts(manifest, case['case_id'])
    evidence = manifest['evidence_sha256']
    if (manifest['selection_split'] != 'single_case_diagnostic' or manifest['algorithm'] != algo or
            manifest['study_lock_sha256'] != plan['study_sha256'] or manifest['seed'] != plan['seed'] or
            manifest['dataset'] != (shared['dataset'] | {'scenario_ids': [case['case_id']]}) or
            set(manifest['case_contracts']) != {case['signature']} or
            manifest['case_contracts'][case['signature']]['config_chain_sha256'] !=
            shared['case_contracts'][case['signature']]['config_chain_sha256'] or
            manifest['training_settings'] != shared['training_settings'] or
            manifest['algorithm_design'] != shared['algorithm_design'] or
            any(manifest.get(key) != shared.get(key) for key in (
                'reward_scheme', 'baseline_version', 'action_mapping_version', 'observation_dim',
                'policy_action_names', 'action_execution', 'independent_validation', 'independent_test')) or
            manifest['completed_episodes'] != EPISODES or manifest['episodes_per_case'] != EPISODES or
            set(source['exposure_by_scenario']) != {case['case_id']} or scale['case_completed_episodes'] != EPISODES or
            source['source'] != 'online_carsim_closed_loop' or source['weights_initialization'] != 'random' or
            source['initial_replay_decisions'] != 0 or any(source[key] for key in (
                'replay_prefilled', 'synthetic_rollouts', 'fixed_mpc_labels', 'validation_used_for_updates')) or
            scale['case_decisions'] != scale['total_decisions'] or
            scale['case_replay_samples'] != scale['total_decisions'] or
            scale['total_replay_samples'] != scale['total_decisions'] or
            scale['gradient_updates'] != scale['total_decisions']-manifest['training_settings']['learning_starts'] or
            sha(run/'final_model.zip') != manifest['final_model_sha256'] or
            not {'completion_schedule.json', 'episode_returns.csv', 'training_exposure.csv',
                 'solver_train/episode_outcomes.jsonl', 'solver_train/episode_scenarios.jsonl'} <= evidence.keys() or
            any(sha(run/name) != digest for name, digest in evidence.items()) or
            read_json(run/'completion_schedule.json') != dict(
                case_ids=[case['case_id']], indices=[0]*EPISODES, seed=plan['seed'], episodes_per_case=EPISODES)):
        raise ValueError('Isolated training failed exact case quota, ledger or optimizer reconciliation')
    return manifest, scale, verify_replay_rewards(run, manifest)


def execute(output, bridge, plan, lock, models, *, parallel=False):
    eligible = [case for case in plan['hard_cases'] if case['triggers']]
    if not eligible:
        raise ValueError('Neither hard case crossed the frozen isolated-diagnostic trigger')

    from evaluate import write_rows
    from fast_adaptation import replay_row
    from run_policy import run_policy
    from train import train_all6

    output.mkdir(parents=True, exist_ok=False)
    protocol = output/'protocol.json'
    write_json(protocol, plan, exclusive=True)
    rows, ledger = [], []
    for case in eligible:
        spec = lock['cases'][case['signature']]
        if parallel:
            from concurrent.futures import ProcessPoolExecutor

            # Separate processes keep PyTorch's global RNG independent for each algorithm.
            print(f'Isolated native training: {case["speed_kmh"]:g} km/h, mu={case["road_mu"]:g}',flush=True)
            with ProcessPoolExecutor(max_workers=len(ALGORITHMS)) as executor:
                jobs=[executor.submit(train_all6,plan['study'],algo,bridge,output/case['case_id']/algo/'training',
                                      diagnostic_case=case['case_id']) for algo in ALGORITHMS]
                for job in jobs:
                    job.result()
        for algo in ALGORITHMS:
            shared = models[algo]
            shared_path = Path(shared['path'])/'manifest.json'
            if sha(shared_path) != shared['manifest_sha256']:
                raise ValueError('Shared training evidence changed before the isolated diagnostic')
            shared_manifest = read_json(shared_path)
            run = output/case['case_id']/algo
            if not parallel:
                train_all6(plan['study'], algo, bridge, run/'training', diagnostic_case=case['case_id'])
            training = run/'training'
            manifest, counts, audit = verify_isolated(training, shared_manifest, plan, case, algo)
            model = training/'final_model.zip'
            result = run_policy(algo, model, bridge, spec['config'], spec['simfile'], run/'replay',
                                seed=plan['seed'], export_report=True, record_observations=True)
            measured, _ = replay_row(result, spec, spec['config'])
            shared_counts = exposure_counts(shared_manifest, case['case_id'])
            rows.append(dict(scenario_id=case['case_id'], speed_kmh=case['speed_kmh'], road_mu=case['road_mu'],
                algorithm=algo, shared_model_sha256=shared['final_sha256'], isolated_model_sha256=sha(model),
                shared_1800_model_sha256=case['middle'][algo]['model_sha256'],
                shared_legal=case['final'][algo]['legal'], shared_qp_failures=case['final'][algo]['qp_failures'],
                isolated_legal=measured['legal'], isolated_qp_failures=measured['qp_failures'],
                isolated_peak_measured_ay_mps2=measured['peak_measured_ay_mps2'],
                isolated_peak_measured_beta_deg=measured['peak_measured_beta_deg'], trace=measured['trace'],
                trace_sha256=measured['trace_sha256'], cpp_report_sha256=measured['cpp_report_sha256'])
                | {f'isolated_{k}': v for k, v in counts.items()}
                | {f'shared_{k}': v for k, v in shared_counts.items()}
                | {f'{label}_{key}': source[key] for label, source in
                   (('isolated', measured), ('shared', case['final'][algo]), ('neutral', case['neutral']))
                   for key in COMPARISON})
            ledger.append(dict(case_id=case['case_id'], algorithm=algo, manifest=str(training/'manifest.json'),
                manifest_sha256=sha(training/'manifest.json'), replay_buffer_sha256=manifest['training_data']['replay_buffer_sha256'],
                replay_audit=audit))
    write_rows(output/'comparison.csv', rows)
    write_json(output/'finished.json', dict(protocol_sha256=sha(protocol), comparison_sha256=sha(output/'comparison.csv'),
                                          training_evidence=ledger), exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared', type=Path, required=True, help='Finished standard convergence study root')
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='Launch eligible cases in a new directory. Omit to print the gate result.')
    parser.add_argument('--parallel-algorithms',action='store_true',help='Use independent worker processes per algorithm')
    args = parser.parse_args()
    bridge = args.bridge.resolve(strict=True)
    plan, lock, models = prepare(args.shared.resolve(strict=True), bridge)
    if args.out is None:
        print(json.dumps({**plan, 'hard_cases': [
            {k: v for k, v in case.items() if k not in ('final', 'middle', 'neutral')} for case in plan['hard_cases']]},
            ensure_ascii=False, indent=2))
        return
    execute(args.out.resolve(), bridge, plan, lock, models, parallel=args.parallel_algorithms)


if __name__ == '__main__':
    main()
