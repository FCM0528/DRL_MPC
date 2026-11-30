from copy import deepcopy

import pytest

from dataset_manager import sha, write_json
from isolated_case_diagnostic import (
    ALGORITHMS, COMPARISON, EPISODES, WAVE_PRIMARY, execute, exposure_counts, regression_evidence, verify_isolated,
)


def wave_rows():
    return {algo: dict.fromkeys(WAVE_PRIMARY, 1.) | dict(
        legal='True', terminated='True', qp_failures='0', model_sha256=algo)
        for algo in ALGORITHMS}


def test_trigger_requires_legal_per_wave_regression_above_ten_percent():
    final, middle, neutral = wave_rows(), wave_rows(), dict.fromkeys(WAVE_PRIMARY, 1.)
    final['ddpg']['mae2'] = 1.10
    assert regression_evidence(final, middle, neutral) == []
    final['ddpg']['mae2'] = 1.11
    middle['ddpg']['mae2'] = 1.2
    final['td3']['peak1'] = 2.1
    middle['td3']['peak1'] = 1.9
    neutral['peak1'] = 2.
    final['tqc'].update(peak2=5., legal='False')
    hits = regression_evidence(final, middle, neutral)
    assert [(hit['algorithm'], hit['metric'], hit['reference']) for hit in hits] == [
        ('ddpg', 'mae2', 'neutral_mpc'), ('td3', 'peak1', 'shared_episode_1800')]
    assert all(hit['final_model_sha256'] == hit['algorithm'] for hit in hits)


def test_nonfinite_wave_metrics_cannot_supply_a_trigger():
    final, middle = wave_rows(), wave_rows()
    final['td3']['peak2'] = float('nan')
    with pytest.raises(ValueError, match='Invalid shared lateral error'):
        regression_evidence(final, middle, dict.fromkeys(WAVE_PRIMARY, 1.))


def test_gate_without_evidence_creates_no_output(tmp_path):
    path = tmp_path/'results'
    with pytest.raises(ValueError, match='Neither hard case'):
        execute(path, None, {'hard_cases': [{'triggers': []}, {'triggers': []}]}, None, None)
    assert not path.exists()


def test_audit_preserves_training_budgets_and_rejects_mixed_case_replay(tmp_path, monkeypatch):
    import multi_case

    case = dict(case_id='hard-case', signature='physical-signature')
    plan = dict(study_sha256='study-sha', seed=42)
    run = tmp_path/'trial'
    run.mkdir()
    (run/'final_model.zip').write_bytes(b'training artifact')
    (run/'solver_train').mkdir()
    evidence = {}
    for name in ('episode_returns.csv', 'training_exposure.csv', 'solver_train/episode_outcomes.jsonl',
                 'solver_train/episode_scenarios.jsonl'):
        (run/name).write_text('retained ledger', encoding='utf-8')
        evidence[name] = sha(run/name)
    schedule = run/'completion_schedule.json'
    write_json(schedule, dict(case_ids=[case['case_id']], indices=[0]*EPISODES, seed=42, episodes_per_case=EPISODES))
    evidence[schedule.name] = sha(schedule)
    isolated_n, shared_n = 33_000, 239_000
    per_case = dict(completed=EPISODES, decisions=isolated_n, replay_samples=isolated_n)
    manifest = dict(selection_split='single_case_diagnostic', algorithm='td3', study_lock_sha256='study-sha',
                    seed=42, dataset=dict(scenario_ids=[case['case_id']], dataset_hash='dataset-sha'),
                    case_contracts={case['signature']: dict(config_chain_sha256={'study.ini': 'config-sha'})},
                    training_settings=dict(learning_starts=500), algorithm_design=dict(actor_learning_rate=.0003),
                    completed_episodes=EPISODES, episodes_per_case=EPISODES, evidence_sha256=evidence,
                    final_model_sha256=sha(run/'final_model.zip'),
                    training_data=dict(source='online_carsim_closed_loop', weights_initialization='random',
                        initial_replay_decisions=0, replay_prefilled=False, synthetic_rollouts=False,
                        fixed_mpc_labels=False, validation_used_for_updates=False,
                        collected_decisions=isolated_n, final_replay_decisions=isolated_n,
                        gradient_updates=isolated_n-500, exposure_by_scenario={case['case_id']: per_case}))
    shared = deepcopy(manifest)
    shared['dataset']['scenario_ids'].append('another-case')
    shared['training_data'].update(collected_decisions=shared_n, final_replay_decisions=shared_n,
                                   gradient_updates=shared_n-500)
    write_json(run/'manifest.json', manifest)
    monkeypatch.setattr(multi_case, 'verify_replay_rewards', lambda *args: {'samples': isolated_n})
    _, counts, audit = verify_isolated(run, shared, plan, case, 'td3')
    assert counts['total_decisions'] == isolated_n
    assert counts['gradient_updates'] == isolated_n-500
    assert counts['case_replay_fraction'] == 1.0
    assert audit == {'samples': isolated_n}
    assert exposure_counts(shared, case['case_id'])['case_replay_fraction'] == isolated_n/shared_n
    manifest['training_data']['exposure_by_scenario']['unexpected-case'] = per_case
    write_json(run/'manifest.json', manifest)
    with pytest.raises(ValueError, match='quota, ledger or optimizer'):
        verify_isolated(run, shared, plan, case, 'td3')


def test_execute_reuses_exact_trainer_and_only_launches_triggered_case(tmp_path, monkeypatch):
    import isolated_case_diagnostic as diagnostic
    import fast_adaptation
    import run_policy
    import train

    from dataset_manager import read_json

    calls = []
    compare = dict.fromkeys(COMPARISON, .5)
    archived = {algo: compare | dict(model_sha256=f'final-{algo}', legal='True', qp_failures='0')
                for algo in ALGORITHMS}
    middle = {algo: dict(model_sha256=f'middle-{algo}') for algo in ALGORITHMS}
    case = dict(case_id='low-grip', signature='frozen-low', speed_kmh=70, road_mu=.6, triggers=[{'ratio': 1.2}],
                final=archived, middle=middle, neutral=compare)
    plan = dict(hard_cases=[case, dict(case_id='no-regression', triggers=[])], study='study_lock.json', seed=42)
    lock = dict(cases={case['signature']: dict(config='frozen.ini', simfile='frozen.sim')})
    models = {}
    shared_manifest = dict(training_data=dict(
        exposure_by_scenario={case['case_id']: dict(completed=EPISODES, decisions=33_000, replay_samples=33_000)},
        collected_decisions=239_000, final_replay_decisions=239_000, gradient_updates=238_500))
    for algo in ALGORITHMS:
        folder = tmp_path/algo
        folder.mkdir()
        write_json(folder/'manifest.json', shared_manifest)
        models[algo] = dict(path=str(folder), manifest_sha256=sha(folder/'manifest.json'), final_sha256=f'final-{algo}')

    def train_stub(study, algo, bridge, destination, *, diagnostic_case):
        calls.append((study, algo, bridge, diagnostic_case))
        destination.mkdir(parents=True)
        write_json(destination/'manifest.json', {})
        (destination/'final_model.zip').write_bytes(b'distinct isolated model')

    def replay_stub(algo, model, bridge, config, simfile, output, **kwargs):
        assert config == 'frozen.ini' and simfile == 'frozen.sim'
        assert model.name == 'final_model.zip' and output.name == 'replay'
        return {}

    monkeypatch.setattr(train, 'train_all6', train_stub)
    monkeypatch.setattr(run_policy, 'run_policy', replay_stub)
    monkeypatch.setattr(diagnostic, 'verify_isolated', lambda *args:
        (dict(training_data=dict(replay_buffer_sha256='buffer-sha')), {}, {}))
    monkeypatch.setattr(fast_adaptation, 'replay_row', lambda *args: (compare | dict(
        legal=True, qp_failures=0, peak_measured_ay_mps2=7., peak_measured_beta_deg=4.,
        trace='trace.csv', trace_sha256='trace-sha', cpp_report_sha256='cpp-sha'), {}))
    output = tmp_path/'diagnostic'
    execute(output, 'bridge.exe', plan, lock, models)
    assert calls == [('study_lock.json', algo, 'bridge.exe', 'low-grip') for algo in ALGORITHMS]
    assert len(read_json(output/'finished.json')['training_evidence']) == len(ALGORITHMS)
