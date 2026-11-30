"""Run the gated CarSim study after all joint sweeps have completed."""
import argparse
from pathlib import Path

import numpy as np

from dataset_manager import read_json, sha, write_json
from fast_adaptation import ALGORITHMS, run_trials, training_lock
from joint_horizon import PRIMARY, eligible_gain
from joint_horizon_baselines import freeze
from joint_horizon_report import compare_budget, render
from multi_case import load_study, prepare_study, replay_study
from publish_report import copy_report, publish, seal, table, write_table
from report import render_all6


def training_design(root, historical, history_replay):
    reference = read_json(historical)
    historical_output = historical.parent.parent
    milestones = historical_output/'milestone_replay'/'checkpoint_metrics.csv'
    locked_replay = read_json(history_replay/'replay_lock.json')
    if (locked_replay['study_lock_sha256'] != sha(historical) or
            locked_replay['policy_replay_metrics_sha256'] != sha(history_replay/'policy_replay_metrics.csv')):
        raise ValueError('Historical replay budget data differs from its lock')
    finished = read_json(historical_output/'finished.json')
    if finished['milestones_sha256'] != sha(milestones) or finished['study_sha256'] != sha(historical):
        raise ValueError('Historical milestone data differs from its completion record')
    config = dict(baseline_sha256=sha(root/'baseline_case_map.json'), algorithms=list(ALGORITHMS),
                  historical_study_sha256=sha(historical), historical_pilot_sha256=sha(milestones),
                  historical_formal_sha256=locked_replay['policy_replay_metrics_sha256'],
                  seed=reference['seed'], pilot_episodes_per_case=100, formal_episodes_per_case=500,
                  min_average_full_peak_gain_pct=5, min_average_full_mae_gain_pct=5,
                  max_local_loss_pct=2, criteria='Each algorithm must independently pass both mean gains; '
                  'all replays must be legal, and every primary metric per case must stay within 2% of historical.',
                  reward=reference['reward_scheme'], observation_dim=20,
                  execution=dict(weight_ratio=1.30,np_steps=2), selection='final training diagnostic')
    path = root/'training_protocol.json'
    if path.is_file():
        if read_json(path)!=config:
            raise ValueError('The frozen training protocol differs')
    else:
        write_json(path,config,exclusive=True)
    return path,milestones


def pilot_gate(rows, replay):
    per_algorithm = {}
    for algo in ALGORITHMS:
        observed = [r for r in rows if r['algorithm']==algo]
        result = dict(peak_gain_pct=float(np.mean([r['improvement_pct'] for r in observed if r['metric']=='peak_y_m'])),
                      mae_gain_pct=float(np.mean([r['improvement_pct'] for r in observed if r['metric']=='mae_y_m'])),
                      worst_primary_gain_pct=min(r['improvement_pct'] for r in observed if r['metric'] in PRIMARY))
        result['passed'] = (result['peak_gain_pct'] >= 5 and result['mae_gain_pct'] >= 5
                            and result['worst_primary_gain_pct'] >= -2)
        per_algorithm[algo] = result
    safe = all(r['legal']=='True' and r['qp_failures']=='0' for r in replay)
    return dict(all_replays_legal=safe, algorithms=per_algorithm,
                advance=safe and all(r['passed'] for r in per_algorithm.values()))


def complete_trial(study, bridge):
    root = study.parent
    replay = root/'replay'
    if (replay/'replay_lock.json').is_file():
        return replay
    if all((root/algo/'final_model.zip').is_file() for algo in ALGORITHMS):
        if replay.exists():
            replay = root/'replay_verified'
        replay_study(study,[root/algo for algo in ALGORITHMS],replay,bridge)
        return replay
    run_trials([(study,ALGORITHMS)],bridge,parallel_algorithms=True)
    return replay


def archive_verified(report, destination, commit):
    target = destination/report.name
    target.mkdir(parents=True,exist_ok=True)
    copy_report(report,target)
    publish(report/'policy',target/'policy',commit)
    seal(target)
    latest = destination/'latest.json'
    previous = read_json(latest)
    entry = dict(report_id=report.name,status='verified',html=f'{report.name}/index.html',
                 archive_source=f'{report.name}/archive_source.json')
    write_json(latest,entry | {'latest_joint_horizon':entry,'previous_verified':previous['report_id']})
    index = destination/'report_index.csv'
    rows = table(index)
    row = {k:entry[k] for k in ('report_id','status','html')} | {'source_git_commit':commit}
    write_table(index,[row,*(r for r in rows if r['report_id']!=report.name)])
    readme = destination/'README.md'
    text = readme.read_text(encoding='utf-8')
    line = f'联合时域策略同预算结果见[已核验报告]({report.name}/index.html)。'
    if line not in text:
        readme.write_text(text+'\n'+line+'\n',encoding='utf-8')


def campaign(root, historical, controller, bridge, reports, *, publication=None):
    root, historical, controller, bridge = (p.resolve(strict=True) for p in (root,historical,controller,bridge))
    reference, _, _ = load_study(historical,bridge=bridge)
    baseline = root/'baseline_case_map.json'
    if not baseline.is_file():
        baseline = freeze(root,historical,controller)
    baseline_report = reports/root.name
    if not baseline_report.exists():
        render(root,baseline_report)
    base = read_json(baseline)
    diagnostics = {r['identity']['physical_signature']:r for r in read_json(root/'strong_diagnostics.json')}
    if not any(eligible_gain(item['baselines']['strong']['metrics'],diagnostics[sig]['reference'])
               for sig,item in base['cases'].items()):
        write_json(root/'pilot_decision.json',dict(advance=False,reason='No accepted Strong lateral benefit'),exclusive=True)
        return
    preflight = root/'preflight'/'study_lock.json'
    if not preflight.is_file():
        preflight = prepare_study(reference['dataset_manifest'],baseline,reference['wave_source'],preflight.parent,
                                  bridge,controller,execution=(1.30,2))
    history_replay = historical.parent/'replay'
    plan, milestones = training_design(root,historical,history_replay)
    pilot = root/'pilot_600'/'study_lock.json'
    if not pilot.is_file():
        pilot = training_lock(preflight,pilot.parent,plan,phase='joint_horizon_pilot_600',episodes_per_case=100)
    pilot_replay = complete_trial(pilot,bridge)
    pilot_rows = table(pilot_replay/'policy_replay_metrics.csv')
    pilot_csv = root/'pilot_comparison.csv'
    compared = compare_budget(pilot_rows,milestones,pilot_csv,episodes=600)
    verdict = pilot_gate(compared,pilot_rows)
    write_json(root/'pilot_decision.json',verdict)
    completed_report = reports/(root.name+'_verified_'+('formal' if verdict['advance'] else 'pilot'))
    study, replay, comparison = pilot,pilot_replay,None
    if verdict['advance']:
        study = root/'formal_3000'/'study_lock.json'
        if not study.is_file():
            study = training_lock(preflight,study.parent,plan,phase='joint_horizon_formal_3000',episodes_per_case=500)
            lock = read_json(study)
            lock['episode_milestones'] = [600,1200,1800,2400]
            write_json(study,lock)
        replay = complete_trial(study,bridge)
        comparison = root/'historical_comparison.csv'
        compare_budget(table(replay/'policy_replay_metrics.csv'),history_replay/'policy_replay_metrics.csv',
                       comparison,episodes=3000)
    if (completed_report/'policy').exists() and not (completed_report/'policy'/'index.html').is_file():
        completed_report = completed_report.with_name(completed_report.name+'_rebuild')
    if not completed_report.exists():
        render(root,completed_report,replay=replay,comparison=comparison,pilot=pilot_csv)
    policy = completed_report/'policy'
    if not (policy/'index.html').is_file():
        render_all6(study,replay,policy)
    index = completed_report/'index.html'
    page = index.read_text(encoding='utf-8')
    if 'href="policy/index.html"' not in page:
        index.write_text(page+'<p><a href="policy/index.html">同预算策略回放、学习曲线和参数执行</a></p>',
                         encoding='utf-8')
    if publication:
        import subprocess

        commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        archive_verified(completed_report,publication,commit)
    print(f'Completed report {completed_report}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','reference','controller','bridge','reports'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--publication',type=Path)
    args = parser.parse_args()
    campaign(args.run,args.reference,args.controller,args.bridge,args.reports,publication=args.publication)
