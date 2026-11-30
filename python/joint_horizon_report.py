"""Render joint-horizon evidence and compare matched-budget policy replays."""
import argparse
from collections import Counter
import html
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np

from dataset_manager import read_json, sha, write_json
from joint_horizon import OBJECTIVES
from publish_report import copy_report, export_columns, public_index, seal, table, write_table
from report import case_rankings


METRICS = (*OBJECTIVES, 'rmse1', 'rmse2')
HEATMAPS = (('peak_y_m','Full-course Peak'),('mae_y_m','Full-course MAE'),('rmse_y_m','Full-course RMSE'),
            ('peak1','Wave 1 Peak'),('peak2','Wave 2 Peak'),('mpc_solve_p95_ms','Solve time P95'))
FIXED_TRACE = ('time_s','X_carsim_m','Y_carsim_m','Y_ref_from_carsim_table_m','ey_m','epsi_deg',
               'front_steer_command_deg','np','q_y_applied','q_psi_applied','r_delta_applied',
               'body_ay_mps2','measured_beta_rad','qp_converged','qp_solve_ms','is_command')


def heatmaps(directory, rows, case, name):
    selected = [r for r in rows if r['scenario_id'] == case and r['stage'] in ('coarse','local')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout='constrained')
    for axis, (metric, label) in zip(axes.flat, HEATMAPS, strict=True):
        data = np.full((9,37), np.nan)
        for row in selected:
            np_, nc = int(row['np']), int(row['nc'])
            value = row.get(metric)
            if value:
                data[nc-5,np_-20] = float(value)
            if row['legal'] != 'True':
                axis.plot(np_,nc,'x',color='crimson',markersize=3)
        colormap = plt.colormaps['viridis'].with_extremes(bad='#dedede')
        chart = axis.imshow(data, origin='lower', extent=(19.5,56.5,4.5,13.5),
                            aspect='auto', interpolation='none', cmap=colormap)
        axis.set(xticks=range(20,57,4),yticks=range(5,14),xlabel='Np',ylabel='Nc',
                 title=label)
        fig.colorbar(chart, ax=axis, label='ms' if metric.startswith('mpc') else 'm')
    fig.suptitle(f'{name} | gray: no measurements | red x: failed a gate | frozen Strong weights')
    path = directory / f'heatmaps_{case}.png'
    fig.savefig(path,dpi=150)
    plt.close(fig)
    return path


def compare_budget(new, old, destination, *, episodes):
    if isinstance(old, Path):
        old = table(old)
    old = [row for row in old if not row.get('milestone') or int(row['milestone']) == episodes]
    key = lambda r: (r['scenario_id'],r.get('controller') or r['algorithm'])
    old_index = {key(row):row for row in old}
    if len(new)!=18 or len({key(row) for row in new})!=18:
        raise ValueError('Expected one actual replay per case and controller')
    results = []
    for row in new:
        other = old_index[key(row)]
        for metric in METRICS:
            current = float(row[metric])
            previous = float(other[metric])
            results.append(dict(scenario_id=row['scenario_id'],speed_kmh=row['speed_kmh'],road_mu=row['road_mu'],
                algorithm=row['controller'],episodes=episodes,metric=metric,old=previous,new=current,
                difference=current-previous,improvement_pct=100*(1-current/previous)))
    write_table(destination,results)
    return results


def render(root, output, *, replay=None, comparison=None, pilot=None):
    root, output = root.resolve(strict=True), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    figures = output/'figures'
    figures.mkdir()
    sections = []
    for filename in ('np_nc_joint_sweep.csv','np_nc_local_search.csv','np_nc_pareto_candidates.csv',
                     'scenario_horizon_config.csv','baseline_parameters.csv','baseline_metrics.csv'):
        shutil.copyfile(root/filename, output/filename)
    for filename in ('protocol.json','strong_diagnostics.json','pilot_decision.json'):
        if (root/filename).is_file():
            shutil.copyfile(root/filename,output/filename)
    preflight = root/'preflight'
    if (preflight/'study_lock.json').is_file():
        locked = read_json(preflight/'study_lock.json')
        parity = [dict(scenario_id=case['scenario_id'],nc=case['nc'],weak_np=case['weak_np'],
                       parity_trace_sha256=case['parity_sha256'],**case['parity'])
                  for case in locked['cases'].values()]
        write_table(output/'zero_action_parity.csv',parity)
        shutil.copyfile(preflight/'reward_numeric_audit.csv',output/'reward_numeric_audit.csv')
        shutil.copyfile(preflight/'study_lock.json',output/'preflight_study_lock.json')
    for filename in ('neutral_candidates.csv','weak_candidates.csv'):
        source = root/'baselines'/filename
        if source.is_file():
            shutil.copyfile(source,output/filename)
    rows = table(root/'np_nc_joint_sweep.csv') + table(root/'np_nc_local_search.csv')
    h = table(root/'scenario_horizon_config.csv')
    baseline = read_json(root/'baseline_case_map.json')
    diagnostics = {r['identity']['scenario_id']:r for r in read_json(root/'strong_diagnostics.json')}
    cpp = output/'cpp_reports'
    samples = output/'control_samples'
    samples.mkdir()
    provenance, gains = [], []
    for settings in h:
        identifier = settings['scenario_id']
        name = f"{settings['speed_kmh']} km/h, μ={settings['road_mu']}"
        fig = heatmaps(figures,rows,identifier,name)
        case = baseline['cases'][settings['physical_signature']]
        historical = diagnostics[identifier]['reference']
        strong = case['baselines']['strong']['metrics']
        gains.extend(dict(scenario_id=identifier,speed_kmh=settings['speed_kmh'],road_mu=settings['road_mu'],
                          historical_np=historical['np'],historical_nc=historical['nc'],np=strong['np'],
                          nc=strong['nc'],metric=metric,historical=historical[metric],accepted=strong[metric],
                          tuned_nc13=diagnostics[identifier]['benchmark'][metric],
                          improvement_pct=100*(1-strong[metric]/historical[metric])) for metric in METRICS)
        links = []
        for role, item in case['baselines'].items():
            trace = Path(item['trace'])
            if sha(trace) != item['trace_sha256']:
                raise ValueError('Baseline replay evidence changed')
            bundle = cpp/identifier/role
            bundle.mkdir(parents=True)
            for path in trace.parent.iterdir():
                if path.suffix == '.html':
                    (bundle/path.name).write_text(public_index(path,path.read_text(encoding='utf-8')),
                                                  encoding='utf-8')
                elif path.suffix == '.svg':
                    shutil.copyfile(path,bundle/path.name)
            sample = samples/f'{identifier}_{role}.csv'
            export_columns(trace,sample,FIXED_TRACE)
            provenance.append(dict(scenario_id=identifier,controller=role,raw_sha256=sha(trace),
                                   archive_sha256=sha(sample),
                                   archive=sample.relative_to(output).as_posix()))
            links.append(f'<a href="{(bundle/"report.html").relative_to(output).as_posix()}">{role}</a>')
        gain_text = '，'.join(f'{label} {100*(1-strong[key]/historical[key]):+.2f}%'
                             for key,label in (('peak1','第一段 Peak'),('mae1','第一段 MAE'),
                                               ('peak2','第二段 Peak'),('mae2','第二段 MAE')))
        sections.append(f'<h2>{name}</h2><p>Nc={settings["nc"]} · Np={settings["np_min"]}–{settings["np_max"]}'
                        f' · Strong Np={settings["strong_np"]} · {html.escape(settings["reason"])}</p>'
                        f'<p>相对历史 Strong 的误差降幅为 {gain_text}。</p>'
                        f'<p>{" · ".join(links)}</p><img src="{fig.relative_to(output).as_posix()}" alt="{name} heatmaps">')
    write_table(output/'fixed_control_samples.csv', provenance)
    write_table(output/'strong_historical_comparison.csv', gains)
    (output/'cpp_solver_audit.md').write_text(
        '# C++ MPC 控制时域核验\n\n'
        '- `LateralMpc::precompute` 使用 Np+1 个预测状态、Np 阶灵敏度和 Nc 个控制增量。'
        '控制时域结束后，预测保持最后一拍转向命令。\n'
        '- QP 的梯度与增量向量长度为 Nc，Hessian 为 Nc×Nc。约束算子为 2Nc×Nc，'
        '前 Nc 行累计增量得到转向角，后 Nc 行约束单步增量。\n'
        '- Warm start 储存 Nc 个转向命令并向前滚动一步。改变 Np 保留该序列，'
        '跨 Nc 的控制器拒绝复用该序列。Bridge 在每个 episode 初始化 Nc。\n'
        '- CTest 覆盖全部 Nc=5…13、Np 从 20 变到 56、预测状态有效性、'
        '末拍保持与不匹配 warm start。闭环 QP 证据见扫描和基线 CSV。\n', encoding='utf-8')
    status = '基线验收完成，策略同预算实验尚无完整结果。'
    if pilot and pilot.is_file():
        shutil.copyfile(pilot,output/'pilot_comparison.csv')
        status = '600 回合同预算结果见 pilot_comparison.csv。'
    if comparison and comparison.is_file():
        shutil.copyfile(comparison,output/'historical_comparison.csv')
        status = '3000 回合同预算结果见 historical_comparison.csv。'
    if replay:
        shutil.copyfile(replay/'policy_replay_metrics.csv',output/'policy_replay_metrics.csv')
        ranked = table(replay/'policy_replay_metrics.csv')
        for row in ranked:
            for key in (*METRICS,'rmse_heading_deg','speed_kmh','road_mu'):
                row[key] = float(row[key])
        write_table(output/'algorithm_ranking_by_case.csv', case_rankings(ranked, 2.0))
        for artifact in ('study_lock.json','reward_numeric_audit.csv'):
            source=replay.parent/artifact
            if source.is_file():
                shutil.copyfile(source,output/artifact)
    counts = Counter(row['stage'] for row in rows)
    failed = sum(row['legal'] != 'True' for row in rows)
    write_json(output/'summary.json',dict(status='policy_complete' if replay else 'baseline_complete',
               measured_candidates=dict(counts), failed_candidates=failed, scenarios=h,
               baseline_lock_sha256=sha(root/'baseline_case_map.json')))
    protocol = read_json(root/'protocol.json')
    write_json(output/'archive_source.json',dict(controller_source_git_commit=protocol['source_git_commit'],
               solver_sha256=protocol['solver_sha256'],controller_sha256=protocol['controller_sha256'],
               protocol_sha256=sha(root/'protocol.json'),baseline_case_map_sha256=sha(root/'baseline_case_map.json'),
               zero_action_study_sha256=sha(preflight/'study_lock.json') if (preflight/'study_lock.json').is_file() else None))
    files = ' · '.join(f'<a href="{p.name}">{p.name}</a>'
                       for p in sorted(output.iterdir()) if p.suffix in ('.csv','.json','.md'))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CarSim 联合时域整定</title>'
          '<style>body{font:16px system-ui;max-width:1200px;margin:2rem auto}img{width:100%}</style>'
          f'<h1>六工况 CarSim 联合时域整定</h1><p>{status}</p><p>粗扫 {counts["coarse"]} 组，'
          f'细扫 {counts["local"]} 组，权重扫描 {counts["weights"]} 组。门槛未通过候选 {failed} 组。</p>'
          f'<p>{files}</p>' + ''.join(sections),encoding='utf-8')


def publish_report(source, destination):
    copy_report(source,destination)
    seal(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--publish',type=Path)
    args = parser.parse_args()
    render(args.run,args.output)
    if args.publish:
        publish_report(args.output,args.publish)
