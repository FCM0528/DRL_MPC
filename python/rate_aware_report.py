"""Rebuild and publish the native six-case action mapping comparison."""
import argparse
from collections import defaultdict
from hashlib import sha256
import html
from pathlib import Path
import shutil

import numpy as np
import torch

from action_mapping import BRIDGE_NAMES
from algorithms import ALGORITHMS as SB3_ALGORITHMS
from condition_aware_evaluate import LATERAL
from condition_aware_report import NATIVE_FIELDS, copy_cpp
from dataset_manager import read_json, sha, write_json
from paper_style import configure, plt
from publish_report import copy_report, export_columns, seal, table, verify_links, write_table
from rate_aware_evaluate import FOCUS, PRIMARY
from rate_aware_experiment import ALGORITHMS, MODES
from report import case_rankings, control_trace, run_csv


STYLE = {
    'frozen_tqc': ('Frozen TQC', '#44444e', (0,(6,2,1,2))),
    'ddpg': ('Incremental DDPG', '#2365ad', '--'),
    'td3': ('Incremental TD3', '#c55214', '-.'),
    'tqc': ('Incremental TQC', '#862fac', ':'),
    'absolute': ('Absolute TQC', '#44444e', (0,(6,2,1,2))),
    'np_only': ('Np-only TQC', '#227950', '--'),
    'weights_only': ('Weights-only TQC', '#aa555e', '-.'),
}
MAIN = ('frozen_tqc',*ALGORITHMS)
ABLATION = ('absolute','np_only','weights_only','tqc')
SAFETY = ('legal','distance_m','terminated','truncated','failed','qp_failures',
          'peak_measured_ay_mps2','peak_measured_beta_deg','peak_actual_steer_deg','steering_rate_rms_degps',
          'steering_rate_peak_degps','mpc_solve_mean_ms','mpc_solve_p95_ms')
IDENTITY = ('controller','scenario_id','speed_kmh','road_mu')
PARAMETER_AXES = dict(np='Prediction horizon Np (steps)',q_y='Lateral cost Qy (coefficient)',
                      q_psi='Heading cost Qψ (coefficient)',r_delta='Steering cost Rδ (coefficient)')
SOURCE_FILES = ('src/rl.cpp','src/rl.h','src/config.cpp','src/rl_bridge_main.cpp','python/action_mapping.py',
                'python/evaluate_dual.py','python/multi_case.py','python/train.py','python/rate_aware_experiment.py',
                'python/rate_aware_evaluate.py','python/rate_aware_report.py')


def locked_rows(root, phase):
    folder=root/f'evaluation_{phase}'
    lock=read_json(folder/'evaluation_lock.json')
    if lock['protocol_sha256']!=sha(root/'protocol.json') or any(sha(folder/k)!=v for k,v in lock['evidence'].items()):
        raise ValueError(f'The sealed {phase} evaluation changed')
    return folder,lock,table(folder/'metrics.csv')


def line(ax, controller, x, y, *, stepped=False):
    label,color,style=STYLE[controller]
    ax.plot(x,y,label=label,color=color,ls=style,lw=1.15,
            drawstyle='steps-post' if stepped else 'default')


def axes_style(ax, x, y, title=None):
    ax.set(xlabel=x,ylabel=y)
    if title:
        ax.set_title(title)
    ax.grid(True,color='#dedfe1',lw=.45)


def save(fig, target, title):
    fig.suptitle(title,fontsize=13,y=.99)
    handles={}
    for ax in fig.axes:
        for handle in ax.get_lines():
            if not handle.get_label().startswith('_'):
                handles.setdefault(handle.get_label(),handle)
    if handles:
        fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.945),
                   frameon=False,ncol=min(len(handles),4),fontsize=9)
    fig.tight_layout(rect=(0,0,1,.86))
    fig.savefig(target,dpi=180,facecolor='white')
    plt.close(fig)


def plot_case(out, ident, label, by_controller, bounds, actions):
    fig, axes=plt.subplots(1,3,figsize=(10.6,3.5),squeeze=False)
    for i,ax in enumerate(axes.flat):
        for ctrl in MAIN:
            trace=by_controller[ctrl]
            x,y=trace['x_m'],trace['ey_m']
            mask=np.ones(len(x),dtype=bool) if i==0 else (x>=bounds[i-1])&(x<=bounds[i])
            line(ax,ctrl,x[mask],y[mask])
        axes_style(ax,'Station (m)','Lateral error (m)',('Full route','Lane change 1','Lane change 2')[i])
    save(fig,out/f'{ident}_tracking.png',label)
    fig,axes=plt.subplots(2,2,figsize=(9,5.5))
    for ax,key in zip(axes.flat,BRIDGE_NAMES,strict=True):
        for ctrl in MAIN:
            trace=by_controller[ctrl]
            line(ax,ctrl,trace['x_m'],trace[key],stepped=True)
        axes_style(ax,'Station (m)',PARAMETER_AXES[key])
    save(fig,out/f'{ident}_parameters.png',label+' · executed parameters')
    fig,axes=plt.subplots(2,2,figsize=(9,5.5))
    for ax,key in zip(axes.flat,BRIDGE_NAMES,strict=True):
        for ctrl in MAIN:
            group=actions[ctrl,ident,key]
            x=[float(r['start_x_m']) for r in group]
            gap=[float(r['absolute_gap']) if key=='np' else
                 100*abs(float(r['request'])/float(r['executed'])-1) for r in group]
            line(ax,ctrl,x,gap)
        axes_style(ax,'Station (m)','Absolute request gap (steps)' if key=='np' else 'Relative request gap (%)',
                   key)
    save(fig,out/f'{ident}_request_gap.png',label+' · request versus execution')


def entropy_progress(root, main_tqc):
    samples=[]
    for source in sorted((root/'preflight'/'frozen').glob('*/action_components.csv')):
        samples.extend([float(r[f'obs_{i}']) for i in range(20)] for r in table(source))
    if not samples:
        raise ValueError('The locked native probe observations are unavailable')
    probe=torch.as_tensor(np.asarray(samples),dtype=torch.float32).repeat((16,1))
    records=[]
    for step in (100,200,300,400,500,600):
        path=(main_tqc/'milestones'/f'episode_{step}.zip') if step<600 else main_tqc/'final_model.zip'
        agent=SB3_ALGORITHMS['tqc'].load(path,device='cpu')
        agent.policy.set_training_mode(False)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            _,log_probability=agent.actor.action_log_prob(probe)
        records.append(dict(episode=step,entropy_nats=float(-log_probability.mean()),observations=len(samples),
                            draws_per_observation=16,probe_seed=42,model_sha256=sha(path)))
    return records


def plot_training(out, roots, entropy):
    fig,axes=plt.subplots(2,3,figsize=(11.4,6.4))
    for a,run in roots.items():
        y=np.array([float(r['r']) for r in run_csv(run/'train_monitor.csv',True)])
        x=np.arange(1,len(y)+1)
        ax=axes.flat[0]
        ax.plot(x,y,color=STYLE[a][1],alpha=.18,lw=.55)
        line(ax,a,x[19:],np.convolve(y,np.ones(20)/20,mode='valid'))
        records=table(run/'training_logs'/'progress.csv')
        for i,k in enumerate(('train/critic_loss','train/actor_loss','train/ent_coef','train/ent_coef_loss'),1):
            data=[r for r in records if r.get(k)]
            if data:
                line(axes.flat[i],a,[int(r['time/episodes']) for r in data],[float(r[k]) for r in data])
    for ax,y in zip(axes.flat,('CarSim return (reward)', 'Critic loss', 'Actor loss',
                              'Entropy temperature α', 'Entropy coefficient loss')):
        axes_style(ax,'Episode',y)
    last=axes.flat[5]
    line(last,'tqc',[r['episode'] for r in entropy],[r['entropy_nats'] for r in entropy])
    axes_style(last,'Episode','Policy entropy (nats)','Common native probe observations')
    save(fig,out/'training.png','Native training return and optimizer logs')


def html_table(headers, rows):
    head=''.join(f'<th>{html.escape(str(x))}</th>' for x in headers)
    body=''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in r)+'</tr>' for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def training_exports(root, output, main_lock, ablation_lock):
    runs = [(a,root/'main'/a,m,'main') for a,m in main_lock['training'].items()]
    runs+= [(v,root/'ablation'/v,m,'ablation') for v,m in ablation_lock['training'].items()]
    summary=[]; safety=[]
    for label,folder,lock,phase in runs:
        manifest=read_json(folder/'manifest.json')
        if sha(folder/'manifest.json')!=lock['manifest_sha256']:
            raise ValueError('Training manifest differs from the native evaluation lock')
        evidence=manifest['training_data']
        stats=evidence['exposure_by_scenario']
        summary.append(dict(controller=label,phase=phase,algorithm=manifest['algorithm'],
                    seed=manifest['seed'],episodes=manifest['completed_episodes'],
                    attempted_episodes=sum(r['episodes'] for r in stats.values()),
                    decisions=evidence['collected_decisions'],gradient_updates=evidence['gradient_updates'],
                    qp_failures=sum(r['qp_failures'] for r in stats.values()),
                    safety_violations=sum(r['safety_abnormal_episodes'] for r in stats.values()),
                    model_sha256=manifest['final_model_sha256'],buffer_sha256=evidence['replay_buffer_sha256'],
                    case_schedule_sha256=manifest['evidence_sha256']['completion_schedule.json'],
                    contract=manifest['action_mapping_version']))
        dest=output/'training'/label
        dest.mkdir(parents=True)
        for name,source in [('episode_returns.csv',folder/'episode_returns.csv'),
                            ('optimizer_progress.csv',folder/'training_logs'/'progress.csv'),
                            ('case_exposure.csv',folder/'training_exposure.csv'),
                            ('action_audit.csv',folder/'training_action_audit.csv')]:
            if name=='action_audit.csv' and sha(source)!=lock['training_audit']:
                raise ValueError('The audited training action ledger changed')
            shutil.copyfile(source,dest/name)
        episodes=table(folder/'episode_returns.csv')
        for ident,c in stats.items():
            group=[r for r in episodes if r['scenario_id']==ident]
            safety.append(dict(phase='training',controller=label,scenario_id=ident,completed=c['completed'],
                               attempted=c['episodes'],qp_failures=c['qp_failures'],
                               legal=c['episodes']==c['completed'] and c['qp_failures']==0 and c['safety_abnormal_episodes']==0,
                               safety_violations=c['safety_abnormal_episodes'],
                               peak_measured_ay_mps2=max(float(r['peak_ay_mps2']) for r in group),
                               peak_measured_beta_deg=max(float(r['peak_beta_deg']) for r in group)))
    return summary,safety


def render(root, output):
    protocol=read_json(root/'protocol.json')
    main,main_lock,metrics=locked_rows(root,'main')
    ablation,ablation_lock,ablation_metrics=locked_rows(root,'ablation')
    judgments=read_json(main/'judgment.json')
    improvement=table(main/'improvement.csv')
    focus=table(main/'focus_diagnostics.csv')
    output.mkdir(parents=True,exist_ok=False)
    figures=output/'figures'; figures.mkdir()
    samples=output/'control_samples'; samples.mkdir()
    for name in ('protocol.json','preflight.csv','preflight_actions.csv','history_check.json'):
        shutil.copyfile(root/name,output/name)
    for name in ('metrics.csv','improvement.csv','focus_diagnostics.csv',
                 'parameter_event_timing.csv'):
        shutil.copyfile(main/name,output/name)
    write_table(output/'action_execution_metrics.csv',[
        dict(phase=phase,**r) for phase,folder in (('main',main),('ablation',ablation))
        for r in table(folder/'action_execution_metrics.csv')])
    trajectories=table(main/'parameter_trajectory.csv')+table(ablation/'parameter_trajectory.csv')
    write_table(output/'parameter_trajectory.csv',trajectories)
    write_table(output/'segment_metrics.csv',[{k:r[k] for k in (*IDENTITY,'peak1','mae1','rmse1','peak2','mae2','rmse2')}
                                             for r in metrics])
    training,safety=training_exports(root,output,main_lock,ablation_lock)
    write_table(output/'training_metrics.csv',training)
    safety.extend(dict(phase='replay',**{k:r[k] for k in (*IDENTITY,*SAFETY)}) for r in metrics+ablation_metrics)
    write_table(output/'safety_metrics.csv',safety)
    new=metrics+ablation_metrics
    abs_rows={r['scenario_id']:r for r in ablation_metrics if r['controller']=='absolute'}
    ablation_rows=[
        dict({k:r[k] for k in (*IDENTITY,'model_sha256',*LATERAL,*SAFETY)},
             variant='full' if r['controller']=='tqc' else r['controller'],
             budget_decisions=next(t['decisions'] for t in training if t['controller']==r['controller']),
             **{f'{k}_gain_vs_ablation_absolute_pct':100*(1-float(r[k])/float(abs_rows[r['scenario_id']][k]))
                if r[k] and abs_rows[r['scenario_id']][k] and float(abs_rows[r['scenario_id']][k])>0 else None
                for k in LATERAL})
        for r in new if r['controller'] in ABLATION]
    write_table(output/'ablation_results.csv',ablation_rows)
    ranks=case_rankings([{**r,**{k:float(r[k]) if r[k] else None for k in (*LATERAL,'rmse_heading_deg')}}
                         for r in metrics if r['controller'] in ALGORITHMS],2.)
    write_table(output/'algorithm_ranking_by_case.csv',ranks)
    ranking=dict(main_supported=sum(r['hypothesis_supported'] for r in ranks if r['metric'] in PRIMARY),
                 full_supported=sum(r['hypothesis_supported'] for r in ranks if r['metric'] in LATERAL),
                 first_counts={a:sum(r['metric'] in LATERAL and r['ranking'].startswith(a.upper()+' <')
                                     for r in ranks) for a in ALGORITHMS})
    ranked=[r for r in ranks if r['metric'] in LATERAL and all(r[a] is not None for a in ALGORITHMS)]
    ranking['mean_position']={a:sum(1+sum(r[b]<r[a] for b in ALGORITHMS)+
             .5*sum(b!=a and r[b]==r[a] for b in ALGORITHMS) for r in ranked)/len(ranked) for a in ALGORITHMS}
    selection=dict(judgments,formal_model_sha256=protocol['frozen_model_sha256'],
                   formal_model='frozen_tqc',models={r['controller']:{'sha256':r['model_sha256'],
                    'action_contract':r['contract'],'native_path':f'{r["phase"]}/{r["controller"]}/final_model.zip'}
                    for r in training})
    write_json(output/'model_selection.json',selection,exclusive=True)
    flows={}
    for r in new:
        trace=Path(r['trace'])
        if sha(trace)!=r['trace_sha256']:
            raise ValueError(f'Raw evaluation data changed: {trace}')
        flows[r['scenario_id'],r['controller']]=control_trace(trace)
        export_columns(trace,samples/f'{r["scenario_id"]}_{r["controller"]}.csv',NATIVE_FIELDS)
        copy_cpp(trace,output/'cpp_reports'/r['scenario_id']/r['controller'])
    cases=read_json(root/'contracts'/'full'/'study_lock.json')['cases']
    station={c['scenario_id']:c['bounds_m'] for c in cases.values()}
    case_list=sorted(abs_rows.values(),key=lambda r:(float(r['speed_kmh']),-float(r['road_mu'])))
    actions=defaultdict(list)
    for r in trajectories:
        actions[r['controller'],r['scenario_id'],r['parameter']].append(r)
    configure()
    cards=[]
    fig,axes=plt.subplots(3,2,figsize=(9.5,8.2))
    for ax,r in zip(axes.flat,case_list,strict=True):
        ident=r['scenario_id']
        caption=f'{float(r["speed_kmh"]):g} km/h · μ={float(r["road_mu"]):g}'
        plot_case(figures,ident,caption,{k:flows[ident,k] for k in MAIN},station[ident],actions)
        for ctrl in ABLATION:
            trace=flows[ident,ctrl]
            line(ax,ctrl,trace['x_m'],trace['ey_m'])
        axes_style(ax,'Station (m)','Lateral error (m)',caption)
        images=''.join(f'<figure><img src="figures/{ident}_{key}.png" alt="{caption} {key}"></figure>'
                       for key in ('tracking','parameters','request_gap'))
        cpp=' · '.join(f'<a href="cpp_reports/{ident}/{ctrl}/report.html">{STYLE[ctrl][0]}</a>' for ctrl in MAIN)
        cards.append(f'<section><h3>{caption}</h3><p>{cpp}</p>{images}</section>')
    save(fig,figures/'ablation.png','Matched TQC action mapping ablation')
    entropy=entropy_progress(root,root/'main'/'tqc')
    write_table(output/'tqc_policy_entropy.csv',entropy)
    plot_training(figures,{a:root/'main'/a for a in ALGORITHMS},entropy)
    integrity=dict(base_commit=protocol['base_commit'],solver_sha256=protocol['solver_sha256'],
                   bridge_sha256=protocol['bridge_sha256'],frozen_model_sha256=protocol['frozen_model_sha256'],
                   dataset_sha256=protocol['dataset_sha256'],baseline_map_sha256=protocol['baseline_map_sha256'],
                   training_config_sha256=protocol['training_config_sha256'],
                   protocol_sha256=sha(root/'protocol.json'),preflight_sha256=sha(root/'preflight_lock.json'),
                   entropy_probe_sha256={p.parent.name:sha(p) for p in
                       sorted((root/'preflight'/'frozen').glob('*/action_components.csv'))},
                   source_file_sha256={f:sha256(Path(f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                                       for f in SOURCE_FILES},
                   native_cases={sig:{k:c[k] for k in ('scenario_id','simfile_sha256','parsfile_sha256','config_chain_sha256')}
                                 for sig,c in cases.items()},
                   evaluation_locks={phase:sha(root/f'evaluation_{phase}'/'evaluation_lock.json') for phase in ('main','ablation')})
    write_json(output/'source_integrity.json',integrity,exclusive=True)
    accepted=[a.upper() for a,o in judgments['algorithms'].items() if o['accepted']]
    worst=read_json(main/'worst_cases.json')
    write_json(output/'summary.json',dict(accepted=accepted,formal_model='frozen_tqc',ranking=ranking,training=training,
               worst=worst,conditions=len(case_list),scope='Six original physical cases, seed 42'),exclusive=True)
    build_html(output,accepted,training,focus,ranking,improvement,cards,safety,metrics,ablation_rows)
    verify_links(output)


def build_html(output, accepted, training, focus, ranking, improvement, cards, safety, metrics, ablation):
    keys=('speed_kmh','road_mu','wave')
    primary={}
    for row in focus:
        group=tuple(row[k] for k in keys)
        primary.setdefault(group,{})[row['controller']]=row
    focal_rows=[]
    for (speed,mu,wave),rows in primary.items():
        for ctrl in MAIN:
            r=rows[ctrl]
            focal_rows.append((f'{float(speed):g} / {float(mu):g}',wave,STYLE[ctrl][0],
                               f'{float(r["peak_m"]):.4f}',f'{float(r["mae_m"]):.4f}',
                               f'{float(r["peak_gain_pct"]):+.2f}%' if r['peak_gain_pct'] else '—',
                               f'{float(r["mae_gain_pct"]):+.2f}%' if r['mae_gain_pct'] else '—',
                               f'{100*float(r["max_axis_boundary_clip_fraction"]):.1f}%',
                               f'{100*float(r["max_axis_unused_request_fraction"]):.1f}%'))
    worst=[]
    for ctrl in ALGORITHMS:
        regressions=[r for r in improvement if r['controller']==ctrl and r['gain_pct']]
        row=min(regressions,key=lambda r:float(r['gain_pct']))
        worst.append(f'{STYLE[ctrl][0]} 最大横向退化出现在 {float(row["speed_kmh"]):g} km/h、'
                     f'μ={float(row["road_mu"]):g} 的 {row["metric"]}，变化 {float(row["gain_pct"]):+.2f}%。')
    train_table=html_table(('组别','回合','决策','梯度更新','QP 失败','安全超限回合'),
        [(STYLE[r['controller']][0],r['episodes'],r['decisions'],r['gradient_updates'],r['qp_failures'],
          r['safety_violations']) for r in training])
    focus_table=html_table(('km/h / μ','区段','策略','Peak (m)','MAE (m)','Peak 改善','MAE 改善',
                            '最高轴裁剪率','最高轴未执行请求率'),focal_rows)
    def n(row,key,n_digits=4):
        return f'{float(row[key]):.{n_digits}f}' if row[key] else '—'

    ordered=sorted(metrics,key=lambda r:(float(r['speed_kmh']),-float(r['road_mu']),MAIN.index(r['controller'])))
    full_table=html_table(('km/h / μ','策略','Peak (m)','MAE (m)','RMSE (m)','|Ay|max (m/s²)',
                          '|Beta|max (°)','QP 失败','转向速率 RMS (°/s)'),
        [(f'{float(r["speed_kmh"]):g} / {float(r["road_mu"]):g}',STYLE[r['controller']][0],
          *(n(r,key) for key in ('peak_y_m','mae_y_m','rmse_y_m')),
          n(r,'peak_measured_ay_mps2',2),n(r,'peak_measured_beta_deg',2),r['qp_failures'],
          n(r,'steering_rate_rms_degps',2)) for r in ordered])
    hardest=next(r['scenario_id'] for r in metrics if float(r['speed_kmh'])==80.)
    statistics=table(output/'action_execution_metrics.csv')
    def first_wave(controller,parameter):
        return next(r for r in statistics if r['controller']==controller and r['scenario_id']==hardest
                    and r['parameter']==parameter and r['window']=='wave1')

    before=float(first_wave('frozen_tqc','q_y')['request_execution_gap_fraction'])
    after=float(first_wave('tqc','q_y')['request_execution_gap_fraction'])
    clipped=float(first_wave('tqc','np')['boundary_clip_fraction'])
    worst_next=next(r for r in improvement if r['controller']=='tqc' and float(r['road_mu'])==.6 and r['metric']=='peak2')
    mechanism=(f'80 km/h 首段中，Qy 的请求与执行不一致比例从 {before:.1%} 变为 {after:.1%}，'
               f'增量 TQC 的 Np 边界裁剪率为 {clipped:.1%}。70 km/h 低附着第二段 Peak 从 '
               f'{float(worst_next["baseline_m"]):.4f} m 变为 {float(worst_next["candidate_m"]):.4f} m。')
    variant_rows=[]
    for ctrl in ABLATION:
        chosen=[r for r in ablation if r['controller']==ctrl]
        both=0
        for row in chosen:
            gain=[row[f'{metric}_gain_vs_ablation_absolute_pct'] for metric in ('peak1','mae1','peak2','mae2')]
            both+=int(all(g is not None and g>1e-9 for g in gain))
        variant_rows.append((STYLE[ctrl][0],int(chosen[0]['budget_decisions']),
                             sum(r['legal']=='True' for r in chosen),both,
                             f'{max(float(r["peak_y_m"]) for r in chosen if r["peak_y_m"]):.4f}'))
    ablation_table=html_table(('TQC 动作映射','真实决策','安全完赛工况','两段 Peak 和 MAE 同降工况',
                               '最大全程 Peak (m)'),variant_rows)
    ranking_table=html_table(('增量算法','第一项数','平均名次'),
        [(STYLE[a][0],ranking['first_counts'][a],f'{ranking["mean_position"][a]:.2f}')
         for a in sorted(ALGORITHMS,key=ranking['mean_position'].get)])
    links=' · '.join(f'<a href="{x.name}">{x.name}</a>' for x in sorted(output.iterdir()) if x.suffix in ('.csv','.json'))
    coverage=sum(str(r['legal'])=='True' for r in safety if r['phase']=='replay')
    lines=''.join(f'<li>{line}</li>' for line in worst)
    verdict='、'.join(accepted) if accepted else '无'
    content=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>六工况速率感知增量式 TQC-MPC</title>
<style>body{{max-width:1120px;margin:2rem auto;padding:0 1.3rem;color:#202326;background:white;font:17px/1.6 "Times New Roman","Microsoft YaHei",serif}}img{{width:100%;height:auto}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse}}td,th{{border-bottom:1px solid #d8dbe0;padding:.4rem .65rem;text-align:right;white-space:nowrap}}figure{{margin:.4rem 0 1rem}}a{{color:#185287}}footer{{margin:2rem 0}}</style>
<body><h1>六工况速率感知增量式 TQC-MPC</h1>
<h2>验收结果</h2><p>通过预定横向与安全全部验收的增量策略为 {verdict}。正式模型采用原冻结 TQC。
三算法严格顺序成立 {ranking["main_supported"]}/36 项主要指标、{ranking["full_supported"]}/54 项完整横向指标。
{coverage}/42 次正式与消融回放通过完赛、Ay、Beta 与 QP 检查。<a href="model_selection.json">模型与判据逐项记录</a></p>
<h2>动作映射与试验条件</h2><p>原策略以冻结中心生成绝对目标并按原速率执行。新增模式以当前执行参数为基准，
Np 按 a×2 舍入到原网格，三项权重乘以 exp(a·ln(1.08))。请求超出上下界时执行值取边界。
0.04 s MPC、0.08 s 决策周期、20 维观测、v2 奖励以及联合时域 pilot 的算法设置一致。
验收使用六个原生工况和 seed 42。<a href="protocol.json">试验协议</a></p>
<h2>重点区段 Peak 与 MAE</h2>{focus_table}<p>{mechanism}</p><ul>{lines}</ul>
<p><a href="segment_metrics.csv">两段误差全表</a> · <a href="improvement.csv">相对冻结 TQC 的完整差异</a> ·
<a href="action_execution_metrics.csv">按区段计算的裁剪和请求差距</a> ·
<a href="parameter_event_timing.csv">峰值前的执行时机</a> · <a href="safety_metrics.csv">安全台账</a></p>
<h2>训练回报与优化器日志</h2>{train_table}<figure><img src="figures/training.png" alt="CarSim return and optimized losses"></figure>
<h2>六工况实际横向误差与参数执行</h2>{full_table}{''.join(cards)}
<h2>三算法横向排名</h2>{ranking_table}
<p><a href="algorithm_ranking_by_case.csv">54 项横向误差及 6 项航向误差的逐工况排名</a></p>
<h2>动作映射消融</h2><p>同预算从独立初始化训练绝对动作、仅 Np 增量和仅权重增量三组。
四维增量使用主实验 TQC，所有回合配额、采样和 seed 一致。<a href="ablation_results.csv">消融逐工况指标</a></p>
{ablation_table}<figure><img src="figures/ablation.png" alt="Six-case TQC action mapping ablation"></figure>
<footer><h2>数据与代码来源</h2><p>{links}</p></footer></body></html>'''
    (output/'index.html').write_text(content,encoding='utf-8')


def archive(output, published):
    target=published/output.name
    target.mkdir(parents=True,exist_ok=False)
    copy_report(output,target)
    seal(target)
    latest=published/'latest.json'
    previous=read_json(latest)
    entry=dict(report_id=output.name,status='verified',html=f'{output.name}/index.html',
               archive_source=f'{output.name}/source_integrity.json')
    write_json(latest,previous|entry|dict(previous_verified=previous['report_id'],latest_rate_aware=entry))
    index=published/'report_index.csv'
    import subprocess
    current=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    row={k:entry[k] for k in ('report_id','status','html')}|{'source_git_commit':current}
    write_table(index,[row,*table(index)])
    readme=published/'README.md'
    with readme.open('a',encoding='utf-8') as fp:
        fp.write(f'\n速率感知增量式动作与 TQC 消融的[核验报告]({output.name}/index.html)。\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--publication',type=Path)
    args=parser.parse_args()
    render(args.run.resolve(strict=True),args.output)
    if args.publication:
        archive(args.output,args.publication)
