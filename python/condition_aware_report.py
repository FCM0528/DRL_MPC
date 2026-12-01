"""Render the sealed condition-aware residual TQC study and publish native samples."""
import argparse
import html
from pathlib import Path
import shutil
import subprocess

import numpy as np
import matplotlib.pyplot as plt

from condition_aware_evaluate import LATERAL, verified_runs
from condition_aware_experiment import ACTION_NAMES, restore
from dataset_manager import read_json, sha, write_json
from joint_horizon_report import FIXED_TRACE
from publish_report import CONTROL_FIELDS, copy_report, export_columns, public_index, seal, table, write_table
from report import case_rankings, control_trace, run_csv
from scenario_sets import describe_case


MAIN = ('weak','neutral','ddpg','td3','C')
ABLATION = ('A','B','C')
LABELS = dict(weak='Weak MPC',neutral='Neutral MPC',strong='Strong MPC',ddpg='DDPG',td3='TD3',
              A='Frozen TQC',B='Fine-tuned TQC',C='Residual TQC',reference='Reference')
COLORS = dict(weak='#575b61',neutral='#38662e',strong='#1b6e72',ddpg='#3f71a9',td3='#c45836',
              A='#6b68a3',B='#27757a',C='#891444',reference='#16191d')
NATIVE_FIELDS = (*CONTROL_FIELDS,'vx_mps','vy_mps','psi_rad','e_course_rad','yaw_rate_radps',
                 'reference_curvature_inv_m','action_q_y_normalized','action_q_psi_normalized',
                 'action_r_delta_normalized')


def draw(ax, controls, data, key, *, scale=1., bounds=None, ylabel=None):
    for i,name in enumerate(controls):
        trace=data[name]
        x=trace['x_m']
        selected=np.ones(len(x),bool) if bounds is None else (x>=bounds[0])&(x<=bounds[1])
        line='-' if name in ('weak','neutral','strong') else ('--','-.',':')[i%3]
        ax.plot(x[selected],scale*trace[key][selected],line,color=COLORS[name],linewidth=1.12,
                label=LABELS[name])
    ax.set(xlabel='Station (m)',ylabel=ylabel or key)
    ax.grid(alpha=.2)


def save(fig, path, caption):
    fig.suptitle(caption,fontsize=12)
    handles,labels=fig.axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=min(5,len(handles)),
                   fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,0,1,.85))
    fig.savefig(path,dpi=155)
    plt.close(fig)


def case_figures(folder, case, traces, components):
    ident=case['scenario_id']
    caption=f'{case["speed_kmh"]:g} km/h, mu={case["road_mu"]:g}'
    ref=np.array([[float(v) for v in r.split(',')[:2]]
                  for r in describe_case(case['simfile'])['reference_table'][1:-1]])
    fig,axes=plt.subplots(2,2,figsize=(9.0,5.5))
    axes[0,0].plot(ref[:,0],ref[:,1],color=COLORS['reference'],linewidth=1.2,label='Reference')
    for ax,(key,scale,label) in zip(axes.flat,(('y_m',1,'Y (m)'),('ey_m',1,'Lateral error (m)'),
                                      ('epsi_rad',180/np.pi,'Heading error (deg)'),
                                      ('actual_steer_rad',180/np.pi,'Wheel angle (deg)')),strict=True):
        draw(ax,MAIN,traces,key,scale=scale,ylabel=label)
    save(fig,folder/f'{ident}_tracking.png',caption)
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.2))
    for i,ax in enumerate(axes):
        draw(ax,MAIN,traces,'ey_m',bounds=case['bounds_m'][i:i+2],ylabel='Lateral error (m)')
        ax.set_title(f'Wave {i+1}')
    save(fig,folder/f'{ident}_waves.png',caption)
    fig,axes=plt.subplots(2,2,figsize=(9.0,5.5))
    for ax,key in zip(axes.flat,ACTION_NAMES,strict=True):
        draw(ax,MAIN,traces,key)
    save(fig,folder/f'{ident}_parameters.png',caption+' | applied parameters')
    fig,axes=plt.subplots(2,2,figsize=(9.0,5.4))
    x=np.array([float(r['x_m']) for r in components])
    for ax,k in zip(axes.flat,ACTION_NAMES,strict=True):
        for prefix,label,style in (('delta','Before gate','--'),('effective','After gate and clipping','-')):
            ax.plot(x,[float(r[f'{prefix}_{k}']) for r in components],style,linewidth=1,label=label)
        ax.set(xlabel='Station (m)',ylabel=k,ylim=(-.26,.26))
        ax.grid(alpha=.2)
    save(fig,folder/f'{ident}_residual.png',caption+f' | gate {case["gate"]:g}')


def stage_rows(root, plan, seed):
    folder=root/f'evaluation_seed{seed}'
    locked=read_json(folder/'replay_lock.json')
    runs=verified_runs(root,seed,plan)
    if (locked['protocol_sha256']!=sha(root/'protocol.json') or
            any(sha(folder/k)!=v for k,v in locked['evidence_sha256'].items()) or
            any(sha(p/'manifest.json')!=locked['training_sha256'][a] for a,(p,_) in runs.items())):
        raise ValueError('Evaluation, protocol or online record changed')
    return folder,runs,table(folder/'policy_replay_metrics.csv')


def copy_cpp(trace, folder):
    folder.mkdir(parents=True)
    for asset in trace.parent.iterdir():
        if asset.suffix=='.svg':
            shutil.copyfile(asset,folder/asset.name)
    report=trace.with_name('report.html')
    (folder/'report.html').write_text(public_index(report,report.read_text(encoding='utf-8')),encoding='utf-8')


def plot_training(output, runs):
    fig,axes=plt.subplots(2,2,figsize=(9,5.6))
    for arm,(folder,_) in runs.items():
        rewards=run_csv(folder/'train_monitor.csv',True)
        y=np.array([float(r['r']) for r in rewards])
        x=np.arange(1,len(y)+1)
        axes[0,0].plot(x,y,color=COLORS[arm],alpha=.32,linewidth=.55)
        axes[0,0].plot(x[19:],np.convolve(y,np.ones(20)/20,'valid'),color=COLORS[arm],label=LABELS[arm])
        progress=table(folder/'training_logs'/'progress.csv')
        for ax,key in zip((axes[0,1],*axes[1]),('train/actor_loss','train/critic_loss','train/ent_coef'),strict=True):
            records=[r for r in progress if r.get(key)]
            ax.plot([float(r['time/episodes']) for r in records],[float(r[key]) for r in records],
                    color=COLORS[arm],linewidth=1)
    for ax,label in zip(axes.flat,('CarSim episode return','Actor loss','Critic loss','Entropy coefficient'),strict=True):
        ax.set(xlabel='Completed episode',ylabel=label)
        ax.grid(alpha=.2)
    save(fig,output/'training.png','Matched online CarSim budget on the three difficult cases')


def export_development(root, output, status):
    native=root/'independent'
    destination=output/'independent'
    destination.mkdir()
    for name,digest in status['evidence_sha256'].items():
        if sha(native/name)!=digest:
            raise ValueError('Independent validation evidence changed')
        shutil.copyfile(native/name,destination/name)
    rows=table(native/'policy_metrics.csv')
    cases={k:v for k,v in read_json(native/'calibration.json')['cases'].items() if v['fixed_legal']}
    fig,axes=plt.subplots(1,len(cases),figsize=(3.7*len(cases),3.2),squeeze=False)
    for ax,(ident,group) in zip(axes.flat,cases.items(),strict=True):
        traces={}
        for row in (r for r in rows if r['scenario_id']==ident):
            trace,components=Path(row['trace']),Path(row['components'])
            if sha(trace)!=row['trace_sha256'] or sha(components)!=row['components_sha256']:
                raise ValueError('Independent native playback changed')
            arm=row['controller']
            traces[arm]=control_trace(trace)
            export_columns(trace,destination/f'{ident}_{arm}.csv',NATIVE_FIELDS)
            write_table(destination/f'{ident}_{arm}_actions.csv',
                        [{k:v for k,v in r.items() if not k.startswith('obs_')} for r in table(components)])
        draw(ax,('A','C'),traces,'ey_m',ylabel='Lateral error (m)')
        ax.set_title(f'{group["speed_kmh"]:g} km/h · mu {group["road_mu"]:g} · gate {group["gate"]:g}')
    save(fig,output/'figures'/'development_transitions.png','Independent Browser-native development points')


def render(root, output):
    root,output=root.resolve(strict=True),output.resolve()
    plan,_,baseline,base_model,reference,cases=restore(root)
    evaluated,runs,metrics=stage_rows(root,plan,plan['seed'])
    result=read_json(evaluated/'judgment.json')
    output.mkdir(parents=True,exist_ok=False)
    files=('protocol.json','history_check.json','zero_initial_parity.csv','intervention_results.csv','independent_validation.json')
    for name in files:
        if (root/name).is_file():
            shutil.copyfile(root/name,output/name)
    shutil.copyfile(root/'interventions'/'protocol.json',output/'intervention_protocol.json')
    for name in ('protected_case_parity.csv','hard_case_improvement.csv','residual_action_metrics.csv',
                 'residual_value_diagnostics.csv','policy_replay_metrics.csv'):
        target='checkpoint_metrics.csv' if name=='policy_replay_metrics.csv' else name
        shutil.copyfile(evaluated/name,output/target)
    events=table(root/'parameter_event_audit.csv')+table(evaluated/'final_parameter_events.csv')
    write_table(output/'parameter_event_audit.csv',events)
    if (root/'evaluation_seed43'/'replay_lock.json').is_file():
        confirm,_,_=stage_rows(root,plan,43)
        for name in ('hard_case_improvement.csv','protected_case_parity.csv','judgment.json'):
            shutil.copyfile(confirm/name,output/('seed43_'+name))
    figures=output/'figures'; figures.mkdir()
    sample_dir=output/'control_samples'; sample_dir.mkdir()
    decisions_dir=output/'action_components'; decisions_dir.mkdir()
    cpp=output/'cpp_reports'
    rank_input=[]; comparisons=[]; native_inventory=[]; cards=[]
    ablation,ab_axes=plt.subplots(3,2,figsize=(9.4,8.2))
    appendix,appendix_axes=plt.subplots(3,2,figsize=(9.4,8.2))
    for sig,case in sorted(cases.items(),key=lambda item:(item[1]['speed_kmh'],-item[1]['road_mu'])):
        # Figure slots follow physical speed then friction, never model ranking.
        index=len(cards); ident=case['scenario_id']
        current=baseline['cases'][sig]
        stages={a:next(r for r in metrics if r['arm']==a and r['physical_signature']==sig and r['stage']=='600')
                for a in ('B','C')}
        suite={'A':reference[sig,'tqc'],'ddpg':reference[sig,'ddpg'],'td3':reference[sig,'td3'],**stages}
        suite.update({k:t['metrics'] for k,t in current['baselines'].items()})
        series={}; links=[]
        for ctrl,metrics_row in suite.items():
            raw=Path(metrics_row['trace'])
            if sha(raw)!=metrics_row['trace_sha256']:
                raise ValueError('Native final replay trace changed')
            series[ctrl]=control_trace(raw)
            fixed=ctrl in ('strong','neutral','weak')
            compact=sample_dir/f'{ident}_{ctrl}.csv'
            export_columns(raw,compact,FIXED_TRACE if fixed else NATIVE_FIELDS)
            native_inventory.append(dict(scenario_id=ident,controller=ctrl,raw_sha256=sha(raw),
                                         archived=compact.relative_to(output).as_posix(),archived_sha256=sha(compact)))
            metadata=dict(scenario_id=ident,speed_kmh=case['speed_kmh'],road_mu=case['road_mu'],
                          controller=ctrl,model_sha256=metrics_row.get('model_sha256',''))
            comparisons.append(metadata|{k:metrics_row[k] for k in (*LATERAL,'rmse_heading_deg',
                        'peak_measured_ay_mps2','peak_measured_beta_deg','steering_rate_rms_degps','qp_failures','legal','distance_m')})
            if ctrl in ('ddpg','td3','C'):
                rank_input.append(dict(metadata,controller='tqc' if ctrl=='C' else ctrl,
                                       legal=str(metrics_row['legal']),
                                       **{k:float(metrics_row[k]) if metrics_row[k] not in ('',None) else None
                                          for k in (*LATERAL,'rmse_heading_deg')}))
            if ctrl in ('A','B','C','strong'):
                holder=cpp/ident/ctrl
                copy_cpp(raw,holder)
                if ctrl!='strong':
                    links.append(f'<a href="cpp_reports/{ident}/{ctrl}/report.html">{LABELS[ctrl]}</a>')
        components=Path(stages['C']['components'])
        if sha(components)!=stages['C']['components_sha256']:
            raise ValueError('Residual action audit changed')
        rows=table(components)
        write_table(decisions_dir/f'{ident}.csv',[{k:v for k,v in r.items() if not k.startswith('obs_')} for r in rows])
        case_figures(figures,case,series,rows)
        for axes,controllers in ((ab_axes,ABLATION),(appendix_axes,('strong','C'))):
            ax=axes.flat[index]
            draw(ax,controllers,series,'ey_m',ylabel='Lateral error (m)')
            ax.set_title(f'{case["speed_kmh"]:g} km/h · mu {case["road_mu"]:g}')
        caption=f'{case["speed_kmh"]:g} km/h，μ={case["road_mu"]:g}'
        imgs=''.join(f'<img src="figures/{ident}_{suffix}.png" alt="{suffix}">' for suffix in
                     ('tracking','waves','parameters','residual'))
        cards.append(f'<section><h2>{caption}</h2><p>{" · ".join(links)}</p>{imgs}</section>')
    save(ablation,figures/'tqc_ablation.png','Frozen, fine-tuned and residual TQC')
    save(appendix,figures/'strong_appendix.png','Strong MPC and residual TQC')
    (output/'strong_appendix.html').write_text('<!doctype html><meta charset="utf-8"><h1>Strong MPC 附录</h1>'
             '<img src="figures/strong_appendix.png" alt="Strong MPC">',encoding='utf-8')
    plot_training(figures,runs)
    write_table(output/'metrics.csv',[r for r in comparisons if r['controller']!='strong'])
    write_table(output/'strong_appendix_metrics.csv',[r for r in comparisons if r['controller']=='strong'])
    write_table(output/'control_samples.csv',native_inventory)
    intervention_rows=table(root/'intervention_results.csv')
    intervention_dir=output/'intervention_samples'; intervention_dir.mkdir()
    for row in intervention_rows:
        source=Path(row['trace'])
        if sha(source)!=row['trace_sha256']:
            raise ValueError('Diagnostic trajectory changed')
        export_columns(source,intervention_dir/f'{row["scenario_id"]}_{row["name"]}.csv',NATIVE_FIELDS)
    training=[]
    for arm,(folder,m) in runs.items():
        initialized=m['training_data']
        training.append(dict(arm=arm,episodes=m['completed_episodes'],seed=m['seed'],
                decisions=initialized['collected_decisions'],updates=initialized['gradient_updates'],
                final_model_sha256=m['final_model_sha256'],case_schedule_sha256=m['evidence_sha256']['completion_schedule.json'],
                qp_failures=sum(r['qp_failures'] for r in initialized['exposure_by_scenario'].values()),
                safety_abnormal_episodes=sum(r['safety_abnormal_episodes'] for r in initialized['exposure_by_scenario'].values()),
                new_optimizer=not m['optimizer_reused'],new_replay_pool=m['initial_replay_size']==0))
        shutil.copyfile(folder/'episode_returns.csv',output/f'{arm}_episode_returns.csv')
        shutil.copyfile(folder/'training_logs'/'progress.csv',output/f'{arm}_training_loss.csv')
    write_table(output/'training_summary.csv',training)
    ranked=case_rankings(rank_input,2.)
    for row in ranked:
        row['residual_tqc']=row.pop('tqc')
        row['ranking']=row['ranking'].replace('TQC','Residual TQC')
    write_table(output/'algorithm_ranking_by_case.csv',ranked)
    all_lateral=[r for r in ranked if r['metric'] in LATERAL]
    ordering=dict(primary_passed=sum(r['hypothesis_supported'] for r in ranked if r['metric'] in LATERAL[:6]),
                  all_passed=sum(r['hypothesis_supported'] for r in all_lateral),
                  residual_first=sum(r['tqc_first'] for r in all_lateral))
    c_v_b=[]; both={}
    for sig,case in cases.items():
        rows={a:next(r for r in metrics if r['arm']==a and r['physical_signature']==sig and r['stage']=='600')
              for a in ('B','C')}
        for k in LATERAL:
            b,c=(float(rows[a][k]) if rows[a][k] else None for a in ('B','C'))
            c_v_b.append(dict(scenario_id=case['scenario_id'],speed_kmh=case['speed_kmh'],road_mu=case['road_mu'],
                              metric=k,finetune_m=b,residual_m=c,residual_gain_pct=100*(1-c/b) if b and c is not None else None))
        for arm,row in rows.items():
            compare=reference[sig,'tqc']
            both[arm]=both.get(arm,0)+int(all(row[k] and float(row[k])<float(compare[k]) for k in ('peak1','peak2','mae1','mae2')))
    write_table(output/'residual_vs_finetune.csv',c_v_b)
    worst={}
    for control in ('A','B','C','ddpg','td3'):
        measured=[r for r in comparisons if r['controller']==control and r['peak_y_m'] not in ('',None)]
        row=max(measured,key=lambda r:float(r['peak_y_m']))
        worst[LABELS[control]]={k:row[k] for k in ('scenario_id','speed_kmh','road_mu',*LATERAL)}
    independent=read_json(root/'independent_validation.json') if (root/'independent_validation.json').exists() else {}
    if independent.get('cases'):
        export_development(root,output,independent)
    write_json(output/'summary.json',dict(judgment=result,training=training,ranking=ordering,both_waves_improved=both,
               worst_cases_by_full_peak=worst,
               independent_validation=bool(independent.get('completed',False)),
               scope='Six-case training diagnostic with separate independent development replays'
                     if independent.get('cases') else 'Six-case training diagnostic',formal_adoption=False))
    write_json(output/'archive_source.json',dict(source_git_commit=subprocess.check_output(
               ['git','rev-parse','HEAD'],text=True).strip(),frozen_base_sha256=sha(base_model),
               protocol_sha256=sha(root/'protocol.json'),evaluation_sha256=sha(evaluated/'replay_lock.json')))
    links=' · '.join(f'<a href="{p.name}">{html.escape(p.name)}</a>' for p in sorted(output.iterdir())
                     if p.suffix in ('.csv','.json'))
    hard=table(evaluated/'hard_case_improvement.csv')
    focus_rows=[]
    for _,case in cases.items():
        wave=case['focus_wave']
        if not wave:
            continue
        for metric in (f'peak{wave}',f'mae{wave}'):
            fine,residual=(next(r for r in hard if r['arm']==arm and r['scenario_id']==case['scenario_id']
                               and r['metric']==metric) for arm in ('B','C'))
            focus_rows.append(f'<tr><td>{case["speed_kmh"]:g} / {case["road_mu"]:g}</td><td>{metric}</td>'
                              f'<td>{float(residual["reference_m"]):.4f}</td><td>{float(fine["measured_m"]):.4f}</td>'
                              f'<td>{float(residual["measured_m"]):.4f}</td><td>{float(residual["gain_pct"]):+.2f}%</td></tr>')
    focus_table=('<table><thead><tr><th>km/h / μ</th><th>指标</th><th>冻结 TQC (m)</th><th>微调 TQC (m)</th>'
                 '<th>残差 TQC (m)</th><th>残差相对冻结策略改善率</th></tr></thead><tbody>'
                 +''.join(focus_rows)+'</tbody></table>')
    images='<img src="figures/tqc_ablation.png" alt="TQC ablation"><img src="figures/training.png" alt="Training and losses">'
    if independent.get('cases'):
        images += ('<h2>独立过渡工况</h2><p><a href="independent/transitions.csv">工况差异</a> · '
                   '<a href="independent/policy_metrics.csv">安全与跟踪指标</a></p>'
                   '<img src="figures/development_transitions.png" alt="Independent CarSim replays">')
    content=('<!doctype html><meta charset="utf-8"><title>CarSim 工况感知残差 TQC</title>'
             '<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto}img{max-width:100%}'
             'table{border-collapse:collapse}th,td{border-bottom:1px solid #ccd2d5;padding:.45rem;text-align:right}</style>'
             '<h1>六工况物理门控残差 TQC</h1><p>600 回合 final，六工况训练内诊断。三保护工况未进入残差训练。</p>'
             f'<p>残差验收 {"通过" if result["residual_accepted"] else "未通过"}。'
             f'预定三算法顺序在六项主要指标中成立 {ordering["primary_passed"]}/36，'
             f'在九项完整指标中成立 {ordering["all_passed"]}/54。残差 TQC 有 {ordering["residual_first"]}/54 项排名第一。</p>'
             f'{focus_table}<p>{links}</p><p><a href="strong_appendix.html">Strong MPC 附录</a></p>{images}{"".join(cards)}')
    (output/'index.html').write_text(content,encoding='utf-8')


def archive(source, published):
    destination=published/source.name
    destination.mkdir(parents=True,exist_ok=True)
    copy_report(source,destination)
    seal(destination)
    latest=published/'latest.json'
    previous=read_json(latest)
    entry=dict(report_id=source.name,status='verified',html=f'{source.name}/index.html',
               archive_source=f'{source.name}/archive_source.json')
    if previous['report_id']!=source.name:
        previous.update(entry|{'previous_verified':previous['report_id']})
    write_json(latest,previous|{'latest_condition_aware_tqc':entry})
    commit=read_json(source/'archive_source.json')['source_git_commit']
    index=published/'report_index.csv'
    row={k:entry[k] for k in ('report_id','status','html')}|{'source_git_commit':commit}
    write_table(index,[row,*(r for r in table(index) if r['report_id']!=source.name)])
    readme=published/'README.md'
    current=readme.read_text(encoding='utf-8')
    link=f'工况感知残差 TQC 与同预算微调的[核验报告]({source.name}/index.html)。'
    if link not in current:
        readme.write_text(current+'\n'+link+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--publication',type=Path)
    args=parser.parse_args()
    render(args.run,args.output)
    if args.publication:
        archive(args.output,args.publication)
