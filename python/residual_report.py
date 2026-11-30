"""Build the residual adaptation report from sealed native evidence."""
import argparse
import html
from pathlib import Path
import shutil
import subprocess

import numpy as np

from dataset_manager import read_json, sha, write_json
from fast_adaptation import response_decisions
from multi_case import load_study, parameter_point
from publish_report import CONTROL_FIELDS, copy_report, export_columns, publish, seal, table, write_table
from report import case_rankings, control_trace, render_all6
from residual_adaptation import PRIMARY, SECONDARY, WEIGHTS, identity
from residual_campaign import score, verified_rows
from scenario import resolve_config_value


AUDITS = ('np_reward_scale_audit.csv','low_grip_transition.csv','low_grip_intervention.csv',
          'low_grip_intervention_states.csv','formal_vs_historical_3000.csv')
EXPERIMENTS = {'initialization_ablation.csv':('A','B','B_fixed16','C'),
               'td3_decay_comparison.csv':('constant','late_decay_v1'),
               'tqc_quantile_ablation.csv':('drop1','drop2','drop3')}


def sealed_pilot_rows(study):
    replay=study.parent/'replay'/'policy_replay_metrics.csv'
    sealed=replay.with_name('replay_lock.json')
    if not sealed.is_file():
        return None
    evidence=read_json(sealed)
    if (evidence['policy_replay_metrics_sha256']!=sha(replay) or
            evidence['study_lock_sha256']!=sha(study)):
        raise ValueError(f'Pilot evidence changed: {study.parent.name}')
    return table(replay)


def range_rows(root, prior_report):
    audit={ (r['scenario_id'],r['arm']):r for name in ('B','B_fixed16','C')
           if (root/name/'np_range_audit.csv').is_file() for r in table(root/name/'np_range_audit.csv')}
    hist={r['scenario_id']:r for r in table(prior_report/'scenario_horizon_config.csv')}
    saturation={(r['scenario_id'],r['algorithm']):r for r in table(prior_report/'policy/action_diagnostics.csv')
                if r['tuning']=='np'}
    prior_scan=table(prior_report/'np_nc_joint_sweep.csv')+table(prior_report/'np_nc_local_search.csv')
    enriched=[]
    for (sid,_),row in audit.items():
        result=dict(row,old_np_min=hist[sid]['np_min'],old_np_max=hist[sid]['np_max'],
                    **{a+'_a_np_saturation':saturation[sid,a]['requested_saturated_fraction']
                       for a in ('ddpg','td3','tqc')})
        for edge in ('np_min','np_max'):
            records=[r for r in prior_scan if r['scenario_id']==sid and r['nc']==row['nc'] and r['np']==row[edge]]
            result[edge+'_prior_records']=len(records)
            result[edge+'_prior_legal_records']=sum(r['legal']=='True' for r in records)
        enriched.append(result)
    return enriched


def ramp_rows(lock, bases):
    measured=[]
    for signature, item in bases['cases'].items():
        prior=lock['cases'][signature]
        points={role:parameter_point(fixed['config']) for role,fixed in item['baselines'].items()}
        x=prior['bounds_m'][0]
        for i,name in enumerate(('np',*WEIGHTS)):
            row=identity(item) | dict(parameter=name,weak=points['weak'][i],neutral=points['neutral'][i],
                                       strong=points['strong'][i],first_wave_start_x_m=x)
            for label in ('weak','neutral'):
                n=response_decisions(name,points[label][i],points['strong'][i],1.30,2)
                secs=.08*n
                row.update({label+'_decisions_to_strong':n,label+'_seconds_to_strong':secs,
                            label+'_nominal_m_to_strong':secs*item['speed_kmh']/3.6})
            measured.append(row)
    return measured


def compare_native_reward_scales(root):
    variable=read_json(root/'B'/'study_lock.json')
    stationary=read_json(root/'B_fixed16'/'study_lock.json')
    output=[]
    for sig,b in variable['cases'].items():
        other=stationary['cases'][sig]
        low,high=(b['horizon'][k] for k in ('np_min','np_max'))
        weight=float(resolve_config_value(b['config'],'rl_reward','w_np_change'))
        for rel,fixed in zip(b['endpoint_probes'],other['endpoint_probes'],strict=True):
            if rel['endpoint_np']!=fixed['endpoint_np'] or any(sha(r['trace'])!=r['trace_sha256'] for r in (rel,fixed)):
                raise ValueError('The matched reward intervention evidence changed')
            a,c=(control_trace(r['trace']) for r in (rel,fixed))
            for k in ('x_m','steer_rad','ey_m','epsi_rad','np',*WEIGHTS):
                np.testing.assert_allclose(a[k],c[k],rtol=0,atol=1e-10)
            delta=np.abs(a['np']-np.r_[b['initial_np'],a['np'][:-1]])
            expected=weight*(np.clip(delta/(high-low),0,1)**2-np.clip(delta/16,0,1)**2)
            observed=a['reward_total_loss']-c['reward_total_loss']
            np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-10)
            output.append(dict(scenario_id=b['scenario_id'],speed_kmh=rel['speed_kmh'],road_mu=rel['road_mu'],
                target_np=rel['endpoint_np'],action_span=high-low,control_samples=len(delta),
                expected_change=float(expected.sum()),measured_change=float(observed.sum()),
                max_absolute_residual=float(np.max(np.abs(expected-observed)))))
    return output


def describe_ranks(rows, destination, stage):
    rank_input=[dict(r,**{k:float(r[k]) for k in ('speed_kmh','road_mu',*PRIMARY,*SECONDARY)}) for r in rows]
    ranked=case_rankings(rank_input,2.0)
    write_table(destination,[dict(r,stage=stage) for r in ranked])
    primary=[r for r in ranked if r['metric'] in PRIMARY]
    lateral=[r for r in ranked if r['metric']!='rmse_heading_deg']
    return dict(stage=stage,primary_ordered=sum(r['hypothesis_supported'] for r in primary),
                primary_total=len(primary),lateral_ordered=sum(r['hypothesis_supported'] for r in lateral),
                lateral_total=len(lateral),tqc_first=sum(r['tqc_first'] for r in lateral),
                td3_better_than_ddpg=sum(r['td3_minus_tqc'] is not None and r['ddpg_minus_td3']>0 for r in lateral),
                adjacent_margin_pass=sum(r['meets_both_margins'] for r in lateral))


def formal_comparison(output, policy, refs, base):
    rows=[]; summary={}
    for row in policy:
        sig=row['physical_signature']; algo=row['controller']
        comparison={name:next(r for r in part if r['physical_signature']==sig and r['controller']==algo)
                    for name,part in refs.items()}
        comparison.update({name:payload['metrics'] for name,payload in base['cases'][sig]['baselines'].items()})
        for label,reference in comparison.items():
            both=all(float(row[k])<float(reference[k]) for k in ('peak1','peak2','mae1','mae2'))
            totals=summary.setdefault((algo,label),[0,0])
            totals[0]+=int(both)
            totals[1]+=1
            rows.extend(dict(identity(base['cases'][sig]),algorithm=algo,reference=label,metric=k,
                             value_m=float(row[k]),reference_m=float(reference[k]),
                             improvement_pct=100*(1-float(row[k])/float(reference[k])),both_waves_improved=both)
                        for k in (*PRIMARY,'rmse1','rmse2','rmse_y_m'))
    write_table(output/'absolute_lateral_comparison.csv',rows)
    write_table(output/'both_waves_improvement.csv',
                [dict(algorithm=a,reference=b,both_waves_improved=counts[0],cases=counts[1])
                 for (a,b),counts in summary.items()])


def render(root, output, prior_report, legacy_bridge, historical_3000):
    root,output,prior_report=(p.resolve() for p in (root,output,prior_report))
    protocol=read_json(root/'protocol.json')
    source=Path(protocol['reference_study'])
    lock,_,base=load_study(source,bridge=legacy_bridge)
    a_rows=verified_rows(source,legacy_bridge)
    output.mkdir(parents=True,exist_ok=False)
    finished=root/'finished.json'
    phase='formal_3000' if finished.is_file() else 'preflight'
    trained={}
    for name in ('B','B_fixed16','C'):
        rows=sealed_pilot_rows(root/f'{name}_600'/'study_lock.json')
        if rows:
            trained[name]=rows
    if trained and not finished.is_file():
        phase='matched_pilot'
    optimizer_pilot=sealed_pilot_rows(root/'late_decay_600'/'study_lock.json')
    quantiles=root/'tqc_quantile_ablation.csv'
    quantile_rows=table(quantiles) if quantiles.is_file() else []
    if optimizer_pilot and len(quantile_rows)==18 and not finished.is_file():
        phase='mechanism_pilot'
    for name in (*AUDITS,'protocol.json','mechanism_protocol.json','selected_environment.json','formal_selection.json'):
        if (root/name).is_file():
            shutil.copyfile(root/name,output/name)
    write_table(output/'np_range_audit.csv',range_rows(root,prior_report))
    write_table(output/'initialization_ramp.csv',ramp_rows(lock,base))
    write_table(output/'np_reward_scale_native_probe.csv',compare_native_reward_scales(root))
    probes=[]; parity=[]; scan=[]
    for name in ('B','B_fixed16','C'):
        params=root/name
        for key,items in (('safety_probes.csv',probes),('reward_numeric_audit.csv',parity),
                          ('supplemental_fixed_scans.csv',scan)):
            if (params/key).is_file():
                items.extend(table(params/key))
    for filename,rows in (('native_endpoint_probes.csv',probes),('zero_action_parity.csv',parity),
                          ('supplemental_fixed_scans.csv',scan)):
        if rows:
            write_table(output/filename,rows)
    for filename,settings in EXPERIMENTS.items():
        if (root/filename).is_file():
            if filename=='tqc_quantile_ablation.csv':
                results=quantile_rows
                drops={r['drop'] for r in results}
                write_table(output/filename,results+[dict(drop=d,status='running' if (root/f'tqc_drop{d}_600').exists()
                           else 'not_executed') for d in ('1','2','3') if d not in drops])
            else:
                shutil.copyfile(root/filename,output/filename)
        else:
            status_rows=[]
            for name in settings:
                if name in trained:
                    status_rows.extend(dict(candidate=name,status='completed',**score(trained[name],a_rows,algo))
                                       for algo in ('ddpg','td3','tqc'))
                else:
                    active=(name in ('B','B_fixed16','C') and (root/f'{name}_600').exists() or
                            name.startswith('drop') and (root/f'tqc_{name}_600').exists() or
                            name in ('constant','late_decay_v1') and (root/'formal_3000').exists())
                    status_rows.append(dict(candidate=name,status='historical_reference' if name=='A' else
                                            ('running' if active else 'not_executed')))
            write_table(output/filename,status_rows)
    if optimizer_pilot:
        selected=read_json(root/'selected_environment.json')['arm']
        standard=a_rows if selected=='A' else trained[selected]
        optimizer=[]
        for algo in ('ddpg','td3','tqc'):
            log=root/'late_decay_600'/algo/'training_logs'/'progress.csv'
            states=[row for row in table(log) if row.get('train/actor_learning_rate')]
            optimizer.append(dict(score(optimizer_pilot,standard,algo),episodes=600,
                                  actor_lr_first_logged=states[0]['train/actor_learning_rate'],
                                  actor_lr_last_logged=states[-1]['train/actor_learning_rate'],
                                  critic_lr_first_logged=states[0]['train/critic_learning_rate'],
                                  critic_lr_last_logged=states[-1]['train/critic_learning_rate']))
        write_table(output/'optimizer_pilot_comparison.csv',optimizer)
    quantile_traces={}
    for drop in (1,3):
        traces=sealed_pilot_rows(root/f'tqc_drop{drop}_600'/'study_lock.json')
        if traces:
            quantile_traces[drop]=traces
    if quantile_traces:
        source_dir=output/'tqc_pilot_control_samples'
        source_dir.mkdir()
        for drop,traces in quantile_traces.items():
            for row in traces:
                trace=Path(row['trace'])
                if sha(trace)!=row['trace_sha256']:
                    raise ValueError('TQC pilot trace changed')
                export_columns(trace,source_dir/f'drop{drop}_{row["scenario_id"]}.csv',CONTROL_FIELDS)
    if (root/'low_grip_intervention.csv').is_file():
        native=output/'intervention_samples'
        native.mkdir()
        for row in table(root/'low_grip_intervention.csv'):
            trace=Path(row['trace'])
            if sha(trace)!=row['trace_sha256']:
                raise ValueError('The measured intervention trace changed')
            export_columns(trace,native/f'{row["algorithm"]}_{row["arm"]}.csv',CONTROL_FIELDS)
    used=a_rows
    final_status=None
    if trained:
        comparisons=[]
        archive_dir=output/'pilot_control_samples'
        archive_dir.mkdir()
        for name,pilot in trained.items():
            metric_output=output/f'{name}_600_case_metrics.csv'
            write_table(metric_output,[{k:r[k] for k in ('scenario_id','speed_kmh','road_mu','controller',
                        'model_sha256','legal','qp_failures',*PRIMARY,*SECONDARY)} for r in pilot])
            for row in pilot:
                trace=Path(row['trace'])
                if sha(trace)!=row['trace_sha256']:
                    raise ValueError(f'{name} training replay trace changed')
                target=archive_dir/f'{name}_{row["scenario_id"]}_{row["controller"]}.csv'
                export_columns(trace,target,CONTROL_FIELDS)
            comparisons.extend(dict(arm=name,**score(pilot,a_rows,a)) for a in ('ddpg','td3','tqc'))
        write_table(output/'pilot_comparison.csv',comparisons)
        if {'B','B_fixed16'}<=trained.keys():
            write_table(output/'fixed16_vs_range_scale.csv',
                        [score(trained['B_fixed16'],trained['B'],algo) for algo in ('ddpg','td3','tqc')])
        if {'B_fixed16','C'}<=trained.keys():
            write_table(output/'neutral_vs_weak_initialization.csv',
                        [score(trained['C'],trained['B_fixed16'],algo) for algo in ('ddpg','td3','tqc')])
    if finished.is_file():
        end=read_json(finished)
        study=Path(end['formal_study'])
        replay=Path(end['formal_replay'])
        if sha(study)!=end['formal_study_sha256']:
            raise ValueError('Formal study changed')
        render_all6(study,replay,output/'policy')
        used=table(replay/'policy_replay_metrics.csv')
        historical=table(historical_3000/'policy_replay_metrics.csv')
        formal_comparison(output,used,{'A_600':a_rows,'historical_3000':historical},base)
        final_status=[]
        for algo in ('ddpg','td3','tqc'):
            row=score(used,historical,algo)
            final_status.append(dict(row,passed=row['safe'] and row['peak_y_m']>=5 and row['mae_y_m']>=5
                                     and row['worst_primary_gain_pct']>=-2))
        write_table(output/'formal_acceptance.csv',final_status)
        diagnostics=output/'td3_final_control_samples'
        diagnostics.mkdir()
        for row in table(root/'td3_decay_comparison.csv'):
            if row['milestone']!='3000':
                continue
            trace=Path(row['trace'])
            if sha(trace)!=row['trace_sha256']:
                raise ValueError('TD3 decay comparison trace changed')
            export_columns(trace,diagnostics/f'{row["schedule"]}_{row["scenario_id"]}.csv',CONTROL_FIELDS)
    ranked=describe_ranks(used,output/'algorithm_ranking_by_case.csv',phase if finished.is_file() else 'A_600_reference')
    pilot_rank={}
    for name,rows in trained.items():
        pilot_rank[name]=describe_ranks(rows,output/f'{name}_ranking_by_case.csv',name+'_600')
    write_json(output/'summary.json',dict(stage=phase,baseline_sha256=protocol['baseline_map_sha256'],
               source_scan_sha256=protocol['scan_sha256'],ordering=ranked,formal_acceptance=final_status,
               independent_validation=False,endpoint_probes=len(probes),
               certified_zero_actions=sum(p['passed']=='True' for p in parity),pilot_orderings=pilot_rank))
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    write_json(output/'archive_source.json',dict(source_git_commit=commit,protocol_sha256=sha(root/'protocol.json'),
               previous_study_sha256=sha(source),phase=phase))
    links=' · '.join(f'<a href="{p.name}">{html.escape(p.name)}</a>' for p in sorted(output.iterdir())
                     if p.suffix in ('.csv','.json'))
    status={'preflight':'已完成固定基线核验、18 条历史回放奖励复算及真实探针。正在进行扩大范围训练。',
            'matched_pilot':'已完成部分或全部 600 回合同预算实验。各组逐工况指标和排序见带组名的 CSV。',
            'mechanism_pilot':'已完成实际 TQC 截断训练与三种算法的学习率衰减预实验。正式 3000 回合结果待核验。',
            'formal_3000':'完成预先冻结的 3000 回合预算。主报告使用各共用环境的 final 策略。'}[phase]
    policy='<p><a href="policy/index.html">五控制器对照、波段放大、收敛曲线和 C++ 报告</a></p>' if finished.is_file() else ''
    content=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六工况残差策略研究</title>
    <style>body{{font:16px system-ui;max-width:1050px;margin:2rem auto;line-height:1.6}}</style>
    <h1>六工况 CarSim 残差策略研究</h1><p>{status}</p>
    <p>固定 MPC v1 保持封存。所有训练结果均来自六个训练工况。</p>{policy}<p>{links}</p></html>'''
    (output/'index.html').write_text(content,encoding='utf-8')
    return phase


def archive(source, destination, phase):
    target=destination/source.name
    target.mkdir(parents=True,exist_ok=True)
    copy_report(source,target)
    meta=read_json(source/'archive_source.json')
    if phase=='formal_3000':
        publish(source/'policy',target/'policy',meta['source_git_commit'])
    seal(target)
    entry=dict(report_id=source.name,status='verified' if phase=='formal_3000' else phase,
               html=f'{source.name}/index.html',archive_source=f'{source.name}/archive_source.json')
    latest=destination/'latest.json'
    previous=read_json(latest)
    if phase=='formal_3000' and previous['report_id']!=source.name:
        previous.update(entry | {'previous_verified':previous['report_id']})
    write_json(latest,previous | {'latest_residual_adaptation':entry})
    index=destination/'report_index.csv'
    row={key:entry[key] for key in ('report_id','status','html')} | {'source_git_commit':meta['source_git_commit']}
    write_table(index,[row,*(r for r in table(index) if r['report_id']!=source.name)])
    readme=destination/'README.md'
    text=readme.read_text(encoding='utf-8')
    line=f'残差策略研究[核验报告]({source.name}/index.html)。'
    if line not in text:
        readme.write_text(text+'\n'+line+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','output','prior-report','legacy-bridge','historical-3000'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--publication',type=Path)
    args=parser.parse_args()
    phase=render(args.run,args.output,args.prior_report,args.legacy_bridge,args.historical_3000)
    if args.publication:
        archive(args.output,args.publication,phase)
