"""HTML and SVG plots for Python RL training and CarSim comparisons."""
import csv
import configparser
import html
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scenario import reference_bounds


def _trace(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No completed control samples in {path}; check the solver episode log")
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def control_trace(path):
    """Read bridge samples or align fixed MPC commands with their post-step states."""
    data = _trace(path)
    if "x_m" in data:
        return data
    vx = data["vx_carsim_kmh"][1:] / 3.6
    vy = data["vy_carsim_kmh"][1:] / 3.6
    result = {"x_m": data["X_carsim_m"][1:], "y_m": data["Y_carsim_m"][1:],
            "ey_m": data["ey_m"][1:], "vx_mps": vx, "vy_mps": vy,
            "psi_rad": np.deg2rad(data["psi_carsim_deg"][1:]),
            "epsi_rad": np.deg2rad(data["epsi_deg"][1:]),
            "yaw_rate_radps": np.deg2rad(data["yaw_rate_carsim_degps"][1:]),
            "steer_rad": np.deg2rad(data["front_steer_command_deg"][:-1]),
            "sideslip_rad": np.arctan2(vy, vx),
            "qp_failed": 1 - data["qp_converged"][:-1],
            "np": data["np"][:-1], "q_y": data["q_y_applied"][:-1],
            "q_psi": data["q_psi_applied"][:-1], "r_delta": data["r_delta_applied"][:-1]}
    for key in ("time_s", "body_ax_mps2", "body_ay_mps2", "measured_beta_rad",
                "driver_curvature_inv_m", "reference_curvature_inv_m", "front_lateral_force_n",
                "rear_lateral_force_n", "front_lagged_slip_rad", "rear_lagged_slip_rad"):
        if key in data:
            result[key] = data[key][1:]
    if {"front_left_wheel_steer_deg", "front_right_wheel_steer_deg"} <= data.keys():
        result["actual_steer_rad"] = np.deg2rad(0.5 * (
            data["front_left_wheel_steer_deg"][1:] + data["front_right_wheel_steer_deg"][1:]))
    return result


def render_sensor_charts(output, traces, labels, colors, bounds):
    """Plot actual CarSim measurements independently of controller predictions."""
    panels = (("Measured lateral acceleration", "body_ay_mps2", "a_y (m/s²)", 1.0),
              ("Measured vehicle sideslip", "measured_beta_rad", "Beta (deg)", 180 / np.pi),
              ("Actual minus commanded front angle", "steer_tracking_rad", "Angle difference (deg)", 180 / np.pi),
              ("Driver curvature minus target curvature", "curvature_difference", "Curvature difference (1/m)", 1.0),
              ("Measured front axle lateral force", "front_lateral_force_n", "F_y front (N)", 1.0),
              ("Measured rear axle lateral force", "rear_lateral_force_n", "F_y rear (N)", 1.0))
    measured = {}
    for name, trace in traces.items():
        data = dict(trace)
        if "actual_steer_rad" in data:
            data["steer_tracking_rad"] = data["actual_steer_rad"] - data["steer_rad"]
        if {"driver_curvature_inv_m", "reference_curvature_inv_m"} <= data.keys():
            data["curvature_difference"] = data["driver_curvature_inv_m"] - data["reference_curvature_inv_m"]
        measured[name] = data
    if not any(any(key in data and np.isfinite(data[key]).any() for _, key, _, _ in panels)
               for data in measured.values()):
        return None
    fig, axes = plt.subplots(3, 2, figsize=(11, 11))
    for ax, (title, key, unit, scale) in zip(axes.flat, panels):
        for name, data in measured.items():
            if key not in data:
                continue
            mask = reference_mask(data, bounds) & np.isfinite(data[key])
            if mask.any():
                ax.plot(data["x_m"][mask], data[key][mask] * scale,
                        label=labels[name], color=colors[name], linewidth=1.4)
        reference_axis(ax, bounds)
        ax.set(xlabel="X (m)", ylabel=unit, title=title)
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle("CarSim measured states and physical diagnostics", fontsize=14)
    filename = "carsim_sensor_diagnostics.svg"
    _save(fig, Path(output) / filename)
    return filename


def fig5_trace(bridge_trace, data):
    """Use saved C++ samples for runs made before the bridge logged Fig. 5 fields."""
    if {panel[1] for panel in FIG5_PANELS} <= data.keys():
        return data
    simulation = _trace(Path(bridge_trace).with_name("simulation.csv"))
    vx = simulation["vx_carsim_kmh"] / 3.6
    vy = simulation["vy_carsim_kmh"] / 3.6
    return {"x_m": simulation["X_carsim_m"], "y_m": simulation["Y_carsim_m"],
            "ey_m": simulation["ey_m"], "vx_mps": vx, "vy_mps": vy,
            "psi_rad": np.deg2rad(simulation["psi_carsim_deg"]),
            "yaw_rate_radps": np.deg2rad(simulation["yaw_rate_carsim_degps"]),
            "steer_rad": np.deg2rad(simulation["front_steer_command_deg"]),
            "sideslip_rad": np.arctan2(vy, vx)}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def render_training_summary(output, monitors, episodes, seed):
    """Plot trailing mean episode returns from completed SB3 Monitor logs."""
    window = min(15, episodes)
    series = {}
    for name, monitor in monitors.items():
        with Path(monitor).open(newline="", encoding="utf-8") as file:
            if not file.readline().startswith("#"):
                raise ValueError(f"Expected a Stable-Baselines3 Monitor header in {monitor}")
            returns = np.asarray([float(row["r"]) for row in csv.DictReader(file)])
        if len(returns) != episodes or not np.isfinite(returns).all():
            raise ValueError(f"{name.upper()} must have {episodes} finite episode returns")
        series[name] = returns

    x = np.arange(window, episodes + 1)
    colors = {"ddpg": "#5a8b2c", "td3": "#cf8500", "tqc": "#c62238"}
    styles = {"ddpg": "--", "td3": "-.", "tqc": "-"}
    path = Path(output) / "training_summary.png"
    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(8.2, 5.2), layout="constrained")
        for name, returns in series.items():
            mean = np.convolve(returns, np.ones(window) / window, mode="valid")
            ax.plot(x, mean, label=f"{name.upper()}-MPC",
                    color=colors[name], linestyle=styles[name], linewidth=1.8,
                    marker="o" if len(x) == 1 else None)
        ax.set(xlim=(0, episodes), xlabel="Training episode",
               ylabel=f"Mean episode return ({window}-episode moving average)",
               title=f"CarSim training comparison (seed {seed})")
        ax.set_ylim(top=max(0.0, ax.get_ylim()[1]))
        ax.tick_params(direction="in", top=True, right=True)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(loc="lower right", frameon=True, fancybox=False)
        fig.savefig(path, dpi=240)
        plt.close(fig)
    return path


def reference_mask(data, bounds):
    if bounds is None:
        return np.ones(len(data['x_m']), dtype=bool)
    return (data['x_m'] >= bounds[0]) & (data['x_m'] <= bounds[1])


def reference_axis(ax, bounds):
    if bounds is not None:
        ax.set_xlim(*bounds)
        ticks = [tick for tick in ax.get_xticks() if bounds[0] < tick < bounds[1]]
        ax.set_xticks([bounds[0], *ticks, bounds[1]])


FIG5_PANELS = (
    ("Vehicle side-slip angle", "sideslip_rad", "Side-slip angle (deg)"),
    ("Front-wheel steering angle", "steer_rad", "Steering (deg)"),
    ("Lateral velocity", "vy_mps", "Lateral velocity (m/s)"),
    ("Yaw rate", "yaw_rate_radps", "Yaw rate (deg/s)"),
    ("Heading angle", "psi_rad", "Heading angle (deg)"),
    ("Lateral displacement", "y_m", "Y (m)"),
)

FIG10_PANELS = (
    ("Trajectory comparison", "y_m", "Y (m)"),
    ("Lateral displacement deviation", "ey_m", "e_y (m)"),
    ("Heading angle deviation", "epsi_rad", "e_psi (rad)"),
    ("Front-wheel steering angle", "steer_rad", "Steering (deg)"),
    ("Prediction horizon", "np", "Np (steps)"),
    ("Lateral displacement weight", "q_y", "Qy"),
    ("Heading angle weight", "q_psi", "Qpsi"),
    ("Steering increment weight", "r_delta", "Rdelta"),
)


def render_fig5(output, traces, labels, colors, bounds, speed_label):
    """Peng Fig. 5 layout, comparing controllers on one selected CarSim case."""
    output = Path(output)
    required = {panel[1] for panel in FIG5_PANELS}
    for name, trace in traces.items():
        missing = required - trace.keys()
        if missing:
            raise ValueError(f"Fig. 5 trace {name} lacks fields: {sorted(missing)}")
    fig, axes = plt.subplots(3, 2, figsize=(11, 11))
    reference = traces[next(iter(traces))]
    for ax, (title, key, unit) in zip(axes.flat, FIG5_PANELS):
        if key == "y_m":
            mask = reference_mask(reference, bounds)
            ax.plot(reference["x_m"][mask],
                    (reference["y_m"] - reference["ey_m"])[mask],
                    color="#444444", linestyle="--", label="Reference")
        for name, trace in traces.items():
            mask = reference_mask(trace, bounds)
            values = np.rad2deg(trace[key]) if key in ("sideslip_rad", "steer_rad", "yaw_rate_radps", "psi_rad") else trace[key]
            ax.plot(trace["x_m"][mask], values[mask], color=colors[name],
                    label=labels[name], linewidth=1.5)
        reference_axis(ax, bounds)
        ax.set(xlabel="X (m)", ylabel=unit, title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Fig. 5 style: selected CarSim case ({speed_label})", fontsize=14)
    _save(fig, output / "fig05_vehicle_states.svg")
    return "fig05_vehicle_states.svg"


def render_paper_charts(output, traces, labels, colors, bounds):
    """Peng Fig. 10 comparison extended to show all four tuned parameters."""
    output = Path(output)
    reference = traces[next(iter(traces))]
    fig, axes = plt.subplots(4, 2, figsize=(11, 14))
    for ax, (title, key, unit) in zip(axes.flat, FIG10_PANELS):
        if key == "y_m":
            mask = reference_mask(reference, bounds)
            ax.plot(reference["x_m"][mask],
                    (reference["y_m"] - reference["ey_m"])[mask],
                    color="#555555", linestyle=":", label="Reference")
        for name, trace in traces.items():
            mask = reference_mask(trace, bounds)
            values = np.rad2deg(trace[key]) if key == "steer_rad" else trace[key]
            ax.plot(trace["x_m"][mask], values[mask], label=labels[name],
                    color=colors[name], linewidth=1.5)
        reference_axis(ax, bounds)
        ax.set(xlabel="X (m)", ylabel=unit, title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Fig. 10 style: tracking and four tuned parameters", fontsize=14)
    _save(fig, output / "fig10_tracking_comparison.svg")
    return "fig10_tracking_comparison.svg"


def render_report(output, algorithm, results, traces):
    output = Path(output)
    first_seed = results[0]["seed"]
    baseline = "fixed_mpc" if (first_seed, "fixed_mpc") in traces else "neutral_mpc"
    baseline_title = "固定 MPC" if baseline == "fixed_mpc" else "中性 MPC"
    fixed_path = Path(traces[(first_seed, baseline)])
    fixed = control_trace(fixed_path)
    learned = _trace(traces[(first_seed, algorithm)])
    effective = configparser.ConfigParser(interpolation=None)
    effective.read(fixed_path.with_name("effective_config.ini"), encoding="utf-8")
    np_value = effective.get("mpc", "np", fallback="unknown")
    nc_value = effective.get("mpc", "nc", fallback="unknown")
    adaptive_config = configparser.ConfigParser(interpolation=None)
    adaptive_config.read(Path(traces[(first_seed, algorithm)]).with_name("effective_config.ini"),
                         encoding="utf-8")
    np_slew = adaptive_config.get("rl", "max_np_change_per_decision", fallback="0")
    parsfile = output / 'source_case' / 'Run_all.par'
    bounds = reference_bounds(parsfile) if parsfile.is_file() else None
    distance = effective.getfloat("simulation", "distance_m", fallback=None)
    if bounds and distance is not None:
        bounds = (bounds[0], distance)
    endpoint = f"设定终点 X = {distance:g} m。" if distance is not None else ""
    speed = float(np.median(fixed["vx_mps"])) * 3.6
    controller_labels = {baseline: "Fixed MPC" if baseline == "fixed_mpc" else "Neutral MPC",
                         algorithm: algorithm.upper() + "-MPC"}
    controller_colors = {baseline: "#27538e", algorithm: "#c13c38"}
    charts = [render_fig5(output,
        {baseline: fig5_trace(fixed_path, fixed),
         algorithm: fig5_trace(traces[(first_seed, algorithm)], learned)},
        controller_labels, controller_colors, bounds, f"median {speed:.1f} km/h")]
    charts.append(render_paper_charts(output,
        {baseline: fixed, algorithm: learned},
        controller_labels, controller_colors, bounds))
    fields = ("seed", "controller", "terminated", "truncated", "failed", "distance_m",
              "mae_y_m", "rmse_y_m", "peak_y_m", "rmse_heading_deg", "qp_failures",
              "decisions", "return_")
    labels = ("种子", "控制器", "结束", "截断", "失败", "实际终点 X m", "横向 MAE m", "横向 RMSE m",
              "最大横向误差 m", "航向 RMSE °", "QP 失败次数", "决策数", "回合回报")
    head = "".join(f"<th>{html.escape(label)}</th>" for label in labels)
    body = "".join("<tr>" + "".join(
        f"<td>{html.escape(str(round(value, 5) if isinstance(value, float) else value))}</td>"
        for value in (row.get(field, "") for field in fields)) + "</tr>" for row in results)
    pictures = "".join(f'<section><img src="{name}" alt="{name}"></section>' for name in charts)
    cpp_links = []
    for seed in dict.fromkeys(row["seed"] for row in results):
        for label, title in ((baseline, baseline_title), (algorithm, algorithm.upper() + " 自适应 MPC")):
            report = Path(traces[(seed, label)]).with_name("report.html")
            if report.is_file():
                relative = report.relative_to(output)
                cpp_links.append(f'<a href="{html.escape(relative.as_posix())}">种子 {seed} · {html.escape(title)}：C++ 完整报告</a>')
    cpp_reports = " ｜ ".join(cpp_links) if cpp_links else "历史评估没有 C++ 详细报告；重新评估模型即可生成。"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CarSim Python {html.escape(algorithm.upper())} / MPC 训练与对照报告</title>
<style>body{{font:15px "Microsoft YaHei",Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;background:#edf3f8;color:#183148}}
table{{border-collapse:collapse;background:white;width:100%;overflow:auto}}td,th{{border:1px solid #cbd9e5;padding:7px;text-align:right}}
th{{background:#e4eef8}}section{{margin:20px 0;padding:10px;background:white}}img{{width:100%}}a{{color:#176eb8}}</style>
<h1>CarSim {baseline_title} 与 Python {html.escape(algorithm.upper())} 对照</h1>
<p>Fig. 5 和 Fig. 10 使用同一 CarSim 工况。{endpoint}{baseline_title}的 Np={html.escape(np_value)}、Nc={html.escape(nc_value)}。策略每次决策的 Np 最大变化为 {html.escape(np_slew)} 步（0 表示不限）。图显示种子 {first_seed}。跟踪误差按控制后的状态样本统计。</p>
<p>{cpp_reports}</p>
<p><a href="metrics.csv">逐工况指标 CSV</a> ｜ 原始控制步记录见各 seed 目录中的 bridge_trace.csv</p>
<div style="overflow:auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>
{pictures}</html>"""
    (output / "training_and_control_report.html").write_text(page, encoding="utf-8")


def unique_validation_rows(rows, case=0):
    """Deduplicate paired MPC baselines without selecting favorable repetitions."""
    selected=[r for r in rows if int(r['case'])==case]
    if len({r['seed'] for r in selected})!=1:
        raise ValueError('This trajectory report requires one explicit seed and case')
    by_controller={}
    for row in selected:
        label=row['controller']
        if label in by_controller:
            prior=by_controller[label]
            if label not in ('original_mpc','strong_mpc'):
                raise ValueError('Duplicate policy rows would hide an evaluation')
            for key in ('rmse_y_m','rmse_heading_deg','rmse_course_deg','peak_y_m','peak_heading_deg','distance_m','qp_failures'):
                if not np.isclose(float(prior[key]),float(row[key]),rtol=0,atol=1e-8):
                    raise ValueError('Repeated fixed baseline metrics differ')
            if any(prior[k]!=row[k] for k in ('terminated','truncated','failed','legal','experiment_signature')):
                raise ValueError('Repeated fixed baseline status/physical signature differs')
        else:by_controller[label]=dict(row)
    order=('original_mpc','strong_mpc','ddpg','td3','tqc')
    if set(by_controller)!=set(order):raise ValueError('Five completed controller records are required')
    return [by_controller[k] for k in order]


def render_locked_validation(evaluation, reference_models, reference_baselines, destination, case=0):
    """Paper figures from existing locked validation traces; no solver or learning calls."""
    import json
    import hashlib
    from matplotlib import font_manager
    evaluation=Path(evaluation).resolve();destination=Path(destination).resolve()
    with (evaluation/'dual_baseline_metrics.csv').open() as file:rows=unique_validation_rows(list(csv.DictReader(file)),case)
    cases=json.loads((evaluation/'cases/scenario_sets.json').read_text())
    split=rows[0]['split'];scenario=cases[split][case]
    if any(r['experiment_signature']!=scenario['experiment_signature'] for r in rows):
        raise ValueError('Metric rows and frozen scenario differ')
    locks=json.loads((evaluation/'locked_models.json').read_text())
    with Path(reference_models).open() as file:references={r['algorithm']:r for r in csv.DictReader(file) if r['model']=='best_legal_model'}
    with Path(reference_baselines).open() as file:
        references.update({{'original_course':'original_mpc','strong_course':'strong_mpc'}[r['controller']]:r
            for r in csv.DictReader(file) if r['controller'] in ('original_course','strong_course')})
    destination.mkdir(parents=True,exist_ok=False)
    strong=next(r for r in rows if r['controller']=='strong_mpc')
    grip=[line.split()[1] for line in scenario['grip_description'] if line.startswith('MU_ROAD_CONSTANT ')]
    if len(grip)!=1:raise ValueError('This report requires one verified constant road friction')
    for row in rows:
        label=row['controller'];baseline=label in ('original_mpc','strong_mpc')
        row.update(evaluation_speed_kmh=scenario['target_speed_kmh'],evaluation_mu=float(grip[0]),
            training_source='not_trained_original_fixed_MPC' if label=='original_mpc' else
                '70kmh_mu0.8_static_development_tuning' if label=='strong_mpc' else '70kmh_mu0.8_seed'+row['seed'],
            strong_iy_percent=100*(1-float(row['rmse_y_m'])/float(strong['rmse_y_m'])),
            strong_ih_percent=100*(1-float(row['rmse_heading_deg'])/float(strong['rmse_heading_deg'])),
            reference70_rmse_y_m=float(references[label]['rmse_y_m']),
            reference70_rmse_heading_deg=float(references[label]['rmse_heading_deg']))
        row.update(model_sha256='' if baseline else next(item['sha256'] for item in locks if item['algorithm']==label))
        if baseline:row['model']=''
    with (destination/'validation_summary.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fonts={name:font_manager.findfont(name,fallback_to_default=False) for name in ('Times New Roman','SimHei')}
    styles=['-','--','-.',':',(0,(5,1,1,1))];markers=['s','o','^','D','v']
    labels=['Original MPC','Strong MPC','DDPG-MPC','TD3-MPC','TQC-MPC']
    traces=[control_trace(row['trace']) for row in rows]
    pictures=[]
    with plt.rc_context({'font.family':['Times New Roman','SimHei'],'font.size':11,'axes.unicode_minus':False}):
        def curves(ax,key,factor=1):
            for d,label,style,marker in zip(traces,labels,styles,markers):
                ax.plot(d['x_m'],d[key]*factor,label=label,color='black',linestyle=style,
                    marker=marker,markersize=4,markevery=max(1,len(d['x_m'])//12),markerfacecolor='white',linewidth=1.25)
            ax.set(xlabel='X (m)',xlim=(0,120));ax.grid(alpha=.2)
        def save(fig,name):
            fig.tight_layout();fig.savefig(destination/(name+'.png'),dpi=220)
            fig.savefig(destination/(name+'.pdf'));plt.close(fig);pictures.append(name+'.png')
        for key,factor,name,ylabel in [('ey_m',1,'ey_x','Lateral error (m)'),
                ('epsi_rad',180/np.pi,'heading_x','Body heading error (deg)')]:
            fig,ax=plt.subplots(figsize=(8.4,4.3));curves(ax,key,factor)
            ax.set_ylabel(ylabel);ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=9);save(fig,name)
        fig,ax=plt.subplots(figsize=(8.4,4.6));curves(ax,'y_m')
        points=np.array([[float(v) for v in line.split(',')[:2]] for line in scenario['reference_table'][1:-1]])
        ax.plot(points[:,0],points[:,1],color='.6',linewidth=2,label='Reference (native table)',zorder=0)
        ax.set_ylabel('Y (m)');ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=9);save(fig,'trajectories')
        fig,axes=plt.subplots(3,1,figsize=(8.4,9),sharex=True)
        for ax,key in zip(axes,('q_y','q_psi','r_delta')):curves(ax,key);ax.set_ylabel({'q_y':'Qy','q_psi':'Qpsi','r_delta':'Rdelta'}[key])
        axes[0].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=9);save(fig,'weights_x')
        fig,axes=plt.subplots(1,2,figsize=(10,4.6))
        for row,label,style,marker in zip(rows,labels,styles,markers):
            for ax,key,prior in zip(axes,('rmse_y_m','rmse_heading_deg'),('reference70_rmse_y_m','reference70_rmse_heading_deg')):
                ax.plot([scenario['target_speed_kmh'],70],[float(row[key]),row[prior]],color='black',
                    linestyle=style,marker=marker,label=label,markerfacecolor='white')
        for ax,ylabel in zip(axes,('Lateral RMSE (m)','Body heading RMSE (deg)')):
            ax.set(xlabel='Case speed (km/h)',ylabel=ylabel,xticks=[scenario['target_speed_kmh'],70]);ax.grid(alpha=.2)
        axes[0].legend(fontsize=8);save(fig,'rmse_speed_comparison')
    metadata=dict(scope='Development validation only; locked 70 km/h models, no retraining or checkpoint reselection',
        case=scenario,fonts=fonts,figures=pictures,
        source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            (evaluation/'dual_baseline_metrics.csv',Path(reference_models),Path(reference_baselines),evaluation/'locked_models.json')},
        baseline_deduplication='First identical repetition; timing from that same repetition, no favorable selection',
        metric_sampling='Native post-control time samples; curves plotted against X; no metric resampling',
        reference_note='70 km/h historical best_legal models only; final models excluded')
    (destination/'report_sources.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return destination


def write_training_report(manifest, out, runs):
    """Summarize saved real online runs; never selects another checkpoint or runs a policy."""
    import numpy as np
    import shutil
    from dataset_manager import load_dataset, read_json, sha, write_json
    from report import control_trace
    from paper_style import configure, finish, plt
    configure();dataset,_=load_dataset(manifest);out=Path(out)
    def csv_rows(path, monitor=False):
        with Path(path).open(encoding='utf-8-sig',newline='') as f:
            if monitor:f.readline()
            return list(csv.DictReader(f))
    groups=[]; metrics=[];locks=[]
    for index,path in enumerate(runs):
        path=Path(path).resolve();m=read_json(path/'manifest.json');selection=read_json(path/'checkpoint_selection.json')
        rows=csv_rows(path/'joint_validation.csv');algorithm=m['algorithm']
        chosen=[r for r in rows if r['checkpoint']==selection['best_legal'] and r['diagnostic_only']=='False']
        final=[r for r in rows if r['diagnostic_only']=='True']
        for kind,items in [('best_legal',chosen),('final_diagnostic',final)]:
            for row in items:
                metrics.append(dict(algorithm=algorithm,seed=m['seed'],profile=','.join(m['policy_action_names']),kind=kind,
                    speed_kmh=dataset['scenarios'][dataset['validation_scenarios'][int(row['case'])]]['target_speed_kmh'],**row))
        if chosen:
            model=path/'best_legal_model.zip'
            assert sha(model)==sha(selection['best_legal'])
            locks.append(dict(algorithm=algorithm,model=str(model),sha256=sha(model),config=m['frozen_config'],
                config_chain_sha256={k:v for k,v in m['controller_config_sha256'].items() if k.endswith('.ini')},
                checkpoint=selection['best_legal'],dataset_version=dataset['dataset_version'],dataset_hash=dataset['dataset_hash'],
                policy_action_names=m['policy_action_names'],action_mapping_version=m['action_mapping_version'],
                seed=m['seed'],final_model_sha256=sha(path/'final_model.zip'),
                validation_qualified=selection['qualified']))
        style=['-','--','-.',':'][index%4];marker=['o','s','^','d'][index%4]
        groups.append(dict(root=path,manifest=m,selection=selection,rows=rows,best=chosen,
            final=final,style=style,marker=marker,label=f"{algorithm.upper()} seed{m['seed']} ({len(m['policy_action_names'])}D)"))
        for filename in ('joint_validation.csv','checkpoint_aggregate_metrics.csv','train_monitor.csv'):
            shutil.copy2(path/filename,out/(f'run{index:02d}_'+algorithm+f'_seed{m["seed"]}_'+filename))
    if metrics:
        with (out/'pilot_validation_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    lockfile=out/'pilot_model_locks.json'
    if lockfile.exists():
        if read_json(lockfile)!=locks:raise ValueError('Report model lock differs; use a new output directory')
    else:write_json(lockfile,locks,exclusive=True)
    fig,axes=plt.subplots(3,1,figsize=(8,9))
    for g in groups:
        monitor=csv_rows(g['root']/'train_monitor.csv',True)
        x=np.cumsum([int(r['l']) for r in monitor]);y=np.asarray([float(r['r']) for r in monitor]);window=min(8,len(y))
        if window:axes[0].plot(x[window-1:],np.convolve(y,np.ones(window)/window,'valid'),g['style'],color='black',label=g['label'])
        progress=csv_rows(g['root']/'training_logs/progress.csv')
        for ax,key in zip(axes[1:],('train/actor_loss','train/critic_loss')):
            values=[r for r in progress if r.get(key) and r.get('time/total_timesteps')]
            ax.plot([float(r['time/total_timesteps']) for r in values],[float(r[key]) for r in values],g['style'],color='black',label=g['label'])
    for ax,label in zip(axes,('Episode return (8-episode mean)','Actor loss','Critic loss')):
        ax.set(xlabel='Real training decisions',ylabel=label);ax.legend(fontsize=9);ax.grid(alpha=.2)
    finish(fig,out/'training_curves')
    fig,axes=plt.subplots(2,len(dataset['validation_scenarios']),figsize=(10,7),squeeze=False)
    for case,key in enumerate(dataset['validation_scenarios']):
        speed=dataset['scenarios'][key]['target_speed_kmh']
        for axis,metric in enumerate(('rmse_y_m','rmse_heading_deg')):
            ax=axes[axis,case]
            for g in groups:
                rows=[r for r in g['rows'] if int(r['case'])==case and r['diagnostic_only']=='False']
                steps=[int(Path(r['checkpoint']).stem.split('_')[1]) for r in rows]
                ax.plot(steps,[float(r[metric]) for r in rows],g['style'],color='black',marker=g['marker'],mfc='white',label=g['label'])
            ax.set(xlabel='Training decisions',ylabel='Lateral RMSE (m)' if axis==0 else 'Body heading RMSE (deg)',title=f'Validation {speed:g} km/h')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
    finish(fig,out/'checkpoint_validation')
    fig,axes=plt.subplots(2,len(dataset['validation_scenarios']),figsize=(10,7),squeeze=False)
    for case in range(len(dataset['validation_scenarios'])):
        speed=dataset['scenarios'][dataset['validation_scenarios'][case]]['target_speed_kmh']
        axes[0,case].set_title(f'Validation {speed:g} km/h')
        for g in groups:
            row=next((r for r in g['best'] if int(r['case'])==case),None)
            if row is None:continue
            data=control_trace(row['trace'])
            for ax,key in zip(axes[:,case],('ey_m','epsi_rad')):
                factor=180/np.pi if key=='epsi_rad' else 1
                ax.plot(data['x_m'],data[key]*factor,g['style'],color='black',marker=g['marker'],markevery=22,mfc='white',ms=3,label=g['label'])
        for label,style in [('original',':'),('strong',(0,(5,1,1,1)))]:
            data=control_trace(next((groups[0]['root']/f'baseline_{label}_{case}').glob('*/simulation.csv')))
            for ax,key in zip(axes[:,case],('ey_m','epsi_rad')):
                ax.plot(data['x_m'],data[key]*(180/np.pi if key=='epsi_rad' else 1),color='.45',ls=style,label=label+' MPC')
        for ax,label in zip(axes[:,case],('Lateral error (m)','Body heading error (deg)')):
            ax.set(xlabel='X (m)',ylabel=label);ax.legend(fontsize=7);ax.grid(alpha=.2)
    finish(fig,out/'validation_tracking')
    fig,axes=plt.subplots(1,len(dataset['validation_scenarios']),figsize=(10,4),squeeze=False)
    for case,ax in enumerate(axes[0]):
        for g in groups:
            rows=[r for r in g['rows'] if int(r['case'])==case and r['diagnostic_only']=='False']
            ax.scatter([float(r['rmse_y_m']) for r in rows],[float(r['rmse_heading_deg']) for r in rows],
                marker=g['marker'],facecolors='none',edgecolors='black',label=g['label'])
        speed=dataset['scenarios'][dataset['validation_scenarios'][case]]['target_speed_kmh']
        ax.set(xlabel='Lateral RMSE (m)',ylabel='Body heading RMSE (deg)',title=f"Validation {speed:g} km/h")
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    finish(fig,out/'checkpoint_pareto')
    learned=[k for k in ('np','q_y','q_psi','r_delta') if any(k in g['manifest']['policy_action_names'] for g in groups)]
    fig,axes=plt.subplots(len(learned),len(dataset['validation_scenarios']),figsize=(10,2.7*len(learned)),squeeze=False)
    for case in range(len(dataset['validation_scenarios'])):
        speed=dataset['scenarios'][dataset['validation_scenarios'][case]]['target_speed_kmh']
        axes[0,case].set_title(f'Validation {speed:g} km/h')
        for g in groups:
            row=next((r for r in g['best'] if int(r['case'])==case),None)
            if row is None:continue
            data=control_trace(row['trace'])
            for ax,key in zip(axes[:,case],learned):
                if key not in g['manifest']['policy_action_names']:continue
                ax.plot(data['x_m'],data[key],g['style'],color='black',marker=g['marker'],markevery=22,mfc='white',ms=3,label=g['label'])
        for ax,label in zip(axes[:,case],[k+' (applied)' for k in learned]):
            ax.set(xlabel='X (m)',ylabel=label);ax.legend(fontsize=8);ax.grid(alpha=.2)
    finish(fig,out/'executed_weights')


def build_overview(output, runs, dataset_manifest):
    """Offline, all-validation report. Never trains, reselects a model or reads test policies."""
    import json, hashlib, shutil
    from dataset_manager import load_dataset, read_json, sha, write_json
    from paper_style import configure, finish, plt
    configure(); output=Path(output); dataset,_=load_dataset(dataset_manifest)
    fields=['algorithm','seed','profile','kind','speed_kmh','rmse_y_m','rmse_heading_deg','rmse_course_deg',
            'peak_y_m','peak_heading_deg','strong_iy','strong_ih','legal','qp_failures',
            'peak_measured_ay_mps2','peak_measured_beta_deg']
    with (output/'pilot_validation_metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    from evaluate import _tracking_metrics
    first=Path(runs[0])
    for case,key in enumerate(dataset['validation_scenarios']):
        for baseline in ('original','strong'):
            trace=next((first/f'baseline_{baseline}_{case}').glob('*/simulation.csv'))
            base=_tracking_metrics(trace)
            ay,beta=base['peak_measured_ay_mps2'],base['peak_measured_beta_deg']
            base['legal']=bool(base['qp_failures']==0 and np.isfinite(ay) and np.isfinite(beta)
                and 0<=ay<=.85*9.80665 and 0<=beta<=5
                and base['distance_m']>=dataset['scenarios'][key]['end_station_m'])
            rows.append(dict(algorithm=baseline+'_mpc',seed='',profile='fixed',kind='baseline',case=str(case),
                speed_kmh=dataset['scenarios'][key]['target_speed_kmh'],**{k:v for k,v in base.items() if k in fields}))
    with (output/'metrics.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    sources=[]; configurations=[]
    for run in map(Path,runs):
        m=read_json(run/'manifest.json'); selection=read_json(run/'checkpoint_selection.json')
        if m['dataset']['dataset_hash']!=dataset['dataset_hash']:raise ValueError('Dataset mismatch')
        configurations.append({k:m.get(k) for k in ('algorithm','seed','policy_action_names','controller_config_sha256','training_config_sha256','training_data')})
        sources.extend(dict(path=str((run/name).resolve()),sha256=sha(run/name)) for name in ('manifest.json','joint_validation.csv','checkpoint_selection.json','training_logs/progress.csv'))
    # Plot only actual selected validation trajectories, all cases, including baselines.
    fig,axes=plt.subplots(4,len(dataset['validation_scenarios']),figsize=(10,10),squeeze=False)
    entropy_fig,entropy_ax=plt.subplots(figsize=(6,3))
    entropy_present=False
    for i,run in enumerate(map(Path,runs)):
        m=read_json(run/'manifest.json');selection=read_json(run/'checkpoint_selection.json')
        with (run/'joint_validation.csv').open() as f:validation=list(csv.DictReader(f))
        for row in validation:
            if row['checkpoint']!=selection['best_legal'] or row['diagnostic_only']!='False':continue
            case=int(row['case']);data=control_trace(row['trace'])
            for ax,key,factor in zip(axes[:,case],('e_course_rad','measured_beta_rad','body_ay_mps2','y_m'),(180/np.pi,180/np.pi,1,1)):
                if key in data:ax.plot(data['x_m'],data[key]*factor,['-','--','-.',':'][i%4],color='black',lw=1,label=f"{m['algorithm']} seed{m['seed']}")
            if i==0:
                axes[3,case].plot(data['x_m'],data['y_m']-data['ey_m'],':',color='.5',label='Reference')
                for baseline,style in [('original',':'),('strong',(0,(5,1,1,1)))]:
                    fixed=control_trace(next((run/f'baseline_{baseline}_{case}').glob('*/simulation.csv')))
                    for ax,key,factor in zip(axes[:,case],('e_course_rad','measured_beta_rad','body_ay_mps2','y_m'),(180/np.pi,180/np.pi,1,1)):
                        if key in fixed:ax.plot(fixed['x_m'],fixed[key]*factor,ls=style,color='.45',lw=1,label=baseline+' MPC')
        with (run/'training_logs/progress.csv').open() as f:progress=list(csv.DictReader(f))
        values=[r for r in progress if r.get('train/ent_coef') and r.get('time/total_timesteps')]
        if values:
            entropy_present=True;entropy_ax.plot([float(r['time/total_timesteps']) for r in values],[float(r['train/ent_coef']) for r in values],color='black',ls=['-','--','-.',':'][i%4],label=f"{m['algorithm']} seed{m['seed']}")
    for case,key in enumerate(dataset['validation_scenarios']):
        axes[0,case].set_title(f"Validation {dataset['scenarios'][key]['target_speed_kmh']} km/h")
        for ax,label in zip(axes[:,case],('Course error (deg)','Beta (deg)','Ay (m/s²)','Y (m)')):
            ax.set(xlabel='X (m)',ylabel=label);ax.legend(fontsize=7);ax.grid(alpha=.2)
    finish(fig,output/'vehicle_states')
    if entropy_present:
        entropy_ax.set(xlabel='Real training decisions',ylabel='Entropy coefficient');entropy_ax.legend();finish(entropy_fig,output/'entropy')
    else:plt.close(entropy_fig)
    summary=dict(dataset_version=dataset['dataset_version'],dataset_hash=dataset['dataset_hash'],
        scope='development validation; not held-out test; no assumed ranking',configurations=configurations,
        sources=sources,cases=dataset['validation_scenarios'],metrics=rows,
        definitions='Control-state sample RMSE; heading=wrap(psi-psi_ref); course=wrap(psi+beta-psi_ref). Final is diagnostic only.',
        uncertainty='Single-seed curves have no confidence band. Multiple runs are shown separately; no fabricated uncertainty.')
    aggregates=[]
    for group in sorted({(r['algorithm'],str(r['speed_kmh']),r['kind'],r.get('profile','')) for r in rows if r['kind']!='baseline'}):
        values=[r for r in rows if (r['algorithm'],str(r['speed_kmh']),r['kind'],r.get('profile',''))==group]
        seeds=[r['seed'] for r in values]
        if len(set(seeds))!=len(seeds):raise ValueError('Duplicate algorithm/profile/seed; compare ablations in separate reports')
        item=dict(algorithm=group[0],speed_kmh=group[1],kind=group[2],profile=group[3],n_seeds=len(values))
        for key in ('rmse_y_m','rmse_heading_deg'):
            a=np.asarray([float(r[key]) for r in values]);item[key+'_mean']=float(a.mean());item[key+'_sample_sd']=float(a.std(ddof=1)) if len(a)>1 else None
        aggregates.append(item)
    summary['seed_aggregates']=aggregates
    write_json(output/'summary.json',summary,exclusive=True)
    figures=output/'figures';figures.mkdir(exist_ok=False)
    for file in list(output.glob('*.png'))+list(output.glob('*.pdf')):shutil.move(str(file),figures/file.name)
    def esc(v):return html.escape(str(v))
    display=[('algorithm','Controller'),('kind','Model'),('speed_kmh','km/h'),('rmse_y_m','RMSE y (m)'),('rmse_heading_deg','RMSE heading (°)'),('strong_iy','Iy (%)'),('strong_ih','Iheading (%)'),('legal','Legal'),('qp_failures','QP failures')]
    def value(row,key):
        v=row.get(key,'')
        if v=='':return '—'
        if key in ('strong_iy','strong_ih'):return f'{100*float(v):+.3f}'
        if key in ('rmse_y_m','rmse_heading_deg'):return f'{float(v):.6f}'
        return esc(v)
    def metric_table(items):
        return '<table><thead><tr>'+''.join('<th>'+title+'</th>' for _,title in display)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+value(r,k)+'</td>' for k,_ in display)+'</tr>' for r in items)+'</tbody></table>'
    table=metric_table([r for r in rows if r['kind']=='baseline']+[r for r in rows if r['kind']=='best_legal'])
    table+='<details><summary>最终模型诊断（完整保留，不参与重新选模）</summary>'+metric_table([r for r in rows if r['kind']=='final_diagnostic'])+'</details>'
    sections=[('概览与数据集','dataset_table'),('控制精度与验证','checkpoint_validation'),('双误差分布','checkpoint_pareto'),('训练过程','training_curves'),('TQC 熵系数','entropy'),('跟踪误差与双基线','validation_tracking'),('车辆状态与轨迹','vehicle_states'),('实际学习参数','executed_weights'),('真实样本暴露量','decision_exposure')]
    cards=''.join(f'<section><h2>{esc(title)}</h2><img src="figures/{name}.png" alt="{esc(title)}"><p><a href="figures/{name}.pdf">论文 PDF</a></p></section>' for title,name in sections if (figures/(name+'.png')).exists())
    content=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DRL-MPC 实验总览</title>
<style>body{{font:16px "Times New Roman",SimHei,serif;color:#222;background:white;max-width:1180px;margin:32px auto;padding:0 20px}}h1,h2{{font-family:SimHei,serif}}section{{border-top:1px solid #bbb;margin-top:28px;padding-top:12px}}img{{width:100%;height:auto}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:13px}}td,th{{border-bottom:1px solid #ccc;padding:8px;text-align:right}}a{{color:#333}}</style>
<h1>DRL-MPC 多工况实验总览</h1><p>{esc(dataset['dataset_version'])} · {esc(dataset['dataset_hash'])}</p>
<p>覆盖全部 {len(dataset['validation_scenarios'])} 个开发验证工况；best_legal 来自原验证选模，final 仅诊断。单种子不代表正式排名；不同速度原始回报不可直接比较控制性能。固定 Np 等未学习参数不画作自适应曲线。</p>
<p><a href="metrics.csv">逐工况指标 CSV</a> · <a href="summary.json">配置、模型选择和来源 SHA256</a> · <a href="dataset_statistics.json">样本统计</a></p><div class="scroll">{table}</div>{cards}</html>'''
    (output/'index.html').write_text(content,encoding='utf-8')
    return output/'index.html'


def run_csv(path, monitor=False):
    with Path(path).open(encoding='utf-8-sig',newline='') as file:
        if monitor and not file.readline().startswith('#'):
            raise ValueError(f'Invalid SB3 Monitor header: {path}')
        return list(csv.DictReader(file))


def weight_behavior(traces, config, *, decision_stride=None):
    """Separate requested normalized actions, target weights, and realized weights."""
    from scenario import resolve_config_value
    stride=decision_stride or int(resolve_config_value(config,'rl','decision_steps'))
    max_ratio=float(resolve_config_value(config,'rl','max_weight_ratio_per_decision'))
    result={}
    for key in ('q_y','q_psi','r_delta'):
        choices=list(map(float,resolve_config_value(config,'rl',key+'_values').split(',')))
        low,center,high=choices[0],choices[len(choices)//2],choices[-1]
        requested=np.concatenate([t[f'action_{key}_normalized'][::stride] for t in traces])
        target=np.concatenate([t[f'target_{key}'][::stride] for t in traces])
        applied=np.concatenate([t[key][::stride] for t in traces])
        previous=np.concatenate([np.r_[center,t[key][::stride][:-1]] for t in traces])
        log_applied=np.log(applied/center)
        applied_normalized=log_applied/np.where(log_applied>=0,np.log(high/center),np.log(center/low))
        result[key]=dict(
            decisions=len(requested), neutral_weight=center, min_weight=low, max_weight=high,
            requested_mean=float(requested.mean()),requested_std=float(requested.std()),
            requested_q05=float(np.percentile(requested,5)),requested_q95=float(np.percentile(requested,95)),
            requested_neutral_fraction=float(np.mean(np.abs(requested)<.1)),
            requested_bound_fraction=float(np.mean(np.abs(requested)>=.98)),
            target_median=float(np.median(target)), applied_median=float(np.median(applied)),
            applied_q05=float(np.percentile(applied,5)),applied_q95=float(np.percentile(applied,95)),
            applied_bound_fraction=float(np.mean(np.abs(applied_normalized)>=.98)),
            slew_limited_fraction=float(np.mean(np.abs(np.log(target/previous))>np.log(max_ratio)+1e-9)))
    result['reward_loss_means']={key:float(np.concatenate([t[key] for t in traces]).mean())
        for key in ('reward_y_loss','reward_heading_loss','reward_course_loss','reward_total_loss')}
    return result


def learning_audit(models):
    """Summarize full logs and separate 30-episode windows for each rollout."""
    import json
    summaries={}
    for algorithm,item in models.items():
        run=Path(item['run'])
        monitor=run_csv(run/'train_monitor.csv',True)
        progress=run_csv(run/'training_logs/progress.csv')
        outcomes=[json.loads(line) for line in (run/'solver_train/episode_outcomes.jsonl').read_text().splitlines()]
        rewards=np.array([float(row['r']) for row in monitor])
        if (len(outcomes)!=len(rewards) or len(rewards)<30
            or not all(row['completed'] for row in outcomes)):
            raise ValueError(f'Learning audit requires complete training logs: {run}')
        traces=[control_trace(run/'solver_train'/f"episode_{row['episode']:06d}"/'bridge_trace.csv') for row in outcomes]
        losses={}
        for log_key in ('actor_loss','critic_loss','ent_coef','ent_coef_loss','actor_learning_rate','critic_learning_rate'):
            data=np.array([float(r['train/'+log_key]) for r in progress if r.get('train/'+log_key)])
            if data.size:
                finite=data[np.isfinite(data)]
                losses[log_key]=dict(samples=len(data),nonfinite=len(data)-len(finite),
                    first=float(finite[0]) if len(finite) else None, last=float(finite[-1]) if len(finite) else None,
                    minimum=float(finite.min()) if len(finite) else None, maximum=float(finite.max()) if len(finite) else None)
        summaries[algorithm]=dict(completed_episodes=len(outcomes),training_qp_failures=sum(r['qp_failures'] for r in outcomes),
            peak_ay_mps2=float(max(np.abs(t['body_ay_mps2']).max() for t in traces)),
            peak_beta_deg=float(np.rad2deg(max(np.abs(t['measured_beta_rad']).max() for t in traces))),
            first_30_mean=float(rewards[:30].mean()),
            previous_30_mean=float(rewards[-60:-30].mean()) if len(rewards)>=60 else None,
            last_30_mean=float(rewards[-30:].mean()),last_30_std=float(rewards[-30:].std()),
            last_30_first_10_mean=float(rewards[-30:-20].mean()),last_30_last_10_mean=float(rewards[-10:].mean()),
            last_30_slope=float(np.polyfit(np.arange(30),rewards[-30:],1)[0]),losses=losses,
            first_30_behavior=weight_behavior(traces[:30],item['config']),
            last_30_behavior=weight_behavior(traces[-30:],item['config']))
    return summaries


def weak_budget_comparison(experiment, replay, replay_lock, rows_by_key, models, output, baseline_replay):
    """Compare recorded cohorts without changing which checkpoints were selected."""
    import json
    from algorithms import tqc_target_probe
    from dataset_manager import read_json, sha, write_json
    from evaluate import _tracking_metrics, write_rows
    from evaluate_dual import weak_demo_sources
    algorithms=('ddpg','td3','tqc')
    budget=replay_lock['episodes']
    best_label=f'best_{budget}'
    final_label=f'final_{budget}'
    old_runs=[next((experiment/'training'/key).iterdir()) for key in algorithms]
    _,dataset,_,old_models=weak_demo_sources(experiment,old_runs)
    source=baseline_replay or experiment/'replay'
    source=Path(source).resolve(strict=True)
    old_lock=read_json(source/'replay_lock.json')
    old_file=source/'replay_metrics.csv'
    if (old_lock.get('episodes') is not None or old_lock['dataset_hash']!=dataset['dataset_hash'] or
        old_lock['models']!=old_models or old_lock['replay_metrics_sha256']!=sha(old_file)):
        raise ValueError('Historical 100-episode replay provenance mismatch')
    before={(r['speed_kmh'],r['controller']):r for r in run_csv(old_file) if r['kind']=='best'}
    metric_keys=('rmse_y_m','rmse_heading_deg','rmse_course_deg','peak_y_m','peak_heading_deg',
                 'peak_measured_ay_mps2','peak_measured_beta_deg','qp_failures','terminated','legal')
    comparisons=[]
    policy_traces={}
    for speed in ('70','65','75'):
        for algorithm in algorithms:
            old=before[(speed,algorithm)]
            best=rows_by_key[(speed,algorithm,'best')]
            final=rows_by_key[(speed,algorithm,'final')]
            trace=Path(old['trace'])
            if (old['experiment_signature']!=best['experiment_signature'] or old['parsfile_sha256']!=best['parsfile_sha256']
                or old['model_sha256']!=old_models[algorithm]['model_sha256']['best'] or sha(trace)!=old['trace_sha256']):
                raise ValueError(f'Unexpected 100-episode case or model: {algorithm} {speed}')
            recomputed=_tracking_metrics(trace)
            if any(not np.isclose(float(old[k]),recomputed[k],rtol=0,atol=1e-10) for k in ('rmse_y_m','rmse_heading_deg','rmse_course_deg')):
                raise ValueError(f'Unexpected 100-episode metric values: {algorithm} {speed}')
            cohorts={'best_100':old,best_label:best,final_label:final}
            row=dict(algorithm=algorithm,speed_kmh=int(speed),split=best['split'])
            for name,metrics in cohorts.items():
                row.update({name+'_'+k:metrics[k] for k in metric_keys})
            for key in ('rmse_y_m','rmse_heading_deg'):
                row[best_label+'_vs_best_100_'+key+'_gain_pct']=100*(1-float(best[key])/float(old[key]))
                row[final_label+'_minus_'+best_label+'_'+key]=float(final[key])-float(best[key])
            comparisons.append(row)
            if algorithm=='tqc':
                policy_traces[speed]={name:weight_behavior([control_trace(r['trace'])],
                    (old_models if name=='best_100' else models)[algorithm]['config']) for name,r in cohorts.items()}
    write_rows(output/'training_comparison.csv',comparisons)

    # Probe the saved frozen networks on each policy's observed states and a common input.
    files=replay_lock['tqc_observation_sha256']
    for relative,digest in files.items():
        if sha(replay/relative)!=digest:
            raise ValueError(f'TQC transition source changed: {relative}')
    common='case_70/tqc_best/observations.jsonl'
    probes={}
    for name,model,relative in (
        ('best_100',old_models['tqc']['models']['best'],'audit/tqc_best100_probe/observations.jsonl'),
        (best_label,models['tqc']['models']['best'],common),
        (final_label,models['tqc']['models']['final'],'case_70/tqc_final/observations.jsonl')):
        for kind,rel in [('own',relative),('shared',common)]:
            transitions=[json.loads(line) for line in (replay/rel).read_text().splitlines()]
            probes[name+'_'+kind]=dict(transition_source=rel,source_sha256=files[rel],
                                       **tqc_target_probe(model,transitions))
    stages={'100':learning_audit(old_models),str(budget):learning_audit(models)}
    matched_prefix={}
    for algorithm in algorithms:
        previous=run_csv(Path(old_models[algorithm]['run'])/'train_monitor.csv',True)
        current=run_csv(Path(models[algorithm]['run'])/'train_monitor.csv',True)
        prefix=min(len(previous),len(current))
        matched_prefix[algorithm]=dict(episode_count=prefix,
            max_abs_return_difference=max(abs(float(a['r'])-float(b['r'])) for a,b in zip(previous,current)),
            step_lengths_match=all(int(a['l'])==int(b['l']) for a,b in zip(previous,current)))
    for name,cohort in [('100',old_models),(str(budget),models)]:
        for algorithm,item in cohort.items():
            selection=read_json(Path(item['run'])/'checkpoint_selection.json')
            checkpoints=[r for r in selection['checkpoints'] if not r['diagnostic_only']]
            stages[name][algorithm]['checkpoint_count']=len(checkpoints)
            stages[name][algorithm]['first_joint_checkpoint']=next((Path(r['checkpoint']).name
                for r in checkpoints if r['strong_dual']),None)
            stages[name][algorithm]['worst_case_score_sequence']=[
                [int(Path(r['checkpoint']).stem.split('_')[1]),r['score']] for r in checkpoints]
    audit=dict(training=stages,tqc_by_speed=policy_traces,target_probes=probes,matched_prefix=matched_prefix,
        target_scope=f'Frozen networks, recorded 70 km/h transitions, 16 sampled actions/state. '
                     f'The shared set is the {best_label} rollout. These targets are offline diagnostics of frozen models.',
        previous_replay_sha256=sha(old_file),previous_models=old_models)
    write_json(output/'audit/learning_diagnostics.json',audit,exclusive=True)
    return comparisons,old_models


def validation_rankings(rows):
    """Rank each error separately on the two development speeds."""
    cohort=[r for r in rows if r['split']=='validation' and r['kind']=='best']
    grouped={key:[r for r in cohort if r['controller']==key] for key in ('ddpg','td3','tqc')}
    if any({r['speed_kmh'] for r in group}!={'65','75'} for group in grouped.values()):
        raise ValueError('Validation rankings require both cases for every selected policy')
    by_algorithm={}
    for key,group in grouped.items():
        worst=min((float(r[field]),int(r['speed_kmh']),field) for r in group
                  for field in ('iy_percent','iheading_percent'))
        by_algorithm[key]=dict(mean_lateral_m=float(np.mean([float(r['rmse_y_m']) for r in group])),
            mean_heading_deg=float(np.mean([float(r['rmse_heading_deg']) for r in group])),
            full_dual_improvement=all(r['legal']=='True' and float(r['iy_percent'])>0 and
                                      float(r['iheading_percent'])>0 for r in group),
            worst_gain_pct=worst[0],worst_speed_kmh=worst[1],worst_metric=worst[2])
    return dict(method='Equal-weight mean across the 65 and 75 km/h cases, one seed',
        lateral=sorted(grouped,key=lambda key:by_algorithm[key]['mean_lateral_m']),
        heading=sorted(grouped,key=lambda key:by_algorithm[key]['mean_heading_deg']),
        policies=by_algorithm)


def training_episode_axis(algorithm, monitor, progress, validation, run, *, validation_source='joint_validation.csv'):
    """Map logged decision coordinates to the number of fully completed episodes."""
    lengths=np.asarray([int(row['l']) for row in monitor],dtype=np.int64)
    if not len(lengths) or np.any(lengths<=0):
        raise ValueError('Episode axis requires positive, complete Monitor lengths')
    ends=np.cumsum(lengths)
    rows=[]

    def add(step, metric, value, source, line, *, checkpoint='', case='', diagnostic=False):
        if not 0<=step<=ends[-1] or not np.isfinite(value):
            raise ValueError(f'Training evidence outside the physical interaction budget: {source}:{line}')
        episode=int(np.searchsorted(ends,step,side='right'))
        start=int(ends[episode-1]) if episode else 0
        rows.append(dict(algorithm=algorithm,actual_decisions=step,completed_episode=episode,
            decisions_into_next_episode=step-start,checkpoint_name=checkpoint,
            source_log=str(run/source),source_line=line,metric=metric,value=value,
            case=case,diagnostic_only=diagnostic))

    for line,(step,row) in enumerate(zip(ends,monitor,strict=True),3):
        add(int(step),'return',float(row['r']),'train_monitor.csv',line)
    for line,row in enumerate(progress,2):
        for metric in ('actor_loss','critic_loss','ent_coef'):
            if row.get('train/'+metric):
                add(int(row['time/total_timesteps']),metric,float(row['train/'+metric]),
                    'training_logs/progress.csv',line)
    for line,row in enumerate(validation,2):
        checkpoint=Path(row['checkpoint']).name
        diagnostic=row['diagnostic_only']=='True'
        step=int(ends[-1]) if diagnostic else int(Path(checkpoint).stem.split('_')[1])
        for metric in ('rmse_y_m','rmse_heading_deg'):
            add(step,metric,float(row[metric]),validation_source,line,
                checkpoint=checkpoint,case=row['case'],diagnostic=diagnostic)
    return rows


def full4_training_tables(logs, models, rows, output, *, wave_balance=False):
    from evaluate import write_rows

    axis={}
    summaries=[]
    for key,item in models.items():
        run=Path(item['run'])
        validation_source='checkpoint_segment_metrics.csv' if wave_balance else 'joint_validation.csv'
        mapping=training_episode_axis(key,*logs[key],run,validation_source=validation_source)
        counts={}
        for row in mapping:
            group=(row['metric'],row['completed_episode'],row['case'],row['diagnostic_only'])
            counts[group]=counts.get(group,0)+1
        for row in mapping:
            group=(row['metric'],row['completed_episode'],row['case'],row['diagnostic_only'])
            row['samples_in_episode']=counts[group]
        axis[key]=mapping
        returns=[row['value'] for row in mapping if row['metric']=='return']
        log_rows=[row for row in mapping if row['checkpoint_name']==item['best_checkpoint']]
        selected=[r for r in rows if r['controller']==key and r['kind']=='best']
        passed=({'dual_segment_passed':item['best_joint'],
                 'dual_segment_margin_2pct':item['selection']['best']['margin_2pct']}
                if wave_balance else {'strong_joint_passed':item['best_joint']})
        summaries.append(dict(algorithm=key,completed_episodes=len(returns),
            actual_decisions=item['collected_decisions'],sb3_timesteps=item['sb3_timesteps'],
            replay_buffer_size=item['final_replay_decisions'],gradient_updates=item['gradient_updates'],
            training_qp_failures=sum(r['qp_failures'] for r in item['exposure'].values()),
            best_checkpoint=item['best_checkpoint'],best_episode=log_rows[0]['completed_episode'],
            best_checkpoint_decisions=log_rows[0]['actual_decisions'],
            final_checkpoint='final_model.zip',final_episode=len(returns),**passed,
            best_np_min=min(int(r['np_min']) for r in selected),
            best_np_max=max(int(r['np_max']) for r in selected),target_entropy=item.get('target_entropy',''),
            first_30_return=float(np.mean(returns[:30])),previous_30_return=float(np.mean(returns[-60:-30])),
            last_30_return=float(np.mean(returns[-30:])),last_30_sd=float(np.std(returns[-30:]))))
    write_rows(output/'training_episode_axis.csv',[row for cohort in axis.values() for row in cohort])
    write_rows(output/'training_summary.csv',summaries)
    return axis


def full4_history(experiment, current, output, baseline_replay, history_300, *, verify_test_payload=True):
    from dataset_manager import read_json, sha
    from evaluate import _tracking_metrics,write_rows
    from evaluate_dual import weak_demo_sources

    by_key={(row['speed_kmh'],row['controller'],row['kind']):row for row in current}
    metrics=('rmse_y_m','rmse_heading_deg','rmse_course_deg','peak_y_m','peak_heading_deg',
             'iy_percent','iheading_percent','qp_failures','legal')
    history=[]

    def add(episodes,profile,rows):
        for row in rows:
            if row['kind'] not in ('best','final'):
                continue
            history.append(dict(episodes=episodes,policy_profile=profile,algorithm=row['controller'],
                kind=row['kind'],speed_kmh=row['speed_kmh'],split=row['split'],
                model_sha256=row['model_sha256'],trace_sha256=row['trace_sha256'],
                **{key:row[key] for key in metrics}))

    for budget,source in ((100,baseline_replay or experiment/'replay'),(300,history_300)):
        source=Path(source).resolve(strict=True)
        prior=read_json(source/'replay_lock.json')
        file=source/'replay_metrics.csv'
        prior_runs=[item['run'] for item in prior['models'].values()]
        _,_,_,locked=weak_demo_sources(experiment,prior_runs,
            episodes=None if budget==100 else budget,eval_frequency=prior.get('eval_frequency'),
            verify_test_payload=verify_test_payload)
        if sha(file)!=prior['replay_metrics_sha256'] or prior['models']!=locked:
            raise ValueError(f'Historical {budget}-episode models or replay metrics changed')
        old=run_csv(file)
        if len(old)!=len(current) or len({(r['speed_kmh'],r['controller'],r['kind']) for r in old})!=len(current):
            raise ValueError('Historical replay does not cover the same controller groups and speeds')
        for row in old:
            now=by_key[(row['speed_kmh'],row['controller'],row['kind'])]
            if (row['experiment_signature']!=now['experiment_signature'] or
                row['parsfile_sha256']!=now['parsfile_sha256'] or sha(row['trace'])!=row['trace_sha256'] or
                (row['kind']!='fixed' and row['model_sha256']!=locked[row['controller']]['model_sha256'][row['kind']])):
                raise ValueError(f'Historical {budget}-episode trace, case or model changed')
            actual=_tracking_metrics(row['trace'])
            for key in metrics[:3]:
                if not np.isclose(float(row[key]),actual[key],rtol=0,atol=1e-10):
                    raise ValueError(f'Historical {budget}-episode error metrics do not reproduce: {row["trace"]}')
        add(budget,'weights3',old)
    add(500,'full4',current)
    write_rows(output/'historical_comparison.csv',history)


def read_neutral_extension(neutral, replay, dataset_hash):
    from dataset_manager import read_json,sha
    from evaluate_dual import neutral_rank
    from train import controller_config_hashes

    source=Path(neutral).resolve(strict=True)
    lock=read_json(source/'neutral_lock.json')
    for key,file in (('selection_sha256',source/'neutral_selection.json'),
                     ('neutral_metrics_sha256',source/'neutral_metrics.csv'),
                     ('source_replay_lock_sha256',replay/'replay_lock.json')):
        if sha(file)!=lock[key]:
            raise ValueError(f'Neutral MPC source digest differs: {file}')
    selected=read_json(source/'neutral_selection.json')
    plan=read_json(source/'search_plan.json')
    if (plan['dataset_hash']!=dataset_hash or
        plan['source_replay_lock_sha256']!=lock['source_replay_lock_sha256'] or
        sha(source/'search_plan.json')!=selected['plan_sha256'] or
        sha(source/'candidate_metrics.csv')!=selected['candidate_metrics_sha256'] or
        controller_config_hashes(Path(selected['config']))!=selected['config_sha256']):
        raise ValueError('Neutral MPC experiment configuration or candidate evidence changed')
    candidates=run_csv(source/'candidate_metrics.csv')
    if len(candidates)!=plan['candidate_budget']:
        raise ValueError('Incomplete neutral MPC candidate results')
    rank_columns=('candidate','gap_y_percent','rmse_heading_deg','steering_rate_rms_degps','stability_margin')
    legal=[{k:float(r[k]) for k in rank_columns} for r in candidates if r['legal']=='True']
    if min(legal,key=neutral_rank)!= {k:float(selected['selected'][k]) for k in rank_columns}:
        raise ValueError('Neutral selection does not match the frozen rank')
    rows=run_csv(source/'neutral_metrics.csv')
    if ({(r['speed_kmh'],r['controller'],r['kind']) for r in rows}!=
        {(speed,'neutral_mpc','fixed') for speed in ('70','65','75')} or
        len(rows)!=3 or lock['safe_all_speeds']!=all(r['legal']=='True' for r in rows)):
        raise ValueError('Unexpected neutral replay set')
    return source,rows,selected,lock


def load_wave_extension(extension, replay, wave, development, models, neutral_lock):
    from dataset_manager import read_json,sha
    from dual_segment import qualified_model,report_cohort

    extension=Path(extension).resolve(strict=True)
    plan=read_json(extension/'plan.json'); seal=read_json(extension/'extension_lock.json')
    if (sha(extension/'plan.json')!=seal['plan_sha256'] or
        sha(extension/'replay_metrics.csv')!=seal['replay_metrics_sha256'] or
        sha(replay/'replay_lock.json')!=plan['replay_lock_sha256'] or
        sha(plan['dataset_manifest'])!=plan['dataset_manifest_sha256'] or
        neutral_lock['selection_sha256']!=plan['neutral_selection_sha256'] or
        any(sha(qualified_model(item))!=plan['model_sha256'][k] for k,item in models.items())):
        raise ValueError('Wave extension case, models or replay evidence does not match its lock')
    cases,catalog,registry=report_cohort(plan['dataset_manifest'],plan['case_ids'],wave,development,plan['end_m'])
    if sha(registry)!=plan['registry_sha256'] or catalog['dataset_hash']!=plan['dataset_hash']:
        raise ValueError('Frozen catalog or registry differs from extension plan')
    rows=run_csv(extension/'replay_metrics.csv')
    if any(cases[int(r['speed_kmh'])]['role']!='extension_diagnostic' or
           cases[int(r['speed_kmh'])]['scenario_id']!=r['scenario_id'] or r['kind']=='final' for r in rows):
        raise ValueError('New report replays must belong exclusively to extension cases and use qualified best policies')
    return cases,catalog,rows,plan,seal


def wave_report_evidence(replay,replay_lock,lock,rows,models,logs,output,cases,end_m):
    import shutil
    from dataset_manager import read_json,sha,write_json
    from dual_segment import METRICS,aggregate,diagnostic_minimum,measure,score_case
    from evaluate import write_rows
    from scenario_strong import independent_errors

    if sha(replay/'wave_replay_metrics.csv')!=replay_lock['wave_replay_metrics_sha256']:
        raise ValueError('Frozen wave replay metrics changed')
    raw_new=run_csv(replay/'wave_replay_metrics.csv')
    recorded={(r['controller'],r['speed_kmh'],r['kind']):r for r in raw_new}
    old_ids={(key,str(s),kind) for s,c in cases.items() if c['role']!='extension_diagnostic'
             for key in models for kind in ('best','final')}
    if set(recorded)!=old_ids or len(raw_new)!=len(old_ids):
        raise ValueError('Incomplete wave comparison replays')
    comparisons, segments, audit=[],[],[]
    maximum=0.
    for speed,case in cases.items():
        group=[r for r in rows if int(r['speed_kmh'])==speed]
        bounds=case['bounds_m']
        data={r['trace']:control_trace(r['trace']) for r in group}
        fixed={r['controller']:measure(data[r['trace']],bounds) for r in group if r['kind']=='fixed'}
        if str(speed) in lock['baselines']:
            for key,metrics in fixed.items():
                frozen=lock['baselines'][str(speed)][key]
                trace=next(r['trace'] for r in group if r['controller']==key)
                if sha(trace)!=frozen['trace_sha256'] or any(metrics[k]!=frozen[k] for k in metrics):
                    raise ValueError('Original Weak/Neutral segment evidence changed')
        for row in group:
            trace=row['trace']; kind=row['kind']; controller=row['controller']
            m=measure(data[trace],bounds)
            independent=independent_errors(trace,bounds,full_metrics=True)
            for k,v in independent.items():
                value=m.get(k,row.get(k))
                if v is None and value in (None,''):
                    continue
                if v is None or value in (None,'') or abs(v-float(value))>1e-10:
                    raise ValueError(f'Independent segment metric differs: {k} in {trace}')
                maximum=max(maximum,abs(v-float(value)))
            audit.append(dict(scenario_id=case['scenario_id'],controller=controller,kind=kind,
                              trace_sha256=row['trace_sha256'],**independent))
            if kind!='final':
                for i in (1,2):
                    segments.append(dict(scenario_id=case['scenario_id'],speed_kmh=speed,role=case['role'],
                        controller=controller,segment=i,start_m=bounds[i-1],end_m=bounds[i],
                        end_inclusive=i==2,samples=m[f'samples{i}'],peak_y_m=m[f'peak{i}'],rmse_y_m=m[f'rmse{i}'],
                        peak_heading_deg=m[f'heading_peak{i}'],rmse_heading_deg=m[f'heading_rmse{i}']))
                row.update({k:'' if m[k] is None else str(m[k]) for k in METRICS})
            if kind=='fixed':
                continue
            score=score_case(data[trace],bounds,fixed,legal=row['legal']=='True',allow_missing_baseline=True)
            # No segment gate can pass if either fixed comparator fails the run.
            if any(r['legal']!='True' for r in group if r['kind']=='fixed'):
                score.update(passed=False,margin_2pct=False,unmet=[*score['unmet'],'fixed_reference_not_legal'])
            if case['role']!='extension_diagnostic':
                match=recorded[controller,str(speed),kind]
                for k in (*METRICS,'rmse_y_m','rmse_heading_deg','gmin'):
                    if not np.isclose(float(match[k]),score[k],rtol=0,atol=1e-10):
                        raise ValueError(f'Frozen wave metric changed: {k} in {trace}')
                if (sha(trace)!=match['trace_sha256'] or str(score['passed'])!=match['passed']):
                    raise ValueError('Original wave replay acceptance or trace changed')
            comparisons.append(dict(scenario_id=case['scenario_id'],role=case['role'],speed_kmh=speed,
                controller=controller,kind=kind,trace=trace,trace_sha256=row['trace_sha256'],
                completed=row['terminated']=='True' and float(row['distance_m'])>=end_m,
                peak_ay_mps2=independent['peak_measured_ay_mps2'],
                peak_beta_deg=independent['peak_measured_beta_deg'],qp_failures=int(row['qp_failures']),**score))
    write_rows(output/'peak_comparison.csv',comparisons)
    write_rows(output/'segment_metrics.csv',segments)
    write_rows(output/'audit/independent_wave_metrics.csv',audit)
    write_json(output/'audit/independent_wave_metrics.json',dict(rows=len(audit),
        metrics_per_row=len(independent),max_absolute_error=maximum),exclusive=True)
    root=Path(replay_lock['wave_lock']).parent
    new_checkpoints,histories,diagnostics=[],[],[]
    for algo,model in models.items():
        ends=np.cumsum([int(r['l']) for r in logs[algo][0]])
        for item in model['selection']['candidates']:
            step=int(item['decisions'])
            histories.append(dict(algorithm=algo,actual_decisions=step,
                episode=int(np.searchsorted(ends,step,side='right')),checkpoint=Path(item['checkpoint']).name,
                diagnostic_only=item['diagnostic_only'],gmin=item['gmin'],legal=item['legal'],
                passed=item['passed'],margin_2pct=item['margin_2pct']))
        new_checkpoints.extend(dict(algorithm=algo,**r) for r in logs[algo][2])
        best=[r for r in comparisons if r['controller']==algo and r['kind']=='best']
        dev=aggregate([r for r in best if r['role']=='development_validation'])
        selected=model['selection']['best']
        if any(dev[k]!=selected[k] for k in ('gmin','passed','margin_2pct','unmet')):
            raise ValueError('Historical checkpoint selection changed')
        worst=diagnostic_minimum([r['gmin'] for r in best])
        diagnostics.append(dict(algorithm=algo,historical_development_gmin=dev['gmin'],
            five_case_diagnostic_gmin=worst,report_cases=len(best),safe_cases=sum(r['legal'] for r in best),
            passed_cases=sum(r['passed'] for r in best),all_report_cases_passed=all(r['passed'] for r in best),
            worst_speeds=';'.join(str(r['speed_kmh']) for r in best if worst is not None and r['gmin']==worst)))
    write_rows(output/'checkpoint_segment_metrics.csv',new_checkpoints)
    write_rows(output/'checkpoint_gmin_history.csv',histories)
    write_rows(output/'five_case_gmin.csv',diagnostics)
    for name in ('wave_lock.json','wave_preflight.json','reward_numeric_audit.csv','reward_numeric_audit.json',
                 'all_checkpoint_segment_metrics.csv','dual_segment_candidates.csv'):
        shutil.copy2(root/name,output/'audit'/name)
    result=dict(kind='dual_segment_prospective_selection',bounds_m=lock['bounds_m'],
        new={key:item['selection'] for key,item in models.items()},
        diagnostics=diagnostics,source_replay_metrics_sha256=replay_lock['wave_replay_metrics_sha256'],
        criteria='Strict positive improvements in all four metrics at both speeds; legal; full error no worse than Neutral; maximize Gmin')
    write_json(output/'dual_segment_selection.json',result,exclusive=True)
    return result,comparisons,histories


def render_strong_appendix(source, output, *, wave_replay=None):
    """Render the static tuning audit offline from verified result tables."""
    import shutil
    from dataset_manager import read_json, sha
    from paper_style import configure, finish
    from scenario_strong import OBJECTIVES

    source,output=Path(source).resolve(strict=True),Path(output).resolve()
    audit=source/'audit'
    summary=read_json(source/'strong_mpc_tuning_summary.json')
    lock=read_json(audit/'strong_drl_audit_lock.json')
    registry=source/'strong_case_map.json'
    plan=source/'search_plan.json'
    cases=source/'strong_case_comparison.csv'
    policies=audit/'strong_case_drl_audit.csv'
    evidence=((cases,summary['comparison_sha256']),(registry,summary['map_sha256']),
              (registry,lock['map_sha256']),(plan,read_json(registry)['plan_sha256']),(policies,lock['audit_sha256']))
    if not lock['unchanged'] or any(sha(p)!=h for p,h in evidence):
        raise ValueError('Strong MPC appendix evidence hash mismatch')
    if wave_replay is not None:
        wave_file=Path(wave_replay).resolve()/'wave_replay_metrics.csv'
        if lock['source_hashes'].get(str(wave_file)) != sha(wave_file):
            raise ValueError('Appendix refers to a different frozen DRL wave replay')
    output.mkdir(parents=True,exist_ok=False)
    figures=output/'figures'; figures.mkdir()
    for file in (plan,cases,policies,audit/'strong_drl_audit_lock.json',
                 *(source/name for name in ('strong_parameters_by_speed.csv','strong_mpc_case_metrics.csv',
                                             'strong_mpc_tuning_summary.json'))):
        shutil.copy2(file,output/file.name)
    ids={}
    for entry in summary['cases'].values():
        scenario_dir=source/entry['scenario_id']
        dest=output/'candidates'/entry['scenario_id']; dest.mkdir(parents=True)
        for name in ('candidate_metrics.csv','local_plan.json','selection.json'):
            if (scenario_dir/name).exists():
                shutil.copy2(scenario_dir/name,dest/name)
        ids[entry['scenario_id']]=entry
    rows={(r['scenario_id'],r['mode']):r for r in run_csv(cases)}
    ordered=sorted(ids,key=lambda key:(float(ids[key]['target_speed_kmh']),key))
    speeds=[f'{ids[key]["target_speed_kmh"]:g}' for key in ordered]
    labels=[speed if speeds.count(speed)==1 else f'{speed}\n{key[-6:]}' for speed,key in zip(speeds,ordered)]
    x=np.arange(len(ordered))
    configure()
    names={'np':'Np','q_y':'Qy','q_psi':'Qpsi','r_delta':'Rdelta',
           'rmse_y_m':'横向 RMSE (m)','rmse_heading_deg':'车身航向 RMSE (°)',
           'peak1':'第一段横向峰值','peak2':'第二段横向峰值','rmse1':'第一段横向 RMSE','rmse2':'第二段横向 RMSE'}
    plots=[]

    def bars(filename, keys, *, gains=False):
        fig,axes=plt.subplots(1 if len(keys)==2 else 2,2,figsize=(8,3.3 if len(keys)==2 else 5.5))
        for ax,key in zip(axes.flat,keys,strict=True):
            if gains:
                ax.bar(x,[float(rows[k,'scenario'][key+'_improvement_percent']) for k in ordered],
                       color='white',edgecolor='black',hatch='/',width=.44)
                ax.axhline(0,color='0.55',linewidth=.6)
                ax.set_ylabel('改善率 (%)')
            else:
                for mode,name,offset,hatch in (('uniform','统一 Strong MPC',-.19,''),
                                               ('scenario','分工况 Strong MPC',.19,'//')):
                    ax.bar(x+offset,[float(rows[k,mode][key]) for k in ordered],width=.38,color='white',
                           edgecolor='black',hatch=hatch,label=name)
            ax.set(title=names[key],xticks=x,xticklabels=labels,xlabel='目标车速 (km/h)')
        if not gains:
            axes.flat[0].legend(fontsize=8)
        finish(fig,figures/filename)
        plots.append(filename)

    bars('strong_parameters',('np','q_y','q_psi','r_delta'))
    bars('strong_full_rmse',OBJECTIVES[:2])
    bars('strong_segment_gains',OBJECTIVES[2:],gains=True)
    drl={(r['scenario_id'],r['algorithm'],r['kind']):r for r in run_csv(policies)}
    fig,axes=plt.subplots(2,2,figsize=(8.8,6.1),sharex=True)
    for index,kind in enumerate(('best','final')):
        for j,(field,title) in enumerate((('iy','横向'),('iheading','车身航向'))):
            ax=axes[index,j]
            for algo,marker in (('ddpg','o'),('td3','s'),('tqc','^')):
                for prefix,style,width in (('legacy','--',.85),('scenario','-',1.3)):
                    ax.plot(x,[100*float(drl[k,algo,kind][f'{prefix}_strong_{field}']) for k in ordered],
                            color='black',lw=width,ls=style,marker=marker,mfc='white',
                            label=algo.upper()+(' · 统一' if prefix=='legacy' else ' · 分工况'))
            ax.axhline(0,color='0.55',linewidth=.6)
            ax.set(title=f'{kind} · {title}',ylabel='改善率 (%)',xticks=x,xticklabels=labels)
            if index==1: ax.set_xlabel('目标车速 (km/h)')
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,fontsize=8)
    fig.tight_layout(rect=(0,0,1,.88))
    finish(fig,figures/'strong_drl_references',layout=False)
    plots.append('strong_drl_references')
    cards=''.join(f'<figure><img src="figures/{key}.png" alt="{key}"><figcaption><a href="figures/{key}.pdf">PDF</a></figcaption></figure>'
                  for key in plots)
    links=' · '.join(f'<a href="{name}">{label}</a>' for name,label in (
        ('strong_mpc_case_metrics.csv','固定 MPC 指标'),('strong_parameters_by_speed.csv','参数'),
        ('strong_case_drl_audit.csv','best／final 审计'),('strong_mpc_tuning_summary.json','搜索摘要'),
        ('search_plan.json','冻结预算'),('strong_drl_audit_lock.json','模型和历史指标锁')))
    candidates=' · '.join(f'<a href="candidates/{key}/selection.json">{html.escape(label)} km/h 选择</a>'
                        +(f' · <a href="candidates/{key}/candidate_metrics.csv">全部候选</a>' if key in read_json(plan)['tune'] else '')
                        for key,label in zip(ordered,speeds))
    table=[]
    for key in ordered:
        row=rows[key,'scenario']
        values=[f'{float(row["target_speed_kmh"]):g}',*[row[k] for k in ('np','q_y','q_psi','r_delta')],
                *[f'{float(row[k]):.6f}' for k in OBJECTIVES],
                *[f'{float(row[k+"_improvement_percent"]):+.4f}%' for k in OBJECTIVES[:2]]]
        table.append('<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in values)+'</tr>')
    headings=''.join(f'<th>{value}</th>' for value in ('km/h','Np','Qy','Qpsi','Rdelta','横向 (m)','航向 (°)',
                     'Peak1 (m)','Peak2 (m)','RMSE1 (m)','RMSE2 (m)','Iy','Iheading'))
    (output/'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>分工况 Strong MPC 审计</title>
<style>body{{font:16px "Times New Roman",SimHei,serif;max-width:1000px;margin:32px auto;padding:0 20px}}
figure{{max-width:830px;margin:1.5em auto}}img{{width:100%;height:auto}}figcaption{{text-align:center}}
.table{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap}}th,td{{padding:6px;border-bottom:1px solid #ddd;text-align:right}}</style>
<h1>分工况 Strong MPC 审计</h1><p>统一参数用于跨速度的固定控制器比较。分工况参数来自已知工况的闭环整定。</p>
<p>DDPG、TD3、TQC 的 best 和 final 均按原模型锁复放。原双区段 Gmin 继续以 Weak／Neutral 的逐项较优值为参考。</p>
<p>{links}</p><p>{candidates}</p><div class="table"><table><thead><tr>{headings}</tr></thead>
<tbody>{''.join(table)}</tbody></table></div>{cards}</html>''',encoding='utf-8')
    return output/'index.html'


def wave_coverage(cases, catalog, rows, end_m):
    found={c['scenario_id'] for c in cases.values()}
    coverage=[]
    for speed,case in cases.items():
        active=[r for r in rows if int(r['speed_kmh'])==speed and r['kind']!='final']
        coverage.append(dict(scenario_id=case['scenario_id'],speed_kmh=speed,road_friction=case['road_friction'],
            dataset_split=case['split'],role=case['role'],used_for_training=case['role']=='training_diagnostic',
            used_for_selection=case['role']=='development_validation',replayed=True,
            replay_complete=all(r['terminated']=='True' and r['truncated']=='False' and r['failed']=='False'
                                and float(r['distance_m'])>=end_m for r in active),
            used_for_report_metrics=True,exclusion_reason=None,
            **{k:case[k] for k in ('experiment_signature','simfile_sha256','parsfile_sha256','vehicle_sha256',
                                   'io_sha256','reference_numeric_sha256','grip_sha256','bounds_m')}))
    for key,record in catalog['scenarios'].items():
        if key not in found:
            reserved=record['split']=='test'
            coverage.append(dict(scenario_id=key,speed_kmh=record['target_speed_kmh'],road_friction=record['road_friction'],
                dataset_split=record['split'],role='reserved_test' if reserved else 'not_requested',
                used_for_training=False,used_for_selection=False,replayed=False,replay_complete=False,
                used_for_report_metrics=False,exclusion_reason='reserved_test' if reserved else 'not_in_explicit_cohort'))
    return coverage


def render_weak_demo(experiment, replay, runs, output, *, baseline_replay=None, history_300=None, neutral=None,
                     strong_tuning=None,wave_extension=None):
    """Rebuild the four-controller report from locked offline replay and training evidence."""
    import shutil
    from dataset_manager import read_json, sha, write_json
    from evaluate import _tracking_metrics, write_rows
    from evaluate_dual import stable_legal,weak_demo_sources, weak_gap_review, weak_lock
    from scenario import resolve_config_value
    from paper_style import configure, demo_bars, demo_line, DEMO_STYLE, finish

    experiment,replay,output=(Path(p).resolve() for p in (experiment,replay,output))
    replay_lock=read_json(replay/'replay_lock.json')
    wave='wave_lock' in replay_lock
    if wave_extension and not wave:
        raise ValueError('A diagnostic extension requires the frozen wave experiment')
    episodes=replay_lock.get('episodes')
    frequency=replay_lock.get('eval_frequency')
    lock_source=Path(replay_lock.get('experiment_lock',experiment/'preflight/experiment_lock.json'))
    if 'experiment_lock' in replay_lock and sha(lock_source)!=replay_lock['experiment_lock_sha256']:
        raise ValueError('Replay experiment lock changed')
    if wave:
        from dual_segment import wave_sources
        if not neutral or sha(replay_lock['wave_lock'])!=replay_lock['wave_lock_sha256']:
            raise ValueError('Wave report requires its independent lock and fixed Neutral MPC evidence')
        wave_lock,dataset,sets,models=wave_sources(replay_lock['wave_lock'],runs)
        lock,_,_,_,_=weak_lock(experiment,lock_source,verify_test_payload=False)
        old_replay=Path(wave_lock['source_replay_lock']).parent
    else:
        lock,dataset,sets,models=weak_demo_sources(experiment,runs,episodes=episodes,eval_frequency=frequency,
                                                 experiment_lock=lock_source,verify_test_payload=neutral is None)
    full4=lock.get('action_profile')=='full4'
    if full4 and not wave and history_300 is None:
        raise ValueError('Four-action report requires the original 300-episode comparison replay')
    if (replay_lock['dataset_hash']!=dataset['dataset_hash'] or replay_lock['models']!=models or
        sha(replay/'replay_metrics.csv')!=replay_lock['replay_metrics_sha256']):
        raise ValueError('Replay manifest, frozen models or metrics hash mismatch')
    rows=run_csv(replay/'replay_metrics.csv')
    fixed_controls=('weak_mpc',)
    if neutral:
        if not full4:
            raise ValueError('Neutral comparison requires the locked full4 run')
        neutral_source,neutral_rows,neutral_selection,neutral_lock=read_neutral_extension(
            neutral,old_replay if wave else replay,wave_lock['source_dataset_hash'] if wave else dataset['dataset_hash'])
        rows.extend(neutral_rows)
        fixed_controls+=('neutral_mpc',)
    controls=fixed_controls+('ddpg','td3','tqc')
    cases={int(case['target_speed_kmh']):dict(case,split=split)
           for split in ('train','validation') for case in sets[split]}
    if wave:
        from dual_segment import qualified_model
        qualified={key:str(qualified_model(item)) for key,item in models.items()}
        end_m=float(resolve_config_value(wave_lock['policy_config'],'simulation','distance_m'))
        if wave_extension:
            cases,catalog,additional,extension_plan,extension_seal=load_wave_extension(
                wave_extension,replay,wave_lock,sets,models,neutral_lock)
            if extension_plan['end_m']!=end_m:
                raise ValueError('Extension end station differs from the frozen wave experiment')
            rows.extend(additional)
        else:
            catalog=dataset
            cases={s:dict(c,role='training_diagnostic' if c['split']=='train' else 'development_validation',
                          road_friction=catalog['scenarios'][c['scenario_id']]['road_friction'],
                          bounds_m=wave_lock['bounds_m']) for s,c in sorted(cases.items())}
    speeds=tuple(cases) if wave else (70,65,75)
    if neutral:
        rows.sort(key=lambda row:(speeds.index(int(row['speed_kmh'])),controls.index(row['controller']),
                                  row['kind']=='final'))
    wanted={(str(speed),controller,kind) for speed in speeds for controller in controls
            for kind in (('fixed',) if controller in fixed_controls else ('best',) if wave and
                         cases[speed]['role']=='extension_diagnostic' else ('best','final'))}
    rows_by_key={(r['speed_kmh'],r['controller'],r['kind']):r for r in rows}
    if set(rows_by_key)!=wanted or len(rows)!=len(wanted):
        raise ValueError('Missing or duplicated fixed or policy replays')
    columns={
        'rmse_y_m':'Lateral RMSE (m)', 'rmse_heading_deg':'Heading RMSE (°)',
        'iy_percent':'Iy (%)', 'iheading_percent':'Iheading (%)',
        'rmse_course_deg':'Course RMSE (°)', 'peak_y_m':'Peak lateral error (m)',
        'peak_heading_deg':'Peak heading error (°)', 'peak_measured_ay_mps2':'Peak Ay (m/s²)',
        'peak_measured_beta_deg':'Peak |β| (°)', 'steering_rate_rms_degps':'Command rate RMS (°/s)',
        'qp_failures':'QP failures', 'terminated':'Reached end', 'legal':'Safety passed',
        'mpc_solve_mean_ms':'Solve mean (ms)', 'policy_inference_mean_ms':'Inference mean (ms)',
    }
    if full4:
        columns.update(np_min='Min executed Np',np_max='Max executed Np',
                       np_max_change_per_decision='Max Np change',np_slew_limited_fraction='Np slew fraction')
    if wave:
        columns.update(peak1='Peak 1 (m)',peak2='Peak 2 (m)',rmse1='RMSE 1 (m)',rmse2='RMSE 2 (m)')
    from evaluate_dual import replay_diagnostics,full4_horizon
    from scenario_sets import describe_case
    source_cache={}
    for row in rows:
        speed=int(row['speed_kmh']);case=cases[speed];policy=models.get(row['controller'])
        if (case['experiment_signature']!=row['experiment_signature'] or
            case['parsfile_sha256']!=row['parsfile_sha256'] or row['split']!=case['split'] or
            (policy and policy['model_sha256'][row['kind']]!=row['model_sha256'])):
            raise ValueError('Replay case, split, or model identity mismatch')
        trace=Path(row['trace'])
        sim=row['replay_simfile']
        if sim not in source_cache:
            source_cache[sim]=describe_case(sim)
        source=source_cache[sim]
        if (source['experiment_signature']!=case['experiment_signature'] or
            source['parsfile_sha256']!=row['parsfile_sha256'] or
            source['simfile_sha256']!=row['replay_simfile_sha256']):
            raise ValueError(f'Frozen replay scenario changed: {sim}')
        for source,key in ((trace,'trace_sha256'),(trace.with_name('simulation.csv'),'simulation_sha256'),
                           (trace.with_name('report.html'),'cpp_report_sha256')):
            if sha(source)!=row[key]:
                raise ValueError(f'Replay source changed: {source}')
        calculated=_tracking_metrics(trace)|replay_diagnostics(trace)
        if wave:
            facts={k:row[k]=='True' for k in ('terminated','truncated','failed')}
            legal=stable_legal(facts | calculated) and calculated['distance_m']>=end_m
            if (str(legal)!=row['legal'] or float(row['distance_m'])!=calculated['distance_m']):
                raise ValueError(f'Unexpected completion or safety metrics: {trace}')
            row.update(role=case['role'],scenario_id=case['scenario_id'],road_friction=str(case['road_friction']),
                       completed=str(facts['terminated'] and not facts['truncated'] and not facts['failed']
                                     and calculated['distance_m']>=end_m))
        if full4:
            calculated.update(full4_horizon(control_trace(trace),lock['policy_contract'],fixed=row['kind']=='fixed'))
        for key in columns.keys() & calculated.keys():
            actual=calculated[key]
            if (actual=='' and row[key]==''):
                continue
            if not np.isclose(float(row[key]),actual,rtol=0,atol=1e-10):
                raise ValueError(f'Metric mismatch or unexpected units: {key} in {trace}')
        weak=rows_by_key[(str(speed),'weak_mpc','fixed')]
        for key,metric in [('iy_percent','rmse_y_m'),('iheading_percent','rmse_heading_deg')]:
            reference=float(weak[metric])
            if wave and reference==0 and not row[key]:
                continue
            expected=100*(1-float(row[metric])/reference)
            if not np.isclose(float(row[key]),expected,rtol=0,atol=1e-10):
                raise ValueError(f'Relative improvement does not use the same-case weak baseline: {trace}')
    gap=weak_gap_review(experiment)
    if gap!=read_json(replay/'audit/gap_review.json'):
        raise ValueError('Internal audit differs from the revised gap review')
    for algorithm,item in models.items():
        source=run_csv(Path(item['run'])/('checkpoint_segment_metrics.csv' if wave else 'joint_validation.csv'))
        for i,speed in enumerate(s for s,c in cases.items() if c['split']=='validation' and
                                 (not wave or c['role']=='development_validation')):
            for kind in ('best','final'):
                checkpoint=item['best_checkpoint'] if kind=='best' else 'final_model.zip'
                index='speed_kmh' if wave else 'case'
                matches=[r for r in source if Path(r['checkpoint']).name==checkpoint and r[index]==str(speed if wave else i)]
                row=rows_by_key[(str(speed),algorithm,kind)]
                keys=('rmse_y_m','rmse_heading_deg','qp_failures') if wave else (
                    'rmse_y_m','rmse_heading_deg','peak_y_m','peak_heading_deg','qp_failures')
                if len(matches)!=1 or any(not np.isclose(float(matches[0][key]),float(row[key]),rtol=0,atol=1e-9)
                        for key in keys):
                    raise ValueError(f'Deterministic replay differs from validation: {algorithm} {kind} at {speed} km/h')
    output.mkdir(parents=True,exist_ok=False)
    figures=output/'figures'
    figures.mkdir()
    audit=output/'audit'
    shutil.copytree(replay/'audit',audit)
    for name in ('search_plan.json','candidate_metrics.csv','internal_strong70.json','weak_selection.json','scenario_set.json'):
        shutil.copy2(experiment/name,audit/name)
    shutil.copy2(lock_source,audit/'experiment_lock.json')
    if neutral:
        for name in ('neutral_lock.json','neutral_selection.json','search_plan.json','candidate_metrics.csv'):
            (audit/'neutral').mkdir(exist_ok=True)
            shutil.copy2(neutral_source/name,audit/'neutral'/name)
        shutil.copytree(neutral_source/'config',audit/'neutral/config')
        columns.update(neutral_iy_percent='Iy vs Neutral (%)',neutral_iheading_percent='Iheading vs Neutral (%)')
        for row in rows:
            baseline=rows_by_key[row['speed_kmh'],'neutral_mpc','fixed']
            for metric,key in (('rmse_y_m','neutral_iy_percent'),('rmse_heading_deg','neutral_iheading_percent')):
                denominator=float(baseline[metric])
                row[key]=str(100*(1-float(row[metric])/denominator)) if denominator else ''
    comparison,old_models=(weak_budget_comparison(experiment,replay,replay_lock,rows_by_key,models,output,baseline_replay)
                           if episodes is not None and not full4 else ([],{}))
    logs={}
    for key,item in models.items():
        run=Path(item['run'])
        validation=run_csv(run/('checkpoint_segment_metrics.csv' if wave else 'joint_validation.csv'))
        if wave:
            for row in validation:
                row['case']=str((65,75).index(int(row['speed_kmh'])))
        logs[key]=(run_csv(run/'train_monitor.csv',True),run_csv(run/'training_logs/progress.csv'),validation)
    axis=full4_training_tables(logs,models,[r for r in rows if r.get('role')!='extension_diagnostic'],
                              output,wave_balance=wave) if full4 else None
    if full4 and not wave:
        full4_history(experiment,[r for r in rows if r['controller']!='neutral_mpc'],output,
                      baseline_replay,history_300,verify_test_payload=neutral is None)
    if neutral and not wave:
        from diagnostics import training_reward_diagnostics,wave_diagnostics
        main_rows=[r for r in rows if r['kind']!='final']
        windows,segments,wave_comparison=wave_diagnostics(main_rows,cases,models,output)
        reward_rows,reward_diffs,rewards,reward_pairs=training_reward_diagnostics(
            models,{key:value[0] for key,value in logs.items()},main_rows,output)
    if wave:
        wave_results,wave_gains,wave_history=wave_report_evidence(
            replay,replay_lock,wave_lock,rows,models,logs,output,cases,end_m)
        if wave_extension:
            for name in ('plan.json','extension_lock.json'):
                shutil.copy2(Path(wave_extension)/name,audit/('wave_extension_'+name))
        coverage=wave_coverage(cases,catalog,rows,end_m)
        write_json(output/'scenario_coverage.json',dict(dataset_hash=catalog['dataset_hash'],cases=coverage,
                   extension=extension_seal if wave_extension else None),exclusive=True)
        lookup={(str(r['speed_kmh']),r['controller']):r for r in wave_gains if r['kind']=='best'}
        write_rows(output/'five_case_summary.csv',[{k:v for k,v in row.items() if k!='trace'} |
            {k:score.get(k) for k in ('gmin','passed','margin_2pct','unmet',*(f'{m}_gain_percent' for m in
             ('peak1','peak2','rmse1','rmse2')))} for row in rows if row['kind']!='final'
             for score in (lookup.get((row['speed_kmh'],row['controller']),{}),)])
    write_rows(output/'metrics.csv',[{k:v for k,v in row.items() if k!='trace'} for row in rows if row['kind']!='final'])
    write_rows(output/'final_metrics.csv',[{k:v for k,v in row.items() if k!='trace'} for row in rows if row['kind']=='final'])
    rankings=validation_rankings([r for r in rows if not wave or r['role']=='development_validation'])
    model_summary=({key:{k:v for k,v in item.items() if k!='best_joint'}|
                         {'dual_segment_passed':item['best_joint'],'models':item['models'] | {'best':qualified[key]}}
                         for key,item in models.items()}
                   if wave else models)
    write_json(output/'summary.json',dict(dataset_hash=dataset['dataset_hash'],parent_dataset_hash=dataset['parent_dataset_hash'],
        scope='Historical development validation plus explicitly labeled diagnostics' if wave else
              'Train-case demonstration at 70 km/h; development validation at 65 and 75 km/h',
        seed=42,decision_budget=7900 if episodes is None else None,episode_budget=episodes,
        validation_frequency=frequency or 790,models=model_summary,revised_gap_review=gap,unit_labels=columns,
        controller_config_sha256=(wave_lock if wave else lock)['policy_config_sha256'],
        replay_metrics_sha256=replay_lock['replay_metrics_sha256'],
        validation_rankings=rankings,source_replay=str(replay),
        action_profile='full4' if full4 else 'weights3',
        policy_action_names=lock.get('policy_action_names',['q_y','q_psi','r_delta']),
        training_axis='completed_episode' if full4 else 'decisions',
        experiment_lock_sha256=sha(lock_source),
        **({'wave_balance':wave_results,'report_dataset_hash':catalog['dataset_hash'],
            'scenario_coverage_sha256':sha(output/'scenario_coverage.json')} if wave else {}),
        **({'neutral':neutral_selection,'neutral_checks':neutral_lock} if neutral else {})),exclusive=True)
    configure()
    section_figures={}

    def draw(name, panels, section, xlabel, labels=None, *, sharex=True, step=False, y_ticks=None,
             zero_line=False, subtitle=None):
        fig,axes=plt.subplots(len(panels),1,figsize=(7.15,1.88*len(panels)+.7),squeeze=False,sharex=sharex)
        handles={}
        for ax,(ylabel,series) in zip(axes[:,0],panels):
            for controller,x,y in series:
                demo_line(ax,controller,x,y,step=step)
                handles[controller]=ax.lines[-1]
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.2)
            if zero_line:
                ax.axhline(0,color='.45',linewidth=.8)
            if labels:
                ax.set_xticks(range(len(labels)),labels)
            if y_ticks is not None:
                ax.set_yticks(y_ticks)
                ax.set_ylim(y_ticks[0]-0.5,y_ticks[-1]+0.5)
            if full4 and xlabel=='Episode':
                ax.set_xlim(1,episodes)
        for ax in axes[-1:,0] if sharex else axes[:,0]:
            ax.set_xlabel(xlabel)
        if subtitle:
            fig.suptitle(subtitle,fontsize=12,y=.99)
        legend_top=1-(.27 if subtitle else 0)/fig.get_figheight()
        fig.tight_layout(rect=(0,0,1,legend_top-(.34 if subtitle else .4)/fig.get_figheight()))
        fig.legend(handles.values(),[DEMO_STYLE[key][0] for key in handles],loc='upper center',
                   bbox_to_anchor=(.5,legend_top),ncol=min(5,len(handles)),frameon=False,fontsize=9)
        # Save with the layout above so the legend occupies its own band.
        finish(fig,figures/name,dpi=300,layout=False)
        section_figures.setdefault(section,[]).append(name)

    def paper_figure(name,panels,section,subtitle=None):
        fig,axes=plt.subplots(2,2,figsize=(7.2,5.25),sharex=True)
        for ax,(label,series),title in zip(axes.flat,panels,(
            '(a) Trajectory Comparison','(b) Lateral Tracking Error',
            '(c) Heading Tracking Error','(d) Steering Angle'),strict=True):
            for key,x,y in series:
                demo_line(ax,key,x,y)
            ax.set(title=title,ylabel=label)
            ax.grid(alpha=.2)
        for ax in axes[-1]:
            ax.set_xlabel('X (m)')
        if subtitle:
            fig.suptitle(subtitle,fontsize=12,y=.99)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95 if subtitle else 1),
                   ncol=3,frameon=False,fontsize=8)
        fig.tight_layout(rect=(0,0,1,.86 if subtitle else .90))
        finish(fig,figures/name,dpi=300,layout=False)
        section_figures.setdefault(section,[]).append(name)

    for speed in speeds:
        data={key:control_trace(rows_by_key[(str(speed),key,'fixed' if key in fixed_controls else 'best')]['trace'])
              for key in controls}
        def panel(label, field, scale=1):
            return label,[(k,d['x_m'],d[field]*scale) for k,d in data.items()]
        section=f'{speed} km/h · '+('同工况诊断' if speed==70 else '开发验证')
        reference=data['weak_mpc']
        track=panel('Y (m)','y_m')
        if wave:
            case=cases[speed]
            ref=np.asarray([[float(v) for v in r.split(',')[:2]] for r in case['reference_table'][1:-1]])
            track[1].insert(0,('reference',ref[:,0],ref[:,1]))
            subtitle=f'{speed} km/h · μ={case["road_friction"]:g}'
            course=('Course error (°)',[(k,d['x_m'],np.rad2deg(np.angle(np.exp(1j*(d['epsi_rad']+d['sideslip_rad'])))))
                                        for k,d in data.items()])
            rate=('Command rate (°/s)',[(k,d['x_m'][1:],np.rad2deg(np.diff(d['steer_rad'])/np.diff(d['time_s'])))
                                      for k,d in data.items()])
            paper_figure(f'paper_tracking_{speed}',(track,panel('Lateral error (m)','ey_m'),
                panel('Heading error (°)','epsi_rad',180/np.pi),
                panel('Front wheel angle (°)','actual_steer_rad',180/np.pi)),'五工况轨迹',subtitle)
            draw(f'weights_{speed}',[panel('Executed Np','np'),panel('Qy','q_y'),panel('Qpsi','q_psi'),
                panel('Rdelta','r_delta')],'四维参数调整','X (m)',step=True,subtitle=subtitle)
            draw(f'vehicle_{speed}',[course,rate,panel('Lateral acceleration (m/s²)','body_ay_mps2'),
                panel('Sideslip angle (°)','measured_beta_rad',180/np.pi)],'安全性与计算性能','X (m)',subtitle=subtitle)
            continue
        track[1].insert(0,('reference',reference['x_m'],reference['y_m']-reference['ey_m']))
        station=reference['x_m']
        delta_series=[]
        largest_difference=0.
        zoom_center=float(station[len(station)//2])
        for key,trace in data.items():
            x=trace['x_m']
            if np.any(np.diff(x)<=0):
                raise ValueError(f'Cannot align trajectories on non-increasing X: {speed} km/h, {key}')
            overlap=(station>=x[0])&(station<=x[-1])
            shared_x=station[overlap]
            deviation=np.interp(shared_x,x,trace['y_m'])-reference['y_m'][overlap]
            delta_series.append((key,shared_x,deviation))
            peak=np.argmax(np.abs(deviation))
            if abs(deviation[peak])>largest_difference:
                largest_difference=abs(deviation[peak])
                zoom_center=shared_x[peak]
        delta=('Lateral position vs weak (m)',delta_series)
        zoom=[]
        for key,x,y in track[1]:
            window=np.abs(x-zoom_center)<=5
            zoom.append((key,x[window],y[window]))
        course=('Course error (°)',[(k,d['x_m'],np.rad2deg(np.angle(np.exp(1j*(d['epsi_rad']+d['sideslip_rad'])))))
                                    for k,d in data.items()])
        lateral=panel('Lateral error (m)','ey_m')
        heading=panel('Heading error (°)','epsi_rad',180/np.pi)
        front=panel('Front wheel angle (°)','actual_steer_rad',180/np.pi)
        if neutral:
            paper_figure(f'paper_tracking_{speed}',(track,lateral,heading,front),section)
            zoom_panels=[]
            for wave_index,window in enumerate(windows[speed],1):
                series=[]
                for key,x,y in lateral[1]:
                    upper=x<=window['end_m'] if window['end_inclusive'] else x<window['end_m']
                    mask=(x>=window['start_m']) & upper
                    series.append((key,x[mask],y[mask]))
                zoom_panels.append((f'Wave {wave_index} lateral error (m)',series))
            draw(f'wave_zoom_{speed}',zoom_panels,'误差波峰诊断','X (m)',sharex=False)
            draw(f'errors_{speed}',[course],section,'X (m)')
        else:
            draw(f'trajectory_{speed}',[track,delta,('Y (m), detail',zoom)],section,'X (m)',sharex=False)
            draw(f'errors_{speed}',[lateral,heading,course],section,'X (m)')
        steer_rate=('Command rate (°/s)',[(k,d['x_m'][1:],np.rad2deg(np.diff(d['steer_rad'])/np.diff(d['time_s'])))
                                         for k,d in data.items()])
        draw(f'vehicle_{speed}',[panel('Front wheel angle (°)','actual_steer_rad',180/np.pi),steer_rate,
            panel('Lateral acceleration (m/s²)','body_ay_mps2'),panel('Sideslip angle (°)','measured_beta_rad',180/np.pi)],
            section,'X (m)')
        draw(f'weights_{speed}',[panel('Qy','q_y'),panel('Qpsi','q_psi'),panel('Rdelta','r_delta')],section,'X (m)')
        if full4:
            targets=('Requested Np (integer)',[(k,d['x_m'],d['target_np'] if k not in fixed_controls else d['np'])
                                               for k,d in data.items()])
            low=lock['policy_contract']['rl.min_np'][0]
            high=lock['policy_contract']['rl.max_np'][0]
            draw(f'horizon_{speed}',[targets,panel('Executed Np','np')],section,'X (m)',step=True,
                 y_ticks=np.arange(low,high+1,4))

    raw=[];smooth=[]
    for key,(monitor,_,_) in logs.items():
        x=np.cumsum([int(r['l']) for r in monitor]); y=np.array([float(r['r']) for r in monitor])
        if len(y)<10 or x[-1]!=models[key]['collected_decisions']:
            raise ValueError(f'Incomplete episode return log: {key}')
        if full4:
            x=np.arange(1,len(y)+1)
        raw.append((key,x,y))
        smooth.append((key,x[9:],np.convolve(y,np.ones(10)/10,mode='valid')))
    training_xlabel='Episode' if full4 else 'Training decisions'
    draw('episode_return',[('Raw episode return',raw),('Episode return (10-episode mean)',smooth)],
         '训练过程',training_xlabel)
    if wave:
        series=[]
        for key in models:
            group=[r for r in wave_history if r['algorithm']==key and not r['diagnostic_only'] and r['gmin'] is not None]
            series.append((key,[r['episode'] for r in group],[r['gmin'] for r in group]))
        draw('checkpoint_gmin',[('Development Gmin (%)',series)],'训练过程','Episode',zero_line=True)
        from dual_segment import METRICS
        best=[r for r in wave_gains if r['kind']=='best']
        panels=[]
        for metric in METRICS:
            label=metric.replace('peak','Peak ').replace('rmse','RMSE ')+' improvement (%)'
            series=[(key,list(range(len(speeds))),[next(r[metric+'_gain_percent'] for r in best
                if r['speed_kmh']==s and r['controller']==key) for s in sorted(speeds)]) for key in models]
            panels.append((label,series))
        draw('segment_gain',panels,'双区段误差分析','Scenario speed (km/h)',
             [f'{s}\nμ={cases[s]["road_friction"]:g}' for s in speeds],zero_line=True)
    if old_models:
        old_smooth=[]
        for key,item in old_models.items():
            monitor=run_csv(Path(item['run'])/'train_monitor.csv',True)
            values=[float(row['r']) for row in monitor]
            old_smooth.append((key,np.arange(10,len(values)+1),np.convolve(values,np.ones(10)/10,mode='valid')))
        draw('return_budgets',[('100-episode trial',old_smooth),
             (f'{episodes}-episode trial',[(key,np.arange(10,10+len(y)),y) for key,x,y in smooth])],
             '训练过程','Episode (10-episode mean)')

    def progress_series(key,metric):
        if full4:
            by_episode={}
            for row in axis[key]:
                if row['metric']==metric:
                    by_episode.setdefault(row['completed_episode'],[]).append(row['value'])
            if not by_episode:
                raise ValueError(f'Missing {key} training evidence for {metric}')
            return key,list(by_episode),[float(np.mean(values)) for values in by_episode.values()]
        field='train/'+metric
        pairs=[(int(r['time/total_timesteps']),float(r[field])) for r in logs[key][1] if r.get(field)]
        if not pairs or not np.isfinite(pairs).all():
            raise ValueError(f'Missing or invalid {key} log series: {metric}')
        return key,*zip(*pairs)
    draw('optimizer_loss',[(f'{label} loss',[progress_series(k,label.lower()+'_loss') for k in logs])
                           for label in ('Actor','Critic')],'训练过程',training_xlabel)
    draw('entropy',[('Entropy coefficient',[progress_series('tqc','ent_coef')])],'训练过程',training_xlabel)
    if neutral and not wave:
        from diagnostics import LOSS_TERMS
        pair_panels=[]
        for pair in reward_pairs:
            a,b=pair['a'],pair['b']
            series=[r for r in reward_diffs if r['algorithm_a']==a and r['algorithm_b']==b and r['episode']>450]
            pair_panels.append((f'{a.upper()} − {b.upper()}',[(a,[r['episode'] for r in series],
                                      [r['return_a_minus_b'] for r in series])]))
        draw('reward_difference',pair_panels,'奖励诊断','Episode (451–500)')
        rmse_panels=[]
        for metric in ('rmse_y_m','rmse_heading_deg'):
            series=[]
            for key in models:
                data=[row for row in reward_rows if row['algorithm']==key]
                series.append((key,[r['episode'] for r in data],[r[metric] for r in data]))
            rmse_panels.append((columns[metric],series))
        draw('reward_rmse',rmse_panels,'奖励诊断','Episode')
        fig,axes=plt.subplots(4 if wave else 3,4,figsize=(11,8 if wave else 6.2))
        labels={'y':'Lateral','heading':'Body heading','course':'Course','peak':'Lateral peak',
                'growth':'Lateral growth','steering':'Steering','parameter_switch':'Tuning change',
                'safety':'Safety','other':'Other','qp':'QP','terminal':'Terminal',
                'wave_tracking':'Wave tracking','wave_peak':'Wave peak'}
        parts=(*LOSS_TERMS,'qp','terminal')+(('wave_tracking','wave_peak') if wave else ())
        for ax,key in zip(axes.flat,parts):
            demo_bars(ax,models,[100*rewards[k]['last50_component_fractions'][key+'_loss'] for k in models])
            ax.set(title=labels[key],ylabel='Loss share (%)')
            ax.tick_params(axis='x',labelsize=7,rotation=14)
            ax.grid(axis='y',alpha=.2)
        for ax in list(axes.flat)[len(parts):]:
            ax.set_axis_off()
        finish(fig,figures/'reward_components',dpi=300)
        section_figures['奖励诊断'].append('reward_components')

        lookup={(r['speed_kmh'],r['controller'],r['segment']):r for r in segments}
        for name,wave_name,metrics in (
            ('wave_peak_first','wave_1',('peak_y_m','peak_heading_deg')),
            ('wave_peak_second','wave_2',('peak_y_m','peak_heading_deg')),
            ('wave_rmse_first','wave_1',('rmse_y_m','rmse_heading_deg')),
            ('wave_rmse_second','wave_2',('rmse_y_m','rmse_heading_deg'))):
            fig,axes=plt.subplots(len(speeds),2,figsize=(9,7.2))
            for speed,pair in zip(sorted(speeds),axes,strict=True):
                for ax,metric in zip(pair,metrics,strict=True):
                    demo_bars(ax,controls,[lookup[speed,key,wave_name][metric] for key in controls])
                    ax.set(ylabel=columns[metric],title=f'{speed} km/h')
                    ax.tick_params(axis='x',labelsize=7,rotation=12)
                    ax.grid(axis='y',alpha=.2)
            finish(fig,figures/name,dpi=300)
            section_figures['误差波峰诊断'].append(name)
    for i,speed in enumerate(() if wave else (65,75)):
        panels=[]
        for metric in ('rmse_y_m','rmse_heading_deg'):
            series=[]
            for key,(_,_,validation) in logs.items():
                if full4:
                    group=[r for r in axis[key] if r['case']==str(i) and r['metric']==metric and not r['diagnostic_only']]
                    series.append((key,[r['completed_episode'] for r in group],[r['value'] for r in group]))
                else:
                    group=[r for r in validation if r['case']==str(i) and r['diagnostic_only']=='False']
                    series.append((key,[int(Path(r['checkpoint']).stem.split('_')[1]) for r in group],
                                   [float(r[metric]) for r in group]))
            panels.append((columns[metric],series))
        draw(f'validation_{speed}',panels,'训练过程',training_xlabel)
    main_rows=[r for r in rows if r['kind']!='final']
    summary_panels=[]
    ordered_speeds=sorted(speeds)
    for metric in (() if wave else ('rmse_y_m','rmse_heading_deg','iy_percent','iheading_percent')):
        summary_panels.append((columns[metric],[(k,list(range(len(ordered_speeds))),[float(next(r[metric] for r in main_rows
            if r['controller']==k and int(r['speed_kmh'])==s)) for s in ordered_speeds]) for k in controls]))
    if full4 and not wave:
        fig,axes=plt.subplots(len(speeds),2,figsize=(9,7.2),squeeze=False)
        for speed,pair in zip(ordered_speeds,axes):
            for ax,metric in zip(pair,('rmse_y_m','rmse_heading_deg')):
                demo_bars(ax,controls,[float(rows_by_key[(str(speed),k,'fixed' if k in fixed_controls else 'best')][metric])
                                       for k in controls])
                ax.set(ylabel=columns[metric],title=f'{speed} km/h')
                ax.tick_params(axis='x',labelsize=8)
                ax.set_axisbelow(True)
                ax.grid(axis='y',alpha=.2)
        finish(fig,figures/'cross_speed',dpi=300)
        section_figures['跨速度指标']=['cross_speed']
    elif not wave:
        draw('cross_speed',summary_panels,'跨速度指标','Scenario speed (km/h)',list(map(str,ordered_speeds)))
    for speed in (() if wave else speeds):
        if full4:
            panels=[]
            for metric in ('rmse_y_m','rmse_heading_deg'):
                series=[]
                for key,item in models.items():
                    best_episode=next(r['completed_episode'] for r in axis[key]
                                      if r['checkpoint_name']==item['best_checkpoint'])
                    series.append((key,[best_episode,episodes],[float(rows_by_key[(str(speed),key,kind)][metric])
                                                               for kind in ('best','final')]))
                panels.append((columns[metric],series))
            draw(f'best_final_{speed}',panels,'最终模型补充诊断','Episode')
            continue
        if comparison:
            case=[r for r in comparison if r['speed_kmh']==speed]
            panels=[(columns[key],[(r['algorithm'],[0,1,2],[float(r[k+'_'+key]) for k in
                ('best_100',f'best_{episodes}',f'final_{episodes}')]) for r in case]) for key in ('rmse_y_m','rmse_heading_deg')]
            labels=['100 ep best',f'{episodes} ep best',f'{episodes} ep final']
        else:
            panels=[(columns[metric],[(k,[0,1],[float(rows_by_key[(str(speed),k,kind)][metric])
                for kind in ('best','final')]) for k in logs]) for metric in ('rmse_y_m','rmse_heading_deg')]
            labels=['Selected best legal','Final']
        draw(f'best_final_{speed}',panels,'最终模型补充诊断','Checkpoint',labels)

    esc=html.escape
    def table(items,fields=columns):
        headings=('Speed (km/h)','Controller',*fields.values())
        body=[]
        for row in items:
            cells=[row['speed_kmh'],DEMO_STYLE[row['controller']][0]]
            for key in fields:
                v=row.get(key,'')
                cells.append(v if key in ('legal','terminated','completed','qp_failures') else f'{float(v):.6g}' if v else '—')
            body.append('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in cells)+'</tr>')
        header=''.join(f'<th>{esc(h)}</th>' for h in headings)
        return f'<div class="table"><table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'

    links=[]
    for row in (main_rows if wave else rows):
        folder=Path('cpp_reports')/row['speed_kmh']/(row['controller']+'_'+row['kind'])
        shutil.copytree(Path(row['trace']).parent,output/folder)
        label=f"{row['speed_kmh']} km/h · {DEMO_STYLE[row['controller']][0]} · {row['kind']}"
        links.append(f'<li><a href="{(folder/"report.html").as_posix()}">{esc(label)}</a></li>')
    sections=[]
    figure_titles={'trajectory':'参考轨迹、实际轨迹、相对弱 MPC 的横向位置差及最大差值附近的局部图',
        'errors':'横向、车身航向与航迹角误差','vehicle':'前轮转角、转向速率、Ay 与侧偏角',
        'weights':'实际执行的 Qy、Qpsi 和 Rdelta','horizon':'策略请求的整数 Np 与限速后的执行 Np',
        'episode_return':'完整回合原始回报与 10 回合滑动平均',
        'optimizer_loss':'Actor 与 Critic 损失','entropy':'TQC 熵系数','validation':'周期检查点验证 RMSE',
        'cross_speed':'各速度横向与航向 RMSE' if full4 else '各速度 RMSE 与相对弱 MPC 改善率',
        'best_final':'最佳合法检查点与最终模型',
        'return_budgets':f'100 与 {episodes} 回合的回报趋势',
        'paper_tracking':'五控制器轨迹、横向误差、航向误差和实测前轮转角',
        'wave_zoom':'由参考轨迹确定的两个变道区段横向误差局部图',
        'wave_peak_first':'第一变道区段绝对误差峰值','wave_peak_second':'第二变道区段绝对误差峰值',
        'wave_rmse_first':'第一变道区段 RMSE','wave_rmse_second':'第二变道区段 RMSE',
        'reward_difference':'最后 50 轮逐轮回报差','reward_rmse':'真实训练轨迹逐轮横向与航向 RMSE',
        'reward_components':'最后 50 轮环境回报损失构成',
        'checkpoint_gmin':'冻结开发验证检查点的最差区段改善率',
        'segment_gain':'Best 的四项区段改善率（相对各项较优固定基线）'}
    if wave:
        figure_titles.update(vehicle='航迹角误差、转向速率、Ay 与侧偏角',weights='实际执行的 Np、Qy、Qpsi 和 Rdelta')
        ordered_sections=('训练过程','五工况轨迹','双区段误差分析','四维参数调整','安全性与计算性能','最终模型补充诊断')
    else:
        ordered_sections=('训练过程',*(['奖励诊断'] if neutral else []),
            *(f'{s} km/h · '+('同工况诊断' if s==70 else '开发验证') for s in speeds),
            *(['误差波峰诊断'] if neutral else []),'跨速度指标','最终模型补充诊断')
    for title in ordered_sections:
        cards=[]
        for name in section_figures.get(title,()):
            stem,_,speed=name.rpartition('_')
            caption=figure_titles[stem]+f' · {speed} km/h' if speed.isdecimal() else figure_titles[name]
            cards.append(f'<figure><img src="figures/{name}.png" alt="{esc(caption)}" loading="lazy">'
                         f'<figcaption>{esc(caption)} · <a href="figures/{name}.pdf">矢量 PDF</a></figcaption></figure>')
        cards=''.join(cards)
        if title=='双区段误差分析':
            def pct(value):
                return '—' if value is None else f'{value:+.2f}%'

            gain_rows=[]
            for row in wave_gains:
                if row['kind']=='final':
                    continue
                values=(row['speed_kmh'],row['controller'].upper(),
                        *(pct(row[k+'_gain_percent']) for k in ('peak1','peak2','rmse1','rmse2')),
                        pct(row['gmin']), '通过' if row['passed'] else '未通过',
                        '达到' if row['margin_2pct'] else '未到',
                        ', '.join(row['unmet']) or '—')
                gain_rows.append('<tr>'+''.join(f'<td>{esc(str(value))}</td>' for value in values)+'</tr>')
            summary_rows=[]
            for r in wave_results['diagnostics']:
                values=(r['algorithm'].upper(),pct(r['historical_development_gmin']),pct(r['five_case_diagnostic_gmin']),
                        f'{r["passed_cases"]}/{r["report_cases"]}',r['worst_speeds'] or '—')
                summary_rows.append('<tr>'+''.join(f'<td>{esc(str(value))}</td>' for value in values)+'</tr>')
            cards=('<p>Peak1、Peak2、RMSE1、RMSE2 分别以同速度弱与中性 MPC 两者中的较小值为分母。'
                   '一个工况的四项均须正改善，且横向和航向全程 RMSE 均不劣于中性 MPC。'
                   '各控制器还须通过安全完赛门槛。历史选模 Gmin 只来自 65 与 75 km/h，扩展诊断 Gmin 取本页全部速度的最小值。</p>'
                   '<div class="table"><table><thead><tr><th>算法</th><th>原开发 Gmin</th><th>报告工况诊断 Gmin</th>'
                   '<th>严格达标工况</th><th>最差速度 (km/h)</th></tr></thead><tbody>'+''.join(summary_rows)+
                   '</tbody></table></div><div class="table"><table><thead>'
                   '<tr><th>km/h</th><th>算法</th><th>Peak1</th><th>Peak2</th><th>RMSE1</th>'
                   '<th>RMSE2</th><th>Gmin</th><th>状态</th><th>2% 裕量</th><th>未达标项</th></tr>'
                   '</thead><tbody>'+''.join(gain_rows)+'</tbody></table></div>'
                   '<p><a href="peak_comparison.csv">四项增益及 final 诊断</a> · '
                   '<a href="segment_metrics.csv">固定边界与实测分段指标</a> · '
                   '<a href="five_case_gmin.csv">Gmin 汇总</a> · '
                   '<a href="checkpoint_segment_metrics.csv">所有候选与稳定性</a> · '
                   '<a href="dual_segment_selection.json">严格选模与未达标原因</a></p>')+cards
        if title=='训练过程':
            axis_note=('横轴为已完成训练轮次。轮次中途触发的检查点使用当时的已完成轮次数，CSV 保留原始决策步和轮内偏移。'
                       '同一轮次的多条损失或熵日志取均值，CSV 保留源行和值。' if full4 else
                       '横轴为完整回合结束时的累计决策数。')
            cards=f'<p>Episode Return 为一个完整回合内决策奖励之和。{axis_note}损失来自各算法各自的优化目标。</p>'+cards
        if title=='最终模型补充诊断':
            if wave:
                cards='<p>归档 final 诊断覆盖原三个工况。</p>'
            elif full4:
                cards='<p>每条线连接选中检查点与第 500 轮的 final，端点表示两个单独回放。</p>'+cards
            cards=f'<details><summary>查看 final 指标与 best/final 对照</summary>{table([r for r in rows if r["kind"]=="final"])}{cards}</details>'
        if title=='安全性与计算性能':
            safety={'completed':'Completed','legal':'Safety passed','qp_failures':'QP failures','distance_m':'End X (m)'}
            safety.update({k:columns[k] for k in ('peak_measured_ay_mps2','peak_measured_beta_deg',
                           'steering_rate_rms_degps','mpc_solve_mean_ms','policy_inference_mean_ms')})
            cards='<p>门槛为完成设定终点、QP 失败为零、Ay ≤ 0.85g 与 |β| ≤ 5°。耗时为本机实测。</p>'+table(main_rows,safety)+cards
        if title=='奖励诊断':
            details=' / '.join(f'{k.upper()} {v["last50_mean"]:.3f} ± {v["last50_sd"]:.3f}'
                              for k,v in rewards.items())
            identical=', '.join(f'{p["a"].upper()}/{p["b"].upper()} {p["equal_episodes"]} 轮'
                                for p in reward_pairs)
            dominant=[100*sum(v['last50_component_fractions'][term] for term in
                              ('y_loss','heading_loss','growth_loss')) for v in rewards.values()]
            cards=(f'<p>最后 50 轮环境回报均值 ± 总体标准差为 {esc(details)}。逐轮完全相等次数为 {esc(identical)}。'
                   '各组从不同 Monitor 读取。环境回报由实际步损失按决策聚合，熵正则和优化器损失保持各自口径。</p>'
                   f'<p>横向、航向和横向增长三项占末段损失的 {min(dominant):.1f}%–{max(dominant):.1f}%。'
                   '回报相近时仍应分别核对两项跟踪误差和峰值。</p>'
                   '<p><a href="reward_components.csv">逐轮奖励分项</a> · '
                   '<a href="reward_difference.csv">逐轮差值</a> · <a href="reward_diagnostics.json">回报审计</a></p>')+cards
        if title=='误差波峰诊断':
            definition=' / '.join(f'{w["start_m"]:.2f}–{w["end_m"]:.2f} m' for w in windows[70])
            labels={'both':'两段均改善','first_only':'仅第一段','second_only':'仅第二段','neither':'两段均未改善'}
            peak_rows=[]
            for r in wave_comparison:
                if r['metric']=='peak_y_m':
                    peak_rows.append(f'<tr><td>{r["speed_kmh"]}</td><td>{DEMO_STYLE[r["controller"]][0]}</td>'
                        f'<td>{DEMO_STYLE[r["baseline"]][0]}</td><td>{r["wave_1_gain_percent"]:+.2f}%</td>'
                        f'<td>{r["wave_2_gain_percent"]:+.2f}%</td><td>{labels[r["classification"]]}</td></tr>')
            cards=(f'<p>LTARG 两个斜率波瓣的 10% 决定外边界，波瓣极值之间最大反向曲率点为分界。'
                   f'两个区段为 {definition}，分界样本计入第二段。'
                   '改善率百分比基于同速度同区段的绝对横向峰值。</p>'
                   '<div class="table"><table><thead><tr><th>km/h</th><th>控制器</th><th>基线</th>'
                   '<th>波峰一</th><th>波峰二</th><th>分类</th></tr></thead><tbody>'+
                   ''.join(peak_rows)+'</tbody></table></div><p><a href="wave_peak_comparison.csv">改善率 CSV</a> · '
                   '<a href="wave_segment_metrics.csv">区段指标 CSV</a> · <a href="wave_diagnostics.json">诊断证据</a></p>')+cards
        sections.append(f'<section><h2>{esc(title)}</h2>{cards}</section>')
    selected=read_json(experiment/'weak_selection.json')
    model_list=''.join(f'<li>{DEMO_STYLE[k][0]} · {esc(v["best_checkpoint"])} · '
                       f'{esc(v["model_sha256"]["best"][:12])} · '
                       f'联合门槛{"通过" if v["best_joint"] else "未通过"}</li>' for k,v in models.items())
    budget_text='每算法 7900 决策' if episodes is None else (
        f'每算法 {episodes} 个完整回合，决策数为 '+
        ' / '.join(f'{k.upper()} {v["collected_decisions"]}' for k,v in models.items()))
    budget_links=(f' <a href="training_comparison.csv">100/{episodes} 回合逐工况对照</a>'
        ' <a href="audit/learning_diagnostics.json">训练、动作及目标 Q 诊断</a>') if comparison else ''
    title='四维 DRL-MPC（500 轮次） · 弱 MPC 与 DDPG、TD3、TQC 对比' if full4 else '弱 MPC 与三种 DRL-MPC'
    profile_note=''
    if full4:
        budget_links=(' <a href="training_episode_axis.csv">训练轮次映射 CSV</a>'
                      ' <a href="training_summary.csv">训练摘要 CSV</a>'
                      ' <a href="historical_comparison.csv">100/300/500 回合对照 CSV</a>')
        profile_note=(f'<p>四维动作按 Np、Qy、Qpsi、Rdelta 排列。Np 为整数，允许 28–44，每决策最多变化 2 步。'
                      f'TQC 自动目标熵为 {models["tqc"]["target_entropy"]:g}。'
                      '周期选模取两个开发工况相对强 MPC 的两项改善率中的最小值，'
                      '稳定达标且两项均改善才计为 best_joint。</p>'
                      f'<p>来源 {esc(dataset["dataset_version"])} · <code>{esc(dataset["dataset_hash"])}</code>。'
                      '<a href="audit/experiment_lock.json">冻结配置、工况签名和 SHA256</a>。'
                      '历史两组使用三维动作，本组同时增加轮次和 Np 动作，不能从该对照分离二者作用。</p>')
    neutral_note=''
    controller_count='四'
    if neutral:
        title='弱 MPC、中性 MPC 与三种四维 DRL-MPC'
        controller_count='五'
        n=neutral_selection['selected']
        neutral_note=(f'<section><h2>固定中性 MPC 参数设计与验收</h2><p>Np=36，Nc=13，Qy={n["q_y"]}，'
                      f'Qpsi={n["q_psi"]}，Rdelta={n["r_delta"]}。冻结 18 个候选，仅在 70 km/h 选参。'
                      f'相对强 MPC 的横向差距为 {n["gap_y_percent"]:.2f}%，'
                      f'目标{"达成" if neutral_selection["target_met"] else "未达成"}。'
                      f'三速度安全检查{"均通过" if neutral_lock["safe_all_speeds"] else "存在未通过工况"}。'
                      'DRL 零动作对应原弱 MPC。</p><p><a href="audit/neutral/neutral_selection.json">选参及配置 SHA256</a>'
                      ' · <a href="audit/neutral/candidate_metrics.csv">全部候选</a></p></section>')
    if wave:
        title='四维 DRL-MPC 双区段均衡控制 · '+str(len(speeds))+' 工况'
        budget_links=(' <a href="training_episode_axis.csv">训练轮次映射</a>'
                      ' <a href="training_summary.csv">训练摘要</a>'
                      ' <a href="audit/wave_lock.json">双区段冻结锁</a>')
        profile_note=('<p>本页主结果使用 joint_tracking_wave_balance_v1 的合格 best。动作依次为 [Np, Qy, Qpsi, Rdelta]。'
                      '奖励包含按区段长度与 70 km/h Neutral MPC 参考归一的 Huber 横向损失和局部峰值项。'
                      '四维零动作基线为 Weak MPC。</p>')
        model_list=''.join(f'<li>{DEMO_STYLE[k][0]} · {esc(v["best_checkpoint"])} · '
                           f'<code>{esc(v["model_sha256"]["best"])}</code> · '
                           f'双区段门槛{"通过" if v["best_joint"] else "未通过"}</li>' for k,v in models.items())
    ranking_rows=[]
    for key,stats in rankings['policies'].items():
        worst_metric='横向' if stats['worst_metric']=='iy_percent' else '航向'
        values=(DEMO_STYLE[key][0], f'{stats["mean_lateral_m"]:.6f}', f'{stats["mean_heading_deg"]:.6f}',
                f'{stats["worst_gain_pct"]:+.2f}% · {stats["worst_speed_kmh"]} km/h · {worst_metric}',
                '通过' if stats['full_dual_improvement'] else '未通过', str(models[key]['gradient_updates']))
        ranking_rows.append('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in values)+'</tr>')
    lateral_order=' → '.join(key.upper() for key in rankings['lateral'])
    heading_order=' → '.join(key.upper() for key in rankings['heading'])
    weak_heading='弱 MPC 与 DRL 零动作' if neutral else '弱基线与中性起点'
    neutral_metric_note='Neutral 列使用同速度中性 MPC。' if neutral else ''
    strong_section=''
    if strong_tuning:
        if not wave:
            raise ValueError('Strong MPC appendix requires the matching wave replay')
        render_strong_appendix(strong_tuning,output/'strong_mpc_audit',wave_replay=replay)
        registered=read_json(Path(strong_tuning)/'strong_case_map.json')['cases']
        strong_status=[dict(scenario_id=c['scenario_id'],speed_kmh=s,road_friction=c['road_friction'],
                            experiment_signature=c['experiment_signature'],
                            status='published' if c['experiment_signature'] in registered else 'not_tuned')
                       for s,c in cases.items()]
        write_rows(audit/'strong_case_coverage.csv',strong_status)
        absent=', '.join(str(r['speed_kmh']) for r in strong_status if r['status']=='not_tuned')
        strong_section=('<section id="strong-mpc"><h2>分工况 Strong MPC 整定</h2>'+
                        (f'<p>{esc(absent)} km/h 的专属配置为 not_tuned。</p>' if absent else '')+
                        '<p><a href="strong_mpc_audit/index.html">查看已发布的独立审计</a> · '
                        '<a href="audit/strong_case_coverage.csv">工况整定状态</a></p></section>')
    scope='CarSim 120 m 双移线，μ=0.8。70 km/h 用于训练与同工况诊断。65、75 km/h 用于开发验证和检查点选择。'
    model_caption='主表统一使用开发验证选出的 best_legal。'
    wave_conclusion=''
    headline_table=table(main_rows)
    if wave:
        roles={'development_validation':'开发验证及选模','training_diagnostic':'训练工况诊断',
               'extension_diagnostic':'锁定策略扩展诊断','reserved_test':'预留测试（未使用）','not_requested':'未列入报告'}
        matrix=''.join('<tr>'+''.join(f'<td>{esc(str(value))}</td>' for value in
            (r['scenario_id'],f'{r["speed_kmh"]:g}',f'{r["road_friction"]:g}',r['dataset_split'],roles[r['role']],
             ' / '.join(f'{x:.2f}' for x in r['bounds_m']) if 'bounds_m' in r else '—',
             ('完赛' if r['replay_complete'] else '有未完赛') if r['replayed'] else '—'))+'</tr>' for r in coverage)
        scope=('<p>工况来自冻结的 CarSim 工况库。区段边界为首段起点／分界／末段终点（m）。分界样本归入第二段。</p>'
               '<div class="table"><table><thead><tr><th>工况 ID</th><th>km/h</th><th>μ</th><th>数据集划分</th>'
               '<th>实际用途</th><th>区段边界</th><th>五控制器完赛</th></tr></thead><tbody>'+matrix+
               '</tbody></table></div><p><a href="scenario_coverage.json">工况覆盖、物理契约与原生 SHA256</a> · '
               '<a href="five_case_summary.csv">全部逐控制器指标</a></p>')
        model_caption='主表使用 best_segment_model.zip 中的冻结策略。'
        failures=[f'{r["speed_kmh"]} km/h {r["controller"].upper()}（{", ".join(r["unmet"])}）'
                  for r in wave_gains if r['kind']=='best' and not r['passed']]
        phrase='未通过严格区段门槛的回放包括 '+esc('、'.join(failures))+'。' if failures else '本页全部 best 回放均通过严格区段门槛。'
        wave_conclusion=(f'<section><h2>结论</h2><p>{phrase}历史选模使用 65 与 75 km/h 开发验证。'
                         '新增工况仅用于冻结策略诊断。本页证据为同一路径、单种子的速度变化对照。</p></section>')
        track_keys=('rmse_y_m','rmse_heading_deg','rmse_course_deg','peak_y_m','peak_heading_deg',
                    'peak1','peak2','rmse1','rmse2')
        headline_table=table(main_rows,{k:columns[k] for k in track_keys})
    training_section=sections.pop(0) if wave else ''
    page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><link rel="icon" href="data:,">
<style>body{{font:16px "Times New Roman",SimHei,serif;max-width:1100px;margin:36px auto;padding:0 20px;color:#222;background:#fff}}
h1,h2,summary{{font-family:"Times New Roman",SimHei,serif}} section{{border-top:1px solid #ccc;margin:24px 0;padding-top:12px}} nav a{{margin-right:1em}} a{{color:#254571}}
figure{{margin:1.4em auto;max-width:840px}} img{{width:100%;height:auto}} figcaption{{text-align:center}}
.table{{overflow:auto}} table{{border-collapse:collapse;white-space:nowrap}} td,th{{padding:8px 10px;border-bottom:1px solid #ddd;text-align:right}} td:nth-child(2),th:nth-child(2){{text-align:left}}</style></head>
<body><h1>{title}</h1>
{scope if wave else f'<p>{scope}</p>'}
<p>Seed 42，{budget_text}，550 决策预热。观测 20 维，决策周期 0.08 s，MPC 周期 0.04 s。{model_caption}结论限于本次单种子、同参考轨迹的速度对比。</p>
<nav><a href="#metrics">{controller_count}控制器指标</a><a href="#native">C++ 详细报告</a><a href="metrics.csv">指标 CSV</a><a href="summary.json">模型与数据来源</a>{budget_links}</nav>
{profile_note}
{neutral_note}
<section><h2>{weak_heading}</h2><p>Np=36，Nc=13，Qy={selected['q_y']}，Qpsi={selected['q_psi']}，Rdelta={selected['r_delta']}。
三种速度均通过全程零动作一致性。内部参考的横向差距为 {gap['lateral_gap_percent']:.2f}%（目标 25%–40%），航向差距为 {gap['heading_gap_percent']:.2f}%（目标约 10%–25%）。
候选搜索预算 {gap['evaluated']}，安全及转向筛选通过 {gap['eligible']} 组。横向目标{'达成' if gap['lateral_target_met'] else '未达成'}，航向目标{'达成' if gap['heading_target_met'] else '未达成'}。</p><ul>{model_list}</ul></section>
{training_section}
<section id="metrics"><h2>{'五工况控制指标' if wave and len(speeds)==5 else controller_count+'控制器指标'}</h2><p>横向误差为 Y−Yref(X)。航向为车身角差，航迹角加入侧偏。转向速率取命令相邻采样差，前轮角图使用实测平均前轮角。
Iy 与 Iheading 使用同速度弱 MPC 的 RMSE。{neutral_metric_note}求解和推理耗时为本机实测。</p>{headline_table}</section>
<section><h2>65 与 75 km/h 开发验证汇总</h2>
<p>两种速度等权平均。按误差从小到大，横向为 {lateral_order}，航向为 {heading_order}。最小改善率取两种速度、两项误差中的最小值。</p>
<div class="table"><table><thead><tr><th>控制器</th><th>横向均值 (m)</th><th>航向均值 (°)</th><th>最小改善率</th><th>两工况均胜弱 MPC</th><th>梯度更新</th></tr></thead>
<tbody>{''.join(ranking_rows)}</tbody></table></div></section>
{''.join(sections)}
{wave_conclusion}
{strong_section}
<section id="native"><h2>C++ 详细报告</h2><details><summary>展开原始控制与求解记录</summary><ul>{''.join(links)}</ul></details></section>
</body></html>'''
    (output/'index.html').write_text(page,encoding='utf-8')
    return output/'index.html'


def case_rankings(rows, meaningful_margin):
    fields=('peak1','peak2','mae1','mae2','rmse1','rmse2','peak_y_m','mae_y_m','rmse_y_m','rmse_heading_deg')
    algorithms=('tqc','td3','ddpg')
    labels={row['scenario_id']:(row['speed_kmh'],row['road_mu']) for row in rows}
    lookup={(row['scenario_id'],row['controller']):row for row in rows if row['controller'] in algorithms}
    result=[]
    for key,(speed,mu) in labels.items():
        for field in fields:
            values={algo:lookup[key,algo][field] for algo in algorithms}
            available=all(x is not None and np.isfinite(x) for x in values.values())
            order=sorted(algorithms,key=lambda algo:values[algo]) if available else []
            strict=available and all(values[a]<values[b] for a,b in zip(order,order[1:]))
            tqc,td3,ddpg=values.values()
            relative=lambda better,worse:100*(1-better/worse) if available and worse>0 else None
            margin1,margin2=relative(tqc,td3),relative(td3,ddpg)
            supported=strict and tuple(order)==algorithms
            result.append(dict(scenario_id=key,speed_kmh=speed,road_mu=mu,metric=field,**values,
                ranking=' < '.join(a.upper() for a in order) if strict else 'tie' if available else 'unavailable',
                tqc_first=bool(available and tqc<min(td3,ddpg)),
                td3_second=bool(available and min(tqc,ddpg)<td3<max(tqc,ddpg)),
                ddpg_third=bool(available and ddpg>max(tqc,td3)),hypothesis_supported=bool(supported),
                td3_minus_tqc=td3-tqc if available else None,ddpg_minus_td3=ddpg-td3 if available else None,
                tqc_vs_td3_gain_percent=margin1,td3_vs_ddpg_gain_percent=margin2,
                meaningful_margin_pct=meaningful_margin,
                meets_both_margins=bool(supported and margin1 is not None and margin2 is not None and
                                        min(margin1,margin2)>=meaningful_margin),
                all_safe=all(lookup[key,algo]['legal']=='True' for algo in algorithms)))
    return result


def render_all6(lock_path, replay, output):
    """Build the six-case training-diagnostic report from sealed native replays."""
    import shutil
    from dataset_manager import read_json,sha,write_json
    from dual_segment import METRICS,diagnostic_minimum,measure,score_case
    from evaluate import write_rows
    from multi_case import ROLES,load_study,verify_training_runs
    from paper_style import DEMO_STYLE,configure,demo_line,finish
    from scenario_strong import independent_errors

    replay,output=Path(replay).resolve(strict=True),Path(output).resolve()
    lock,dataset,static=load_study(lock_path)
    upgraded=static['version'] in ('all6_static_baselines_v3','all6_static_joint_horizon_v1')
    evidence=read_json(replay/'replay_lock.json')
    models=verify_training_runs(lock_path,lock,[m['path'] for m in evidence['models'].values()])
    if (models!=evidence['models'] or evidence['study_lock_sha256']!=sha(lock_path) or
        evidence['policy_replay_metrics_sha256']!=sha(replay/'policy_replay_metrics.csv') or
        evidence['buffer_audit_sha256']!=sha(replay/'replay_buffer_audit.json')):
        raise ValueError('All-six policy and replay evidence differs from its lock')
    output.mkdir(parents=True,exist_ok=False)
    figures=output/'figures'; figures.mkdir()
    audit=output/'audit'; audit.mkdir()
    configure()
    algos=('ddpg','td3','tqc')
    controls=('weak_mpc','neutral_mpc',*algos)
    rows=run_csv(replay/'policy_replay_metrics.csv')
    by_case={(r['scenario_id'],r['controller']):r for r in rows}
    wanted={(case,algo) for case in dataset['train_scenarios'] for algo in algos}
    if set(by_case)!=wanted or len(rows)!=len(wanted):
        raise ValueError('Incomplete or duplicated frozen case replays')

    def draw(name,panels,*,title='',episode_count=None,layout=None):
        nr,nc=layout or (len(panels),1)
        fig,axes=plt.subplots(nr,nc,figsize=(8.4,2.15*nr+.8),squeeze=False,
                             sharex=not bool(layout))
        for ax,(label,unit,series) in zip(axes.flat,panels,strict=True):
            for key,x,value in series:
                demo_line(ax,key,x,value,step=name.startswith('weights_'))
            ax.set(title=label,ylabel=unit)
            if episode_count:
                ax.set(xlabel='Episode',xlim=(1,episode_count))
            ax.grid(alpha=.22)
        if not episode_count:
            for ax in axes[-1]:
                ax.set_xlabel('X (m)')
        handles={}
        for ax in axes.flat:
            for line,name_ in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(name_,line)
        if title:
            fig.suptitle(title,y=.995,fontsize=13)
        fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.94 if title else .99),
                   ncol=3,frameon=False,fontsize=8)
        fig.tight_layout(rect=(0,0,1,.82 if title else .89))
        finish(fig,figures/name,dpi=300,layout=False)

    exposure,training,returns=[],[],[]
    training_series={}
    episodes=lock['episodes_per_case']*6
    for algo in algos:
        run=Path(models[algo]['path']); m=read_json(run/'manifest.json'); stats=m['training_data']
        ledger=run_csv(run/'episode_returns.csv')
        valid=[r for r in ledger if r['completed']=='True']
        decisions=np.cumsum([int(r['decisions']) for r in ledger])
        done_axis=np.cumsum([r['completed']=='True' for r in ledger])
        training_series[algo]=dict(value=[float(r['return_']) for r in valid],logs=run_csv(run/'training_logs/progress.csv'),
                                   decisions=decisions,completed=done_axis,episodes=valid)
        returns.extend(dict(algorithm=algo,completed_episode=int(n),**r) for n,r in zip(done_axis,ledger,strict=True))
        exposure.extend(dict(algorithm=algo,scenario_id=key,**counts) for key,counts in stats['exposure_by_scenario'].items())
        training.append(dict(algorithm=algo,completed_episodes=m['completed_episodes'],attempts=len(ledger),
            collected_decisions=stats['collected_decisions'],replay_samples=stats['final_replay_decisions'],
            gradient_updates=stats['gradient_updates'],qp_failures=sum(c['qp_failures'] for c in stats['exposure_by_scenario'].values()),
            safety_abnormal_episodes=sum(c['safety_abnormal_episodes'] for c in stats['exposure_by_scenario'].values()),
            final_model_sha256=m['final_model_sha256']))
    write_rows(output/'training_exposure.csv',exposure)
    write_rows(output/'training_summary.csv',training)
    write_rows(output/'episode_returns.csv',returns)

    def loss_series(field, names):
        result=[]
        for algo in names:
            series=training_series[algo]
            logs=[r for r in series['logs'] if r.get(field)]
            pos=np.searchsorted(series['decisions'],[int(r['time/total_timesteps']) for r in logs],side='right')-1
            result.append((algo,series['completed'][np.maximum(pos,0)],[float(r[field]) for r in logs]))
        return result

    draw('training',[('回报','Episode return',[(k,np.arange(1,episodes+1),training_series[k]['value']) for k in algos]),
         ('Actor','Loss',loss_series('train/actor_loss',algos)),('Critic','Loss',loss_series('train/critic_loss',algos)),
         ('TQC','Entropy coefficient',loss_series('train/ent_coef',('tqc',)))],episode_count=episodes,layout=(2,2))
    tracking=[]; segments=[]; gains=[]; native_links=[]; fixed_rows=[]; cards=[]; labels={}; behavior=[]
    gmin={algo:[] for algo in algos}
    for key in dataset['train_scenarios']:
        record=dataset['scenarios'][key]; sig=record['physical_signature']; baseline=static['cases'][sig]; bounds=baseline['bounds_m']
        speed,mu=baseline['speed_kmh'],baseline['road_mu']
        suffix=f'{speed:g}_mu{round(10*mu):02d}'
        title=f'{speed:g} km/h · μ={mu:g}'; labels[key]=title
        sim=lock['cases'][sig]['simfile']
        from scenario_sets import describe_case
        reference=describe_case(sim)['reference_table']
        ref=np.array([[float(x) for x in r.split(',')[:2]] for r in reference[1:-1]])
        fixed={role:baseline['baselines'][role]['metrics'] for role in ROLES}
        for role,item in fixed.items():
            selection=baseline['baselines'][role].get('selection',item)
            fixed_rows.append(dict(item,scenario_id=key,speed_kmh=speed,road_mu=mu,controller=role,
                                   target_met=selection['target_met'],
                                   lateral_gap_percent=selection.get('lateral_gap_percent',0.),
                                   **({'separation_percent':selection.get('separation_percent')} if upgraded else {})))
        traces={}
        for ctrl in controls:
            if ctrl in algos:
                row=by_case[key,ctrl]
                if row['physical_signature']!=sig or row['model_sha256']!=models[ctrl]['final_sha256']:
                    raise ValueError('Frozen replay uses another case or model')
            else:
                row=fixed[ctrl.removesuffix('_mpc')]
            trace=Path(row['trace']); data=control_trace(trace); traces[ctrl]=data
            if sha(trace)!=row['trace_sha256'] or ctrl in algos and sha(trace.with_name('report.html'))!=row['cpp_report_sha256']:
                raise ValueError(f'Frozen CarSim replay output changed: {trace}')
            measured=measure(data,bounds,include_mae=upgraded)
            independently=independent_errors(trace,bounds,full_metrics=True,include_mae=upgraded)
            for field,v in independently.items():
                expected=measured.get(field,row.get(field))
                if v is not None and not np.isclose(float(expected),v,rtol=0,atol=1e-10):
                    raise ValueError(f'Independent metric differs for {key} {ctrl} {field}')
            p={field:row[field] for field in ('terminated','legal','steering_rate_rms_degps','mpc_solve_mean_ms')}
            tracking.append(dict(scenario_id=key,speed_kmh=speed,road_mu=mu,controller=ctrl,**independently,**p,
                                 policy_inference_mean_ms=row.get('policy_inference_mean_ms','')))
            for i in (1,2):
                segments.append(dict(scenario_id=key,speed_kmh=speed,road_mu=mu,controller=ctrl,segment=i,
                    start_m=bounds[i-1],end_m=bounds[i],peak_y_m=measured[f'peak{i}'],rmse_y_m=measured[f'rmse{i}'],
                    **({'mae_y_m':measured[f'mae{i}']} if upgraded else {}),
                    samples=measured[f'samples{i}']))
            if ctrl in algos:
                score=score_case(data,bounds,{'weak_mpc':fixed['weak'],'neutral_mpc':fixed['neutral']},
                                 legal=row['legal']=='True',allow_missing_baseline=True)
                gmin[ctrl].append(score)
                gains.append(dict(scenario_id=key,speed_kmh=speed,road_mu=mu,algorithm=ctrl,**score))
                if upgraded:
                    stride=int(lock['cases'][sig]['parity']['decision_steps'])
                    for field in ('np','q_y','q_psi','r_delta'):
                        actual=data[field][::stride]; requested=data[f'action_{field}_normalized'][::stride]
                        target=data[f'target_{field}'][::stride]
                        behavior.append(dict(scenario_id=key,speed_kmh=speed,road_mu=mu,algorithm=ctrl,tuning=field,
                            requested_saturated_fraction=float(np.mean(np.abs(requested)>=.98)),
                            executed_min=float(actual.min()),executed_max=float(actual.max()),executed_std=float(actual.std()),
                            slew_limited_fraction=float(np.mean(~np.isclose(actual,target,rtol=1e-8,atol=1e-8))),
                            final_episode_return=row['episode_return'],rmse_y_m=independently['rmse_y_m'],
                            rmse_heading_deg=independently['rmse_heading_deg'],
                            reward_y_loss=row['mean_reward_y_loss'],reward_heading_loss=row['mean_reward_heading_loss']))
            native=Path('cpp_reports')/suffix/ctrl
            shutil.copytree(trace.parent,output/native)
            native_links.append(f'<li><a href="{(native/"report.html").as_posix()}">{title} · {DEMO_STYLE[ctrl][0]}</a></li>')

        def series(field,scale=1):
            return [(name,d['x_m'],d[field]*scale) for name,d in traces.items()]

        paper=f'paper_tracking_{suffix}'; weights=f'weights_{suffix}'
        draw(paper,[('(a) Trajectory','Y (m)',[('reference',ref[:,0],ref[:,1]),*series('y_m')]),
             ('(b) Lateral error','ey (m)',series('ey_m')),('(c) Heading error','Heading (°)',series('epsi_rad',180/np.pi)),
             ('(d) Steering angle','Wheel angle (°)',series('actual_steer_rad',180/np.pi))],title=title,layout=(2,2))
        draw(weights,[(k,unit,series(k.lower())) for k,unit in (
             ('Np','Steps'),('q_y','Qy'),('q_psi','Qpsi'),('r_delta','Rdelta'))],title=title,layout=(2,2))
        details=[]
        if upgraded:
            if np.any([measured[f'samples{i}'] for i in (1,2)]):
                panels=[]
                for i in (1,2):
                    curves=[]
                    for ctrl,d in traces.items():
                        x=d['x_m']; last=x<bounds[i] if i==1 else x<=bounds[i]
                        mask=(x>=bounds[i-1])&last
                        curves.append((ctrl,x[mask],d['ey_m'][mask]))
                    panels.append((f'Wave {i} lateral error','ey (m)',curves))
                detail=f'wave_detail_{suffix}'; draw(detail,panels,title=title,layout=(1,2)); details.append(detail)
        cards.append((title,paper,*details,weights))
    fixed_name='baseline' if upgraded else 'scenario_baseline'
    write_rows(output/f'{fixed_name}_metrics.csv',fixed_rows)
    fields=('scenario_id','speed_kmh','road_mu','controller','np','nc','dt_s','q_y','q_psi','r_delta','lateral_gap_percent','target_met')
    if upgraded:
        fields+=('separation_percent',)
    write_rows(output/f'{fixed_name}_parameters.csv',[{k:r[k] for k in fields} for r in fixed_rows])
    write_rows(output/'metrics.csv',tracking)
    write_rows(output/'segment_metrics.csv',segments)
    write_rows(output/'segment_gains.csv',gains)
    rankings=[]
    if upgraded:
        rankings=case_rankings(tracking,lock['adjacent_ranking_margin_pct'])
        write_rows(output/'algorithm_ranking_by_case.csv',rankings)
        write_rows(output/'action_diagnostics.csv',behavior)
    minima=[dict(algorithm=k,six_case_gmin=diagnostic_minimum([r['gmin'] for r in gmin[k]]),
                 passed_cases=sum(r['passed'] for r in gmin[k]),safe_cases=sum(r['legal'] for r in gmin[k])) for k in algos]
    write_rows(output/'six_case_gmin.csv',minima)
    for row in exposure:
        row['case']=labels[row['scenario_id']]
    draw('reward_by_case',[(labels[key],'Episode return',[(k,np.arange(1,lock['episodes_per_case']+1),
         [float(r['return_']) for r in training_series[k]['episodes'] if r['scenario_id']==key]) for k in algos])
         for key in dataset['train_scenarios']],episode_count=lock['episodes_per_case'],layout=(3,2))
    write_json(output/'model_selection.json',dict(method='final_training_diagnostic',independent_validation=False,
               independent_test=False,models=models),exclusive=True)
    write_json(output/'summary.json',dict(dataset_version=dataset['dataset_version'],dataset_hash=dataset['dataset_hash'],
        study_lock_sha256=sha(lock_path),study_assignments=dataset['study_assignments'],baseline_map_sha256=lock['baseline_map_sha256'],
        conditioning=lock['action_mapping_version'],reward_scheme=lock['reward_scheme'],train=training,six_case_gmin=minima,
        separate_independent_validation=False,separate_independent_test=False),exclusive=True)
    for name,src in (('study_lock.json',lock_path),('baseline_case_map.json',lock['baseline_case_map']),
                     ('reward_numeric_audit.csv',Path(lock_path).with_name('reward_numeric_audit.csv')),
                     ('replay_buffer_audit.json',replay/'replay_buffer_audit.json'),
                     ('replay_lock.json',replay/'replay_lock.json')):
        shutil.copy2(src,audit/name)

    def table(items,fields):
        return ('<div class="table"><table><thead><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in fields)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(r.get(k,"—")))}</td>' for k in fields)+
            '</tr>' for r in items)+'</tbody></table></div>')

    def plot(name):
        return (f'<figure><img src="figures/{name}.png" alt="{name}" loading="lazy">'
                f'<figcaption><a href="figures/{name}.pdf">矢量 PDF</a></figcaption></figure>')

    links=' · '.join(f'<a href="{file}.csv">{file}</a>' for file in ('metrics',fixed_name+'_parameters',
        fixed_name+'_metrics','training_exposure','training_summary','episode_returns','segment_metrics','segment_gains','six_case_gmin')+
        (('algorithm_ranking_by_case','action_diagnostics') if upgraded else ()))
    title='六工况共享四维 DRL-MPC · 训练内诊断'
    initialization='Neutral' if all(case.get('initialization_role')=='neutral' for case in lock['cases'].values()) else 'Weak'
    metric_labels=('speed_kmh','road_mu','controller','rmse_y_m','rmse_heading_deg','rmse_course_deg','peak1','peak2',
        'rmse1','rmse2','peak_measured_ay_mps2','peak_measured_beta_deg','qp_failures','terminated','legal')
    rank_section=''
    if upgraded:
        metric_labels=metric_labels[:6]+('peak_y_m','mae_y_m','mae1','mae2')+metric_labels[6:]
        rank_section=('<h2>逐工况误差排序审计</h2><p>越小越好。相邻算法均改善至少 2% 为本报告的实用裕量标记。'
            '详细差距按两个相邻比较分别记录。</p>'+table(rankings,('speed_kmh','road_mu','metric','ranking',
                'tqc_vs_td3_gain_percent','td3_vs_ddpg_gain_percent','hypothesis_supported','meets_both_margins'))+'\n')
    (output/'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>{title}</title>
<style>body{{font:16px "Times New Roman",SimHei,serif;max-width:1100px;margin:30px auto;padding:0 18px}} .table{{overflow:auto}}table{{border-collapse:collapse}}td,th{{padding:6px 9px;border-bottom:1px solid #ddd;white-space:nowrap}}figure{{margin:24px auto;max-width:890px}}img{{width:100%}}figcaption{{text-align:center}}</style>
<h1>{title}</h1><p>dataset_v2_all6_train · seed 42 · 每算法 {episodes} 个完整回合。三组各自使用同一冻结工况序列和独立经验池。
主图策略均为 final。实验数据全部来自六个训练工况。独立验证及测试尚未建立。</p>
<p>四维策略从各工况的 {initialization} MPC 参数开始，奖励以该工况的 Neutral 分段指标归一。固定权重整定的收益独立于策略学习。</p>
<p>{links} · <a href="model_selection.json">模型及检查点 SHA256</a> · <a href="audit/study_lock.json">冻结研究契约</a></p>
<h2>训练与经验池</h2>{table(training,('algorithm','completed_episodes','collected_decisions','replay_samples','gradient_updates','qp_failures','safety_abnormal_episodes'))}
{plot('training')}{plot('reward_by_case')}
<h2>工况曝光</h2>{table(exposure,('algorithm','case','completed','decisions','replay_samples','mean_episode_return','qp_failures','safety_abnormal_episodes'))}
<h2>全程与双区段指标</h2>{table(tracking,metric_labels)}
{table(minima,('algorithm','six_case_gmin','passed_cases','safe_cases'))}
<p>Gmin 取六工况各四项横向区段改善率的最小值。每项使用同工况 Weak 与 Neutral 指标的较优值。严格通过仍要求全程 RMSE 不劣于 Neutral，且完赛和稳定性通过。</p>
{rank_section}{''.join(f'<section><h2>{name}</h2>{"".join(plot(card) for card in names)}</section>' for name,*names in cards)}
<h2>固定基线整定</h2>{table(fixed_rows,fields)}
<h2>C++ 详细报告</h2><ul>{''.join(native_links)}</ul></html>''',encoding='utf-8')
    return output/'index.html'


def render_fast_adaptation(source, output):
    """Rebuild the rate and optimizer diagnostics from sealed native results."""
    import shutil
    from dataset_manager import read_json,sha,write_json
    from evaluate import write_rows
    from algorithms import ALGORITHMS as model_loaders
    from fast_adaptation import ALGORITHMS, BRIDGE_NAMES, ERRORS, read_rows, read_stage, tracking_error
    from paper_style import DEMO_STYLE,configure,demo_line,finish
    from train import load_training_settings

    root,output=Path(source).resolve(strict=True),Path(output).resolve()
    history=root/'history'
    study=root/'pilots'
    selection=read_json(study/'summary.json') if (study/'summary.json').is_file() else {'status':'native_preflight_only'}
    validation=read_json(root/'validation'/'summary.json')
    primary=selection.get('horizon') or selection.get('weight')
    core_metrics=[]
    core_summary=None
    primary_traces={}
    if primary:
        trial=Path(primary['trial'])
        if sha(trial)!=primary['trial_sha256']:
            raise ValueError('Selected pilot provenance changed')
        render_all6(trial,trial.parent/'replay',output)
        core_summary=read_json(output/'summary.json')
        core_metrics=read_rows(output/'metrics.csv')
        primary_traces={(r['scenario_id'],r['controller']):r['trace'] for r in
                        read_rows(trial.parent/'replay'/'policy_replay_metrics.csv')}
        index=(output/'index.html').read_text(encoding='utf-8')
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output/'audit').mkdir()
        (output/'figures').mkdir()
        (output/'cpp_reports').mkdir()
        index='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六工况实车模型动作执行诊断</title></html>'

    audit=output/'audit'
    figures=output/'figures'
    for name,expected in read_json(history/'history_lock.json')['evidence_sha256'].items():
        if sha(history/name)!=expected:
            raise ValueError(f'Historical action audit changed: {name}')
        shutil.copy2(history/name,output/name)
    for folder,names in ((history,('history_lock.json',)),(root/'validation',('summary.json','native_inventory.csv')),
                         (root/'mechanism',('mask_metrics.csv','mask_peak_events.csv','td3_late_checkpoint_metrics.csv','critic_actor_probe.json'))):
        for name in names:
            path=folder/name
            if path.is_file():
                shutil.copy2(path,audit/(folder.name+'_'+name))

    rates,responses,scores,training,optimizer,hyper_cases=[],[],[],[],[],[]
    stages=[('weight',root/'weight_stage'),('np',study/'np_native')]
    seen=set()
    for phase,native in stages:
        if not native.exists():
            continue
        read_stage(native)
        rows=[dict(r,phase=phase) for r in read_rows(native/'rate_ablation.csv')]
        for row in rows:
            trace=Path(row['trace'])
            if sha(trace)!=row['trace_sha256'] or sha(trace.with_name('report.html'))!=row['cpp_report_sha256']:
                raise ValueError('Native rate diagnostic trace or C++ report changed')
        rates.extend(rows)
        responses.extend(dict(r,phase=phase) for r in read_rows(native/'parameter_response_metrics.csv'))
        folder=study/phase
        if (folder/'selection.json').is_file():
            for name in ('protocol.json','selection.json'):
                shutil.copy2(folder/name,audit/(phase+'_pilot_'+name))
            for arm,arm_spec in read_json(folder/'selection.json')['arms'].items():
                scores.append(dict(phase=phase,arm=arm,**arm_spec))
                lock=Path(arm_spec['trial'])
                if lock not in seen:
                    seen.add(lock)
                    for algo in ALGORITHMS:
                        training.append((phase,arm,algo,lock))
        for name in ('plan.json','stage.json'):
            shutil.copy2(native/name,audit/(phase+'_'+name))
    hyper=study/'hyper'/'hyperparameter_ablation.csv'
    if hyper.is_file():
        for name in ('protocol.json','diagnostic_selection.json'):
            shutil.copy2(hyper.parent/name,audit/('hyper_'+name))
        optimizer=read_rows(hyper)
        for setting in optimizer:
            lock=Path(setting['study'])
            algo=setting['algorithm']
            if lock not in seen:
                training.append(('hyper',setting['setting'],algo,lock))
                seen.add(lock)
            evidence=lock.parent/'replay'/'policy_replay_metrics.csv'
            if sha(evidence)!=read_json(evidence.with_name('replay_lock.json'))['policy_replay_metrics_sha256']:
                raise ValueError('Hyperparameter replay evidence changed')
            hyper_cases.extend(dict(r,setting=setting['setting']) for r in read_rows(evidence) if r['controller']==algo)
    training_rows=[]
    behavior=[]
    safety=[]
    schedule_hashes=set()
    for phase,arm,algo,lock in training:
        m=read_json(lock.parent/algo/'manifest.json')
        if m['study_lock_sha256']!=sha(lock) or m['final_model_sha256']!=sha(lock.parent/algo/'final_model.zip'):
            raise ValueError('Training summary provenance changed')
        exp=read_json(lock)
        expected=load_training_settings(exp['training_config'],exp.get('training_overrides',{}).get(algo,()))
        expected['buffer_size']=exp['replay_buffer_size']
        if expected!=m['training_settings'] or exp['seed']!=m['seed']:
            raise ValueError('Pilot settings differ from the preregistered override')
        case_schedule=sha(lock.parent/algo/'completion_schedule.json')
        schedule_hashes.add(case_schedule)
        stats=m['training_data']
        exposure=stats['exposure_by_scenario']
        model=model_loaders[algo].load(lock.parent/algo/'final_model.zip',device='cpu')
        optimizer_steps=sorted({int(v['step'].item()) for v in model.actor.optimizer.state.values() if 'step' in v})
        progress=read_rows(lock.parent/algo/'training_logs'/'progress.csv')
        logged={}
        for metric in ('train/actor_loss','train/critic_loss','train/ent_coef','train/ent_coef_loss'):
            values=[float(r[metric]) for r in progress if r.get(metric)]
            if values:
                label=metric.removeprefix('train/')
                logged.update({label+'_first':values[0],label+'_final':values[-1]})
        training_rows.append(dict(phase=phase,arm=arm,algorithm=algo,
            completed_episodes=m['completed_episodes'],decisions=stats['collected_decisions'],
            replay_samples=stats['final_replay_decisions'],gradient_updates=stats['gradient_updates'],
            training_qp_failures=sum(v['qp_failures'] for v in exposure.values()),
            unsafe_training_episodes=sum(v['safety_abnormal_episodes'] for v in exposure.values()),
            case_schedule_sha256=case_schedule,actor_lr=m['algorithm_design']['actor_learning_rate'],
            actor_optimizer_steps=optimizer_steps,
            final_model_sha256=m['final_model_sha256'],**logged))
        replay=lock.parent/'replay'/'policy_replay_metrics.csv'
        replay_lock=read_json(replay.with_name('replay_lock.json'))
        if replay_lock['policy_replay_metrics_sha256']!=sha(replay):
            raise ValueError('Rate pilot replay evidence changed')
        for r in read_rows(replay):
            if r['controller']!=algo:
                continue
            if sha(r['trace'])!=r['trace_sha256']:
                raise ValueError('Pilot trace differs from replay evidence')
            safety.append(dict(r,phase=phase,arm=arm,kind='trained_final'))
            for record in tracking_error(control_trace(r['trace']),exp['cases'][r['physical_signature']]['action_envelope']):
                behavior.append(dict(phase=phase,arm=arm,algorithm=algo,scenario_id=r['scenario_id'],
                                     speed_kmh=r['speed_kmh'],road_mu=r['road_mu'],**record))
    if len(schedule_hashes)>1:
        raise ValueError('Rate and optimizer pilots did not share the actual case schedule')
    safety.extend(rates)
    if (audit/'mechanism_mask_metrics.csv').is_file():
        safety.extend(dict(r,phase='mechanism',kind='masked_frozen_policy',arm=r['masked_parameter']+'_'+r['reference'])
                      for r in read_rows(audit/'mechanism_mask_metrics.csv'))
    safety_fields=('phase','arm','kind','scenario_id','speed_kmh','road_mu','controller','legal',
                   'terminated','qp_failures','peak_measured_ay_mps2','peak_measured_beta_deg',
                   'peak_actual_steer_deg','steering_rate_rms_degps','steering_rate_peak_degps')
    for name,rows in (('parameter_response_metrics.csv',responses),('rate_ablation.csv',rates),
                      ('rate_pilot_selection.csv',scores),('training_summary.csv',training_rows),
                      ('hyperparameter_ablation.csv',optimizer),('hyperparameter_cases.csv',hyper_cases),
                      ('pilot_policy_action_diagnostics.csv',behavior),
                      ('safety_metrics.csv',[{k:r.get(k) for k in safety_fields} for r in safety])):
        if rows:
            write_rows(output/name,rows)

    old_path=read_json(root/'weight_stage'/'plan.json')['prior']
    old_root=Path(old_path).parent/'replay'
    old_csv=old_root/'policy_replay_metrics.csv'
    if sha(old_csv)!=read_json(old_root/'replay_lock.json')['policy_replay_metrics_sha256']:
        raise ValueError('Changed historical replay source')
    old_metrics={}
    from scenario_strong import independent_errors

    original=read_json(old_path)
    original_cases={case['scenario_id']:case for case in original['cases'].values()}
    for row in read_rows(old_csv):
        if sha(row['trace'])!=row['trace_sha256']:
            raise ValueError('Changed historical trace')
        bounds=original['cases'][row['physical_signature']]['bounds_m']
        old_metrics[row['scenario_id'],row['controller']]=independent_errors(row['trace'],bounds,
                                                            full_metrics=True,include_mae=True)
    pairs=[]
    for side,rows in (('common_rate_pilot',core_metrics),('single_factor_pilot',hyper_cases)):
        for row in rows:
            old=old_metrics.get((row['scenario_id'],row['controller']))
            if old:
                for key in ERRORS:
                    if row.get(key):
                        pairs.append(dict(scope=side,setting=row.get('setting','common_default'),scenario_id=row['scenario_id'],
                           speed_kmh=row['speed_kmh'],road_mu=row['road_mu'],controller=row['controller'],metric=key,
                           historical_3000_episodes=old[key],pilot_600_episodes=float(row[key]),
                           pilot_minus_historical=float(row[key])-old[key]))
    if pairs:
        write_rows(output/'historical_pilot_comparison.csv',pairs)

    configure()
    assets=[]
    labels=('Np (steps)','Qy','Qpsi','Rdelta')
    low=[r for r in rates if r['phase']=='weight' and float(r['road_mu'])==.6 and
         r['kind']=='step' and r['controller']=='strong']
    if low:
        fig,axes=plt.subplots(2,2,figsize=(8.4,5.3))
        for (ax,key,label) in zip(axes.flat,BRIDGE_NAMES,labels,strict=True):
            for row,color,style in zip(low,('#000000','#EA580C','#9333EA'),('-', '-.', '--'),strict=True):
                data=control_trace(row['trace'])
                ends=np.minimum(np.arange(2,len(data[key])+2,2),len(data[key]))-1
                center=original_cases[row['scenario_id']]['action_envelope'][key]['weak_center']
                ax.step(np.r_[0.,data['time_s'][ends]],np.r_[center,data[key][ends]],where='post',
                        color=color,ls=style,label=f'{float(row["weight_ratio"]):.2f}')
            ax.axhline(data['target_'+key][0],color='#444444',ls=':',label='Strong target')
            ax.set(xlabel='Decision time (s)',ylabel=label,xlim=(0,3.4))
            ax.grid(alpha=.2)
        handles,legends=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,legends,loc='upper center',ncol=4,frameon=False)
        fig.tight_layout(rect=(0,0,1,.91))
        finish(fig,figures/'strong_parameter_step_70_mu06',dpi=220,layout=False)
        assets.append('strong_parameter_step_70_mu06')
    low_tqc=[r for r in rates if r['phase']=='weight' and float(r['road_mu'])==.6 and
             r['kind']=='frozen_policy' and r['controller']=='tqc']
    if low_tqc:
        fig,axes=plt.subplots(1,2,figsize=(8.4,3.3))
        bounds=original_cases[low_tqc[0]['scenario_id']]['bounds_m']
        for i,ax in enumerate(axes):
            for row,color,style in zip(low_tqc,('#000000','#EA580C','#9333EA'),('-', '-.', '--'),strict=True):
                data=control_trace(row['trace'])
                ax.plot(data['x_m'],data['ey_m'],color=color,ls=style,label=f'{float(row["weight_ratio"]):.2f}')
            ax.set(xlabel='X (m)',ylabel='Lateral error (m)',title=f'Wave {i+1}',xlim=bounds[i:i+2])
            ax.grid(alpha=.2)
        handles,legends=axes[0].get_legend_handles_labels()
        fig.legend(handles,legends,loc='upper center',ncol=3,frameon=False)
        fig.tight_layout(rect=(0,0,1,.88))
        finish(fig,figures/'frozen_tqc_wave_rate_70_mu06',dpi=220,layout=False)
        assets.append('frozen_tqc_wave_rate_70_mu06')
    by_case={}
    for row in core_metrics:
        if row['controller'] in ALGORITHMS:
            by_case.setdefault((row['speed_kmh'],row['road_mu']),[]).append(row)
    for (speed,mu),rows in by_case.items():
        fig,axes=plt.subplots(2,2,figsize=(8.4,5.3))
        for ax,key,label in zip(axes.flat,BRIDGE_NAMES,labels,strict=True):
            for row in rows:
                ctrl=row['controller']
                data=control_trace(primary_traces[row['scenario_id'],ctrl])
                demo_line(ax,ctrl,data['x_m'],data[key],suffix=' executed',step=True)
                ax.step(data['x_m'],data['target_'+key],where='post',color=DEMO_STYLE[ctrl][1],
                        ls=DEMO_STYLE[ctrl][2],lw=.8,alpha=.6,label=ctrl.upper()+' target')
            ax.set(xlabel='X (m)',ylabel=label)
            ax.grid(alpha=.2)
        handles,legends=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,legends,loc='upper center',ncol=3,frameon=False,fontsize=8)
        fig.tight_layout(rect=(0,0,1,.87))
        name=f'target_vs_executed_{float(speed):g}_mu{round(float(mu)*10):02d}'
        finish(fig,figures/name,dpi=220,layout=False)
        assets.append(name)

    def table(rows,fields):
        def cell(value):
            try:
                return format(float(value),'.6g')
            except (TypeError,ValueError):
                return html.escape(str(value))

        head=''.join(f'<th>{html.escape(key)}</th>' for key in fields)
        body=''.join('<tr>'+''.join(f'<td>{cell(r.get(key,""))}</td>' for key in fields)+'</tr>' for r in rows)
        return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

    names=('action_envelope_audit','action_slew_audit','action_tracking_error','peak_parameter_response',
           'parameter_response_metrics','rate_ablation','rate_pilot_selection','hyperparameter_ablation',
           'hyperparameter_cases','training_summary','segment_metrics','algorithm_ranking_by_case',
           'safety_metrics','historical_pilot_comparison','pilot_policy_action_diagnostics')
    links=' · '.join(f'<a href="{name}.csv">{name}</a>' for name in names if (output/f'{name}.csv').is_file())
    figures_html=''.join(f'<figure><img src="figures/{a}.png" alt="{a}" loading="lazy">'
                         f'<figcaption><a href="figures/{a}.pdf">PDF</a></figcaption></figure>' for a in assets)
    selected_rates=f'共同诊断配置采用权重倍率 {primary["weight_ratio"]:.2f}，Np 每决策 {primary["np_steps"]} 步。' if primary else ''
    selected_hyper='，'.join(f'{algo.upper()} {item["setting"]}' for algo,item in
                            selection.get('hyperparameters',{}).items() if item)
    section=f'''<section id="fast-adaptation"><h1>六工况动作响应与单因素预实验</h1>
<p>固定基线 v3。阶跃与冻结策略回放均为诊断。原始闭环模型与新训练策略来自对应的配置锁。</p>
<p>训练预实验每算法每工况 100 回合。当前独立开发验证合格数为 {validation['accepted_independent_validation']}。正式训练与独立检查点选择待真实开发验证。</p>
<p>{selected_rates}</p>
<p>{links}</p>
<h2>限速与先验阶跃</h2>{table([r for r in responses if r['parameter']=='q_y' and r['target_controller']=='strong'],
('phase','arm','speed_kmh','road_mu','legal','exact_time_s','exact_station_m','p90_time_s','p90_before_wave1'))}
<p>选参使用同一工况 Neutral 的对应指标作为分母。误差比越小越好。</p>
<h2>同预算闭环选参</h2>{table(scores,('phase','arm','legal','worst_ratio','mean_ratio','mean_strong_step_time_s'))}
<h2>超参数单因素预实验</h2>{table(optimizer,('algorithm','setting','legal','worst_ratio','mean_ratio','decisions','updates'))}
<p>{html.escape(selected_hyper)}</p>
{figures_html}</section>'''
    if '<h1>' in index:
        # Place the experiment overview ahead of the standard five-controller appendix.
        start=index.index('<h1>')
        index=index[:start]+section+index[start:]
    else:
        index=index.replace('</html>',section+'</html>')
    (output/'index.html').write_text(index,encoding='utf-8')
    write_json(output/'summary.json',dict(pilot=selection,validation=validation,formal_training=False,
        native_replay_count=len(rates),parameter_response_rows=len(responses),completed_training_trials=len(training_rows),
        common_main_plot_phase='training_diagnostic' if primary else None,
        common_controller_replay=core_summary,
        historical_comparison_budget='3000 historical episodes vs 600 current episodes',source=str(root)))
    return output/'index.html'


def render_phase_study(source, output):
    """Offline report for a strictly ordered suite of native environment trials."""
    import shutil
    from dataset_manager import read_json,sha,write_json
    from evaluate import write_rows
    from dual_segment import measure,score_case
    from fast_adaptation import ERRORS,read_rows,tracking_error
    from multi_case import load_study

    source,output=Path(source).resolve(strict=True),Path(output).resolve()
    stages=read_json(source/'envelope'/'progress.json')['stages']
    seq=read_json(source/'sequence'/'progress.json')
    stages.extend(seq['stages'])
    incumbent=read_json(source/'envelope'/'protocol.json')['reference']
    seed42_retained=seq['retained']
    confirmation_path=source/'confirmation'/'confirmation.json'
    confirmation=read_json(confirmation_path) if confirmation_path.is_file() else None
    retained=seed42_retained if confirmation and confirmation['promoted'] else incumbent
    formal_path=source/'confirmation'/'formal.json'
    if formal_path.is_file():
        formal=read_json(formal_path)
        if not confirmation or not confirmation['promoted'] or sha(formal['study'])!=formal['study_sha256']:
            raise ValueError('Formal study requires an unchanged, confirmed environment')
    else:
        formal=None
    main_trial=Path(formal['study'] if formal else retained)
    render_all6(main_trial,main_trial.parent/'replay',output)
    index=(output/'index.html').read_text(encoding='utf-8')
    summary=read_json(output/'summary.json')
    audit=output/'audit'
    for folder,label in ((source/'envelope','envelope'),(source/'sequence','sequence'),
                        (source/'potential','potential'),(source/'confirmation','confirmation')):
        for name in ('protocol.json','progress.json','confirmation.json'):
            if (folder/name).is_file():
                shutil.copy2(folder/name,audit/(label+'_'+name))

    copies=((source/'potential'/'segment_potential.csv','segment_potential.csv'),
            (source/'prediction_final'/'prediction_error_audit.csv','prediction_error_audit.csv'),
            (source/'historical_v3'/'reward_ablation.csv','reward_ablation.csv'))
    for path,name in copies:
        rows=read_rows(path)
        for row in rows:
            if sha(row['trace'])!=row['trace_sha256']:
                raise ValueError(f'Changed diagnostic trace: {row["trace"]}')
        shutil.copy2(path,output/name)
    envelopes,observations,safety,ablations,counts=[],[],[],[],[]
    behavior,exposure_summary,gmin=[],[],[]
    reference,_,baselines=load_study(incumbent)
    trials=[('fast_reference',Path(incumbent))]
    for stage in stages:
        factor=stage['factor']; preflight=Path(stage['preflight']).parent
        preflight_lock=read_json(stage['preflight'])
        if sha(preflight/'preflight.csv')!=preflight_lock['preflight_sha256']:
            raise ValueError('Changed native acceptance evidence')
        envelopes.extend(dict(r,factor=factor) for r in read_rows(preflight/'action_envelope_comparison.csv'))
        obs=preflight/'phase_observation_audit.csv'
        if obs.is_file():
            observations.extend(dict(r,factor=factor) for r in read_rows(obs))
        safety.extend(dict(r,factor=factor,source='native_probe') for r in read_rows(preflight/'preflight.csv'))
        if stage.get('trial'):
            trials.append((factor,Path(stage['trial'])))
    for factor,trial in trials:
        trial_lock=read_json(trial)
        replay=trial.parent/'replay'
        digest=read_json(replay/'replay_lock.json')['policy_replay_metrics_sha256']
        metrics_file=replay/'policy_replay_metrics.csv'
        if sha(metrics_file)!=digest:
            raise ValueError('Changed pilot replay evidence')
        rows=read_rows(metrics_file)
        for row in rows:
            if sha(row['trace'])!=row['trace_sha256']:
                raise ValueError('Changed pilot replay trace')
            data=control_trace(row['trace'])
            baseline=baselines['cases'][row['physical_signature']]['baselines']
            fixed=baseline['neutral']['metrics']
            bounds=reference['cases'][row['physical_signature']]['bounds_m']
            metrics=measure(data,bounds,include_mae=True)
            record=row|metrics
            scored=score_case(data,bounds,{role+'_mpc':baseline[role]['metrics'] for role in ('weak','neutral')},
                              legal=row['legal']=='True',allow_missing_baseline=True)
            ablations.append(dict(record,factor=factor,gmin=scored['gmin'],strict_waves=scored['passed'],
                                  all_waves_better=all(record[k] is not None and record[k]<fixed[k] for k in ERRORS[:6])))
            envelope=trial_lock['cases'][row['physical_signature']]['action_envelope']
            behavior.extend(dict(stat,factor=factor,algorithm=row['controller'],scenario_id=row['scenario_id'])
                            for stat in tracking_error(data,envelope))
            safety.append(dict(row,factor=factor,source='trained_final'))
        sampling=read_json(replay/'replay_buffer_audit.json')
        for algo in ('ddpg','td3','tqc'):
            m=read_json(trial.parent/algo/'manifest.json')
            selected=[r for r in ablations if r['factor']==factor and r['controller']==algo]
            minima=[r['gmin'] for r in selected if r['gmin'] is not None]
            gmin.append(dict(factor=factor,algorithm=algo,six_case_gmin=min(minima) if len(minima)==6 else None,
                            strict_cases=sum(r['strict_waves'] for r in selected),
                            all_six_wave_metrics_improved_cases=sum(r['all_waves_better'] for r in selected),
                            safe_cases=sum(r['legal']=='True' for r in selected)))
            audit_data=sampling[algo].get('case_balanced_replay')
            exposure=m['training_data']['exposure_by_scenario']
            exposure_summary.append(dict(factor=factor,algorithm=algo,completed_episodes=m['completed_episodes'],
                decisions=m['training_data']['collected_decisions'],updates=m['training_data']['gradient_updates'],
                training_qp_failures=sum(v['qp_failures'] for v in exposure.values()),
                safety_abnormal_episodes=sum(v['safety_abnormal_episodes'] for v in exposure.values())))
            for case,exposed in exposure.items():
                counts.append(dict(factor=factor,algorithm=algo,scenario_id=case,
                    decisions=exposed['decisions'],uniform_probability=exposed['replay_fraction'],
                    actual_draws=audit_data['draws'][case] if audit_data else None,
                    actual_draw_probability=audit_data['draws'][case]/sum(audit_data['draws'].values()) if audit_data else None,
                    batches=audit_data['batches'] if audit_data else None,
                    warmup_batches=audit_data['warmup_batches'] if audit_data else None,
                    transitions_by_segment=audit_data['transitions_by_segment'][case] if audit_data else None,
                    training_unsafe_episodes=exposed['safety_abnormal_episodes']))
    safety_fields=('factor','source','scenario_id','controller','target','legal','terminated','qp_failures',
                   'peak_measured_ay_mps2','peak_measured_beta_deg','steering_rate_rms_degps')
    write_rows(output/'action_envelope_comparison.csv',envelopes)
    write_rows(output/'phase_observation_audit.csv',observations)
    write_rows(output/'replay_sampling_audit.csv',counts)
    write_rows(output/'stage_metrics.csv',ablations)
    write_rows(output/'stage_gmin.csv',gmin)
    write_rows(output/'stage_training_summary.csv',exposure_summary)
    write_rows(output/'action_stage_diagnostics.csv',behavior)
    write_rows(output/'safety_metrics.csv',[{k:r.get(k) for k in safety_fields} for r in safety])
    rankings=read_rows(output/'algorithm_ranking_by_case.csv')
    def ranking_counts(include):
        rows=[r for r in rankings if r['metric'] in include]
        return dict(entries=len(rows),strict=sum(r['hypothesis_supported']=='True' for r in rows),
                    margin=sum(r['meets_both_margins']=='True' for r in rows),
                    tqc_first=sum(r['tqc_first']=='True' for r in rows),
                    td3_beats_ddpg=sum(float(r['td3'])<float(r['ddpg']) for r in rows if r['td3'] and r['ddpg']))
    rank9=ranking_counts(ERRORS[:-1])
    rank7=ranking_counts((*ERRORS[:6],'rmse_y_m'))
    summary.update(stages=stages,retained=retained,seed42_retained=seed42_retained,confirmation=confirmation,
                   formal=formal,main_trial=str(main_trial),independent_validation=False,ranking54=rank9,ranking42=rank7)
    write_json(output/'summary.json',summary)
    files=('action_envelope_comparison','phase_observation_audit','reward_ablation','replay_sampling_audit',
           'prediction_error_audit','segment_potential','stage_metrics','segment_metrics','algorithm_ranking_by_case',
           'six_case_gmin','safety_metrics','stage_gmin','stage_training_summary','action_stage_diagnostics')
    links=' · '.join(f'<a href="{k}.csv">{k}</a>' for k in files)
    rows=[]
    for stage in stages:
        candidate,comparison=stage.get('candidate',{}),stage.get('reference',{})
        rows.append(f'<tr><td>{stage["factor"]}</td><td>{stage["preflight_safe"]}</td>'
                    f'<td>{candidate.get("legal","—")}</td><td>{candidate.get("worst_ratio","—")}</td>'
                    f'<td>{comparison.get("worst_ratio","—")}</td><td>{candidate.get("dual_count","—")} / 18</td>'
                    f'<td>{len(stage["local_regressions"]) if candidate else "—"}</td>'
                    f'<td>{stage.get("promoted",False)}</td></tr>')
    retained_label='原快速执行配置' if retained==incumbent else f'{Path(retained).parent.parent.name} 组配置'
    main_label=('达到复核门槛后完成的正式训练' if formal else
                f'{main_trial.parent.parent.name} 组预实验' if main_trial!=Path(incumbent) else '原快速执行配置')
    if confirmation:
        repeated='通过' if confirmation['promoted'] else '未通过'
        confirmation_description=f'Seed 43 的成对复核{repeated}进阶门槛。'
    elif seed42_retained!=incumbent:
        confirmation_description='Seed 42 候选待 Seed 43 成对复核。'
    else:
        confirmation_description='Seed 42 无候选达到复核门槛。'
    body=f'''<section><h1>六工况动作、观测、奖励和经验采样消融</h1>
<p>A 三基线动作范围，B 阶段感知，C 双波段奖励，D 工况均衡经验采样。比较使用真实 CarSim 和冻结基线 v3。</p>
<p>综合方案保留{html.escape(retained_label)}。{confirmation_description} 主图和排名使用{html.escape(main_label)}的真实回放。独立开发验证仍待新增原生工况。</p>
<details><summary>候选契约与实验门槛</summary>
<p>每阶段每算法使用 Seed 42 和同一工况排程，每工况训练 100 个完赛回合。MPC 和 RL 周期为 0.04 s 和 0.08 s。Np 范围 28–44，每次最多变化 2 步，权重每次最大倍率为 1.30。</p>
<p>A 以三基线权重的 0.8 倍最小值和 1.25 倍最大值为边界，保留 Weak 零点和分段对数映射。B 在原有 20 项之外加入横向误差变化率、实测 Ay、两段几何进度和近远有符号曲率。C 以同工况 Neutral 的误差为参考，按真实行程归一，使用分段绝对、平方、峰值与最差段累计量的增量。D 将 256 条样本均匀分配到六个工况，剩余名额随机轮换。</p>
<p>进阶要求所有回放安全完赛、最差横向比至少改善 2%、双段六项同时改善的组合数至少持平，且相较已接受配置无超过 10% 的分段退化。双段统计的参照是同工况 Neutral。</p></details>
<p>{links}</p><table><thead><tr><th>阶段</th><th>预检安全</th><th>全部回放安全</th><th>最差误差比</th><th>对照误差比</th>
<th>双段六项均改善</th><th>局部退化超过 10%</th><th>纳入</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table><p>54 项中严格符合排序 {rank9["strict"]} 项，且相邻差距均达到 2% 的有 {rank9["margin"]} 项。</p></section>'''
    start=index.index('<h1>')
    (output/'index.html').write_text(index[:start]+body+index[start:],encoding='utf-8')
    return output/'index.html'


TRACKING_GRIDS=(('peak_y_m','mae_y_m','rmse_y_m'),('peak1','mae1','rmse1'),('peak2','mae2','rmse2'))


def render_checkpoint_convergence(rows, output, retained_cohort):
    from evaluate import write_rows
    from fast_adaptation import ALGORITHMS
    from paper_style import configure,demo_line,finish

    configure()
    for folder in ('figures','audit/ablations'):
        (output/folder).mkdir(parents=True,exist_ok=True)
    paths={}; tables=[]
    for cohort in sorted({row['cohort'] for row in rows}):
        stage=[row for row in rows if row['cohort']==cohort]
        fig,axes=plt.subplots(3,3,figsize=(10.2,7.2))
        for i,keys in enumerate(TRACKING_GRIDS):
            for j,key in enumerate(keys):
                ax=axes[i,j]
                for algo in ALGORITHMS:
                    curve=[]
                    for point in sorted({int(row['milestone']) for row in stage}):
                        selected=[r for r in stage if int(r['milestone'])==point and r['algorithm']==algo]
                        if len(selected)!=6 or len({r['scenario_id'] for r in selected})!=6:
                            raise ValueError('Every checkpoint requires six CarSim case metrics')
                        mean=float(np.mean([float(r[key]) for r in selected]))
                        steps=int(selected[0]['completed_at_checkpoint'])
                        curve.append((steps,mean))
                        tables.append(dict(cohort=cohort,algorithm=algo,requested_episode=point,
                            actual_completed_episodes=steps,actual_decisions=int(selected[0]['decision']),metric=key,
                            six_case_mean_m=mean,all_safe=all(r['legal']=='True' for r in selected)))
                    demo_line(ax,algo,[point[0] for point in curve],[point[1] for point in curve])
                ax.set(title=f'{("Full","Wave 1","Wave 2")[i]} {("Peak","MAE","RMSE")[j]}',
                       xlabel='Episode' if i==2 else None,ylabel='Error (m)' if j==0 else None)
                ax.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False)
        path=Path('figures' if cohort==retained_cohort else 'audit/ablations')/f'convergence_{cohort}'
        fig.tight_layout(rect=(0,0,1,.94))
        finish(fig,output/path,layout=False)
        paths[cohort]=path.as_posix()
    write_rows(output/'checkpoint_convergence.csv',tables)
    return paths


def render_targeted_study(source, output):
    """Render the selected shared policy and archive the common-control comparisons."""
    import shutil
    from dataset_manager import read_json,sha,write_json
    from evaluate import write_rows
    from fast_adaptation import ALGORITHMS,ERRORS,read_rows
    from paper_style import configure,demo_line,finish

    source,output=Path(source).resolve(strict=True),Path(output).resolve()
    calibrated=source/'reward_calibrated'
    reward=calibrated if (calibrated/'decision.json').is_file() else source/'reward'
    protocol=read_json(reward/'protocol.json')
    decision=read_json(reward/'decision.json')
    selected=Path(decision['selected'])
    retained=Path(protocol['retained'])
    v4=Path(decision['candidate_v4'])
    expected=v4 if decision['promoted'] else retained
    if selected!=expected or any(sha(decision[k])!=decision[k+'_sha256']
            for k in ('selected','matched_v3','candidate_v4')) or sha(retained)!=protocol['retained_sha256']:
        raise ValueError('Report selection differs from the sealed final decision')
    render_all6(selected,decision.get('selected_replay',selected.parent/'replay'),output)
    configure()
    audit=output/'audit'
    archive=audit/'ablations'
    archive.mkdir()
    phase_root=Path(protocol['prior_c']).parents[3]
    for name in ('envelope','sequence'):
        shutil.copy2(phase_root/name/'progress.json',archive/f'prior_{name}_progress.json')
    controls=('weak_mpc','neutral_mpc',*ALGORITHMS)
    retained_cohort='v4_3000' if decision['promoted'] else 'retained600'
    checkpoint_rows=[]
    for label,folder in (('historical',source/'history'),('matched_reward',reward/'milestone_replay')):
        lock=read_json(folder/'replay_lock.json')
        for name,key in (('checkpoint_metrics.csv','metrics_sha256'),('peak_events.csv','peak_events_sha256'),
                         ('protocol.json','protocol_sha256')):
            if sha(folder/name)!=lock[key]:
                raise ValueError('Changed checkpoint replay archive')
            shutil.copy2(folder/name,archive/f'{label}_{name}')
        for row in read_rows(folder/'checkpoint_metrics.csv'):
            if sha(row['trace'])!=row['trace_sha256']:
                raise ValueError('Changed CarSim replay trace')
            checkpoint_rows.append(row)
    for name in ('protocol.json','decision.json','reward_offline.csv','constraint_references.json'):
        shutil.copy2(reward/name,archive/name)
    for label in ('v3','v4'):
        for name in ('preflight.csv','reward_numeric_audit.csv','phase_observation_audit.csv'):
            shutil.copy2(reward/label/name,archive/f'{label}_{name}')
    for folder in (source/'history_diagnostics',source/'matched_diagnostics'):
        if folder.is_dir():
            shutil.copytree(folder,archive/folder.name)

    convergence=render_checkpoint_convergence(checkpoint_rows,output,retained_cohort)

    metrics=read_rows(output/'metrics.csv')
    fixed=read_rows(output/'baseline_metrics.csv')
    order=sorted({(float(r['speed_kmh']),float(r['road_mu']),r['scenario_id']) for r in metrics})
    labels=[f'{speed:g}\nμ={mu:g}' for speed,mu,_ in order]
    by={(r['scenario_id'],r['controller']):r for r in metrics}
    for r in fixed:
        by.setdefault((r['scenario_id'],r['controller']+'_mpc'),r)
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.2))
    for ax,key,title in zip(axes,TRACKING_GRIDS[0],('Peak','MAE','RMSE'),strict=True):
        for ctrl in controls:
            demo_line(ax,ctrl,np.arange(len(order)),[float(by[case,ctrl][key]) for _,_,case in order])
        ax.set(title=title,xlabel='Speed (km/h)',ylabel='Lateral error (m)' if key=='peak_y_m' else None,
               xticks=np.arange(len(order)),xticklabels=labels)
        ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,0,1,.89))
    finish(fig,output/'figures'/'full_lateral_metrics',layout=False)

    field_set={metric for row in TRACKING_GRIDS for metric in row}
    rankings=[r for r in read_rows(output/'algorithm_ranking_by_case.csv') if r['metric'] in field_set]
    case_counts=[]; baseline_rows=[]; portfolio=[]
    for speed,mu,case in order:
        ranks=[r for r in rankings if r['scenario_id']==case]
        case_counts.append(dict(scenario_id=case,speed_kmh=speed,road_mu=mu,
            strict=sum(r['hypothesis_supported']=='True' for r in ranks),
            tqc_first=sum(r['tqc_first']=='True' for r in ranks),
            td3_beats_ddpg=sum(float(r['td3'])<float(r['ddpg']) for r in ranks),
            failed_metrics=', '.join(r['metric'] for r in ranks if r['hypothesis_supported']!='True')))
        for algorithm in ALGORITHMS:
            for role in ('weak_mpc','neutral_mpc','strong_mpc'):
                for key in ERRORS:
                    value=float(by[case,algorithm][key]); reference=float(by[case,role][key])
                    baseline_rows.append(dict(scenario_id=case,speed_kmh=speed,road_mu=mu,algorithm=algorithm,
                        baseline=role,metric=key,error=value,reference=reference,ratio=value/reference))
    for algo in ALGORITHMS:
        rows=[by[case,algo] for _,_,case in order]
        ratios=[r for r in baseline_rows if r['algorithm']==algo and r['baseline']=='neutral_mpc']
        portfolio.append(dict(algorithm=algo,mean_peak_m=float(np.mean([float(r['peak_y_m']) for r in rows])),
            mean_mae_m=float(np.mean([float(r['mae_y_m']) for r in rows])),
            worst_lateral_ratio=max(r['ratio'] for r in ratios if r['metric'] in field_set),
            dual_wave_cases=sum(all(r['ratio']<1 for r in ratios if
                r['scenario_id']==case and r['metric'] in ERRORS[:6]) for _,_,case in order)))
    write_rows(output/'case_ranking_summary.csv',case_counts)
    write_rows(output/'baseline_comparison.csv',baseline_rows)
    write_rows(output/'portfolio_metrics.csv',portfolio)
    metadata=read_json(output/'summary.json')
    metadata.update(final_decision=decision,strict_total=sum(r['strict'] for r in case_counts),
        tqc_first=sum(r['tqc_first'] for r in case_counts),td3_beats_ddpg=sum(r['td3_beats_ddpg'] for r in case_counts),
        lateral_rankings=len(rankings),portfolio=portfolio,case_ranking_summary=case_counts)
    write_json(output/'summary.json',metadata)
    links=' · '.join(f'<a href="{path}">{label}</a>' for path,label in (
        ('case_ranking_summary.csv','各工况排序'),('portfolio_metrics.csv','六工况汇总'),
        ('baseline_comparison.csv','逐基线比较'),('checkpoint_convergence.csv','统一进度误差'),
        ('audit/ablations/decision.json','冻结决策'),('audit/ablations/reward_offline.csv','离线奖励复算'),
        ('audit/ablations/prior_envelope_progress.json','上一轮 A 组'),
        ('audit/ablations/prior_sequence_progress.json','上一轮 B/C/D 组')))
    controls_text='v4 正式 final' if decision['promoted'] else '保留的快速执行 final'
    cohort_links=' · '.join(f'<a href="{path}.png">{name}</a>' for name,path in convergence.items()
                            if name!=retained_cohort)
    case_table=''.join(f'<tr><td>{r["speed_kmh"]:g}</td><td>{r["road_mu"]:g}</td><td>{r["strict"]} / 9</td>'
        +f'<td>{r["tqc_first"]}</td><td>{r["td3_beats_ddpg"]}</td><td>{r["failed_metrics"]}</td></tr>' for r in case_counts)
    body=f'''<section><h1>六工况横向控制定向实验</h1>
<p>五控制器主图使用{controls_text}。全部工况均为训练内诊断。横向指标按冻结的 Neutral 参照复算。</p>
<p>{links}</p><p>54 项严格三级排序 {metadata["strict_total"]} 项。TQC 第一 {metadata["tqc_first"]} 项，TD3 优于 DDPG {metadata["td3_beats_ddpg"]} 项。</p>
<div class="table"><table><thead><tr><th>km/h</th><th>μ</th><th>严格三级排序</th><th>TQC 第一</th><th>TD3 优于 DDPG</th><th>未达排序的指标</th></tr></thead><tbody>{case_table}</tbody></table></div>
<figure><img src="figures/full_lateral_metrics.png" alt="Full-track Peak, MAE and RMSE"></figure>
<figure><img src="{convergence[retained_cohort]}.png" alt="CarSim tracking performance by episode"></figure>
<details><summary>历史及奖励对照收敛曲线</summary><p>{cohort_links}</p></details></section>'''
    index=output/'index.html'
    original=index.read_text(encoding='utf-8')
    start=original.index('<h1>')
    index.write_text(original[:start]+body+original[start:],encoding='utf-8')
    return index


def render_algorithm_convergence(source,output):
    """Publish the locked standard final plus fixed-episode diagnostic replays."""
    import shutil
    from algorithms import ALGORITHMS
    from convergence_study import MILESTONES,PRIMARY,SECONDARY
    from dataset_manager import read_json,sha,write_json
    from evaluate import write_rows
    from fast_adaptation import read_rows
    from paper_style import demo_line,finish

    source,output=Path(source).resolve(strict=True),Path(output).resolve()
    completed=read_json(source/'finished.json')
    study=Path(completed['study'])
    replay=Path(completed.get('replay',study.parent/'replay'))
    snapshots=source/'milestone_replay'
    native=read_json(snapshots/'replay_lock.json')
    if (sha(study)!=completed['study_sha256'] or
            sha(replay/'policy_replay_metrics.csv')!=completed['final_metrics_sha256'] or
            sha(snapshots/'checkpoint_metrics.csv')!=completed['milestones_sha256'] or
            native['metrics_sha256']!=completed['milestones_sha256'] or
            sha(snapshots/'protocol.json')!=native['protocol_sha256']):
        raise ValueError('Convergence evidence differs from the frozen locks')
    render_all6(study,replay,output)
    rows=read_rows(snapshots/'checkpoint_metrics.csv')
    if any(sha(row['trace'])!=row['trace_sha256'] for row in rows):
        raise ValueError('A native checkpoint trace changed')
    render_checkpoint_convergence(rows,output,'v2_fast_3000')
    audit=output/'audit'
    for name in ('checkpoint_metrics.csv','peak_events.csv','replay_lock.json'):
        shutil.copy2(snapshots/name,audit/f'milestone_{name}')
    for name in ('zero_action_parity.csv','protocol.json','finished.json'):
        shutil.copy2(source/name,audit/name)
    shutil.copytree(source/'diagnostics',audit/'diagnostics')

    ranks=read_rows(output/'algorithm_ranking_by_case.csv')
    metrics=read_rows(output/'metrics.csv')
    lookup={(row['scenario_id'],row['controller']):row for row in metrics}
    ids=sorted({k[0] for k in lookup},key=lambda k:(float(lookup[k,'neutral_mpc']['speed_kmh']),
                                                    -float(lookup[k,'neutral_mpc']['road_mu'])))
    cases=[]
    for case in ids:
        neutral=lookup[case,'neutral_mpc']
        subset={r['metric']:r for r in ranks if r['scenario_id']==case}
        if not set((*PRIMARY,*SECONDARY))<=set(subset):
            raise ValueError(f'Incomplete nine-metric case ranking: {case}')
        item=dict(scenario_id=case,speed_kmh=neutral['speed_kmh'],road_mu=neutral['road_mu'])
        for k,keys in (('primary',PRIMARY),('rmse',SECONDARY),('all',PRIMARY+SECONDARY)):
            part=[subset[key] for key in keys]
            item[k+'_strict']=sum(r['hypothesis_supported']=='True' for r in part)
            item[k+'_margin2']=sum(r['meets_both_margins']=='True' for r in part)
            item[k+'_tqc_first']=sum(r['tqc_first']=='True' for r in part)
            item[k+'_td3_beats_ddpg']=sum(float(r['td3'])<float(r['ddpg']) for r in part)
        for algo in ALGORITHMS:
            learned=lookup[case,algo]
            relative={key:float(learned[key])/float(neutral[key]) for key in (*PRIMARY,*SECONDARY)}
            physical_safe=learned['legal']=='True'
            item[algo+'_safe']=physical_safe
            item[algo+'_worst_primary_ratio']=max(relative[k] for k in PRIMARY)
            item[algo+'_both_wave_primary']=physical_safe and all(relative[k]<1 for k in ('peak1','mae1','peak2','mae2'))
            item[algo+'_both_wave_all']=physical_safe and all(relative[k]<1 for k in ('peak1','mae1','rmse1','peak2','mae2','rmse2'))
            item[algo+'_heading_rmse_deg']=float(learned['rmse_heading_deg'])
            item[algo+'_steering_rate_rms_degps']=float(learned['steering_rate_rms_degps'])
        cases.append(item)
    write_rows(output/'case_ranking_summary.csv',cases)
    totals={k:sum(row[k] for row in cases) for k in cases[0] if k.startswith(('primary_','rmse_','all_'))}
    totals.update(primary_count=36,rmse_count=18,all_count=54)

    rate_rows=[]
    chosen={}
    for row in rows:
        key=row['algorithm'],int(row['completed_at_checkpoint'])
        prior=chosen.setdefault(key,row)
        if row['model_sha256']!=prior['model_sha256']:
            raise ValueError('A single milestone must share one policy across all cases')
    for (algo,episode),row in sorted(chosen.items()):
        if sha(row['model'])!=row['model_sha256']:
            raise ValueError('Snapshot bytes changed before reading optimizer rates')
        model=ALGORITHMS[algo].load(row['model'],device='cpu')
        optimizer=getattr(model,'ent_coef_optimizer',None)
        rate_rows.append(dict(algorithm=algo,episode=episode,decision=int(row['decision']),updates=model._n_updates,
            actor_lr=model.actor.optimizer.param_groups[0]['lr'],critic_lr=model.critic.optimizer.param_groups[0]['lr'],
            entropy_lr=optimizer.param_groups[0]['lr'] if optimizer is not None else None))
    if len(rate_rows)!=len(ALGORITHMS)*len(MILESTONES):
        raise ValueError('Expected each reported optimizer milestone')
    write_rows(output/'optimizer_milestones.csv',rate_rows)
    fig,axes=plt.subplots(1,2,figsize=(8.5,3))
    for ax,key,title in zip(axes,('actor_lr','critic_lr'),('Actor learning rate','Critic learning rate'),strict=True):
        for name in ALGORITHMS:
            arm=[r for r in rate_rows if r['algorithm']==name]
            demo_line(ax,name,[r['episode'] for r in arm],[r[key] for r in arm])
        ax.set(xlabel='Episode',title=title)
        ax.ticklabel_format(style='sci',axis='y',scilimits=(0,0))
        ax.grid(alpha=.2)
    axes[0].legend()
    finish(fig,output/'figures'/'optimizer_milestones')

    isolated=source/'isolated_cases'
    isolated_link=''
    if (isolated/'finished.json').is_file():
        seal=read_json(isolated/'finished.json')
        protocol=read_json(isolated/'protocol.json')
        comparison=isolated/'comparison.csv'
        if (sha(isolated/'protocol.json')!=seal['protocol_sha256'] or sha(comparison)!=seal['comparison_sha256'] or
                protocol['shared_finish_sha256']!=sha(source/'finished.json') or protocol['allowed_for_shared_selection']):
            raise ValueError('Isolated-case evidence differs from the standard study or its lock')
        for item in read_rows(comparison):
            if sha(item['trace'])!=item['trace_sha256'] or sha(Path(item['trace']).with_name('report.html'))!=item['cpp_report_sha256']:
                raise ValueError('Isolated-case native replay changed')
        folder=audit/'isolated_cases'
        folder.mkdir()
        for name in ('comparison.csv','protocol.json','finished.json'):
            shutil.copy2(isolated/name,folder/name)
        isolated_link='<p><a href="audit/isolated_cases/comparison.csv">两困难工况的单工况诊断</a>。该对照单独报告曝光量、总预算和闭环指标。</p>'

    metadata=read_json(output/'summary.json')
    metadata.update(ranking_diagnostics=totals,case_ranking_summary=cases,
        milestones=list(MILESTONES),development_validation='not evaluated by this training-diagnostic report',
        selected_stage='one final per algorithm')
    write_json(output/'summary.json',metadata)
    table=''.join(f'<tr><td>{r["speed_kmh"]}</td><td>{r["road_mu"]}</td><td>{r["primary_strict"]}/6</td>'
        f'<td>{r["rmse_strict"]}/3</td><td>{r["all_margin2"]}/9</td><td>{r["all_tqc_first"]}/9</td>'
        f'<td>{r["all_td3_beats_ddpg"]}/9</td></tr>' for r in cases)
    body=f'''<section><h1>六工况 v2 快速执行与算法收敛</h1>
<p>主图使用标准 v2、1.30 权重倍率下各算法锁定的 3,000 回合 final。六工况均参与训练。开发验证和 best 结论需要另行冻结工况与评价。</p>
<p>严格排序在主要 Peak/MAE 上为 {totals["primary_strict"]}/36，在 RMSE 上为 {totals["rmse_strict"]}/18。全部 54 项中有 {totals["all_margin2"]} 项的相邻差均达到 2%。</p>
<p><a href="case_ranking_summary.csv">逐工况排序和双段改善</a> · <a href="checkpoint_convergence.csv">实际收敛数据</a> · <a href="optimizer_milestones.csv">优化器实测学习率</a> · <a href="audit/diagnostics/critic_values.csv">Critic 与 TQC 分位数诊断</a> · <a href="audit/zero_action_parity.csv">零动作一致性</a></p>
<div class="table"><table><thead><tr><th>km/h</th><th>μ</th><th>Peak/MAE 严格</th><th>RMSE 严格</th><th>2% 差</th><th>TQC 第一</th><th>TD3 优于 DDPG</th></tr></thead><tbody>{table}</tbody></table></div>
{isolated_link}
<figure><img src="figures/convergence_v2_fast_3000.png" alt="Real CarSim control accuracy over training episodes"></figure>
<figure><img src="figures/optimizer_milestones.png" alt="Optimizer step sizes saved in checkpoints"></figure></section>'''
    index=output/'index.html'
    original=index.read_text(encoding='utf-8')
    begin=original.index('<h1>')
    index.write_text(original[:begin]+body+original[begin:],encoding='utf-8')
    return index


def main():
    parser = argparse.ArgumentParser(description="Rebuild training and comparison charts")
    parser.add_argument("evaluation_dir", type=Path, nargs="?")
    parser.add_argument("--runs", nargs="+", type=Path, help="Completed online runs; offline all-validation overview")
    parser.add_argument('--weak-demo',type=Path,metavar='EXPERIMENT')
    parser.add_argument('--replay',type=Path,help='Saved weak-demo replay directory')
    parser.add_argument('--baseline-replay',type=Path,help='Historical 100-episode weak-demo replay, defaults to the experiment replay')
    parser.add_argument('--history-300',type=Path,help='Frozen three-weight 300-episode replay for the four-action report')
    parser.add_argument('--neutral',type=Path,help='Accepted fixed-MPC tuning directory for the five-controller report')
    parser.add_argument('--wave-extension',type=Path,help='Frozen additional CarSim wave diagnostic replays')
    parser.add_argument('--all6-lock',type=Path,help='Render the completed six-case shared-policy study')
    parser.add_argument('--all6-calibration',type=Path,help='Render the independent fixed-baseline stage audit')
    parser.add_argument('--fast-adaptation',type=Path,help='Render the frozen rate and single-factor pilot artifacts')
    parser.add_argument('--phase-study',type=Path,help='Render the sealed phase-aware environment experiment')
    parser.add_argument('--targeted-study',type=Path,help='Render only the retained targeted tracking policy')
    parser.add_argument('--convergence-study',type=Path,help='Render the sealed standard v2 3000-episode study')
    parser.add_argument('--strong-tuning',type=Path,help='Frozen scenario Strong MPC search and audit; append to the wave report or render alone')
    parser.add_argument("--dataset-manifest", type=Path, default=Path("datasets/carsim/manifests/dataset_v1.json"))
    parser.add_argument('--locked-validation',action='store_true',help='Plot existing evaluate_dual output, with frozen historical 70 km/h metrics')
    parser.add_argument('--reference-models',type=Path)
    parser.add_argument('--reference-baselines',type=Path)
    parser.add_argument('--out',type=Path,help='New figure directory for locked validation')
    parser.add_argument('--case',type=int,default=0)
    args = parser.parse_args()
    if args.convergence_study:
        if not args.out:
            parser.error('--convergence-study requires --out')
        print(render_algorithm_convergence(args.convergence_study,args.out))
        return
    if args.targeted_study:
        if not args.out:
            parser.error('--targeted-study requires --out')
        print(render_targeted_study(args.targeted_study,args.out))
        return
    elif args.phase_study:
        if not args.out:
            parser.error('--phase-study requires --out')
        print(render_phase_study(args.phase_study,args.out))
        return
    if args.fast_adaptation:
        if not args.out:
            parser.error('--fast-adaptation requires --out')
        print(render_fast_adaptation(args.fast_adaptation,args.out))
        return
    if args.all6_calibration:
        from baseline_calibration import render_calibration

        if not args.out:
            parser.error('--all6-calibration requires --out')
        print(render_calibration(args.all6_calibration,args.out))
        return
    if args.all6_lock:
        if not args.replay or not args.out:
            parser.error('--all6-lock requires --replay and --out')
        print(render_all6(args.all6_lock,args.replay,args.out))
        return
    if args.weak_demo:
        if not (args.replay and args.runs and args.out):
            parser.error('--weak-demo requires --replay, --runs, and --out')
        print(render_weak_demo(args.weak_demo,args.replay,args.runs,args.out,
                               baseline_replay=args.baseline_replay,history_300=args.history_300,neutral=args.neutral,
                               strong_tuning=args.strong_tuning,wave_extension=args.wave_extension))
        return
    if args.strong_tuning:
        if not args.out: parser.error('--strong-tuning requires a new --out directory')
        print(render_strong_appendix(args.strong_tuning,args.out))
        return
    if args.runs:
        if not args.out: parser.error("--runs requires a new --out directory")
        from dataset_manager import write_summary
        write_summary(args.dataset_manifest,args.out,args.runs)
        print(build_overview(args.out,args.runs,args.dataset_manifest));return
    if args.evaluation_dir is None: parser.error("Provide an evaluation directory or --runs")
    output = args.evaluation_dir.resolve()
    if args.locked_validation:
        if not all((args.reference_models,args.reference_baselines,args.out)):
            parser.error('Locked validation needs --reference-models, --reference-baselines and --out')
        print(render_locked_validation(output,args.reference_models,args.reference_baselines,args.out,args.case));return
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as file:
        results = list(csv.DictReader(file))
    if not results:
        parser.error("metrics.csv is empty")
    for row in results:
        row["seed"] = int(row["seed"])
        for key in ("distance_m", "mae_y_m", "rmse_y_m", "peak_y_m", "rmse_heading_deg", "return_"):
            if row.get(key):
                row[key] = float(row[key])
    baseline_labels=("fixed_mpc", "neutral_mpc", "original_mpc", "strong_mpc")
    algorithm = next((row["controller"] for row in results
                     if row["controller"] not in baseline_labels),None)
    traces = {}
    for row in results:
        label = row["controller"]
        folder = output / f"seed_{row['seed']}_{label}"
        if row.get('trace') and Path(row['trace']).is_file():
            trace=Path(row['trace'])
        elif label in baseline_labels and list(folder.glob('*/simulation.csv')):
            trace, = folder.glob("*/simulation.csv")
        else:
            trace = folder / "episode_000001" / "bridge_trace.csv"
        traces[(row["seed"], label)] = trace
    if algorithm is None:
        from paper_style import configure, finish
        configure()
        fig,axes=plt.subplots(2,1,figsize=(7,6))
        for i,((seed,label),path) in enumerate(traces.items()):
            data=control_trace(path)
            for ax,key,factor in zip(axes,('ey_m','epsi_rad'),(1,180/np.pi)):
                ax.plot(data['x_m'],data[key]*factor,ls=['-','--','-.',':'][i%4],color='black',label=f'{label} seed{seed}')
        for ax,title in zip(axes,('Lateral error (m)','Body heading error (deg)')):
            ax.set(xlabel='X (m)',ylabel=title);ax.legend();ax.grid(alpha=.2)
        finish(fig,output/'fixed_comparison')
        (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Fixed MPC comparison</title><h1>Fixed MPC comparison</h1><p>Saved control-state samples; no training or parameter optimization.</p><a href="metrics.csv">Source metrics</a><img style="max-width:100%" src="fixed_comparison.png">',encoding='utf-8')
        print(output/'index.html');return
    render_report(output, algorithm, results, traces)
    print(output / "training_and_control_report.html")



def summarize(rows):
    output=[]
    for kind in ('best','final'):
        group=[r for r in rows if r['kind']==kind and 'rmse_y_m' in r]
        total=sum(r['kind']==kind for r in rows)
        result=dict(kind=kind,n=len(group),n_total=total,strong_dual_fraction=sum(r['strong_dual'] for r in group)/total,
            static_dual_fraction=sum(r['static_dual'] for r in group)/total,
            failure_fraction=float(np.mean([not r['legal'] for r in rows if r['kind']==kind])))
        for key in ('rmse_y_m','rmse_heading_deg','strong_iy','strong_ih','static_iy','static_ih'):
            values=[r[key] for r in group];result[key+'_mean']=float(np.mean(values));result[key+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else 0.
        output.append(result)
    return output


if __name__ == "__main__":
    main()
