"""Publish verified CarSim report files and selected control-rate evidence."""
import argparse
import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit


ALGORITHMS = ('ddpg', 'td3', 'tqc')
PUBLIC_SUFFIXES = {'.html', '.csv', '.json', '.png', '.svg', '.md'}
PRIVATE_DIRS = {'carsim_native', 'checkpoints', 'solver_train', 'tensorboard'}
PRIVATE_FILES = {'simulation.csv', 'bridge_trace.csv', 'effective_config.ini', 'tire_data.csv'}
CONTROL_FIELDS = (
    'step', 'time_s', 'x_m', 'y_m', 'ey_m', 'epsi_rad', 'steer_rad', 'actual_steer_rad',
    'np', 'target_np', 'action_np_normalized', 'q_y', 'target_q_y', 'q_psi', 'target_q_psi',
    'r_delta', 'target_r_delta', 'body_ay_mps2', 'measured_beta_rad', 'qp_failed',
)
REFERENCE_FIELDS = ('time_s', 'X_carsim_m', 'Y_ref_from_carsim_table_m', 'psi_ref_deg',
                    'qp_iterations', 'qp_solve_ms', 'is_command')
LOCAL = re.compile(r'(?i)(?:file:/+)?\b[a-z]:[/\\]+[^"<>\r\n,;|]*')


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def archived_sha(path):
    payload = path.read_bytes()
    if path.suffix in PUBLIC_SUFFIXES - {'.png'}:
        payload = payload.replace(b'\r\n', b'\n')
    return sha256(payload).hexdigest()


def clean_text(text):
    return LOCAL.sub('[local artifact]', text)


def public_index(path, text):
    def image_link(match):
        image = match[1] + '.png'
        if (path.parent / image).is_file():
            return f'href="{image}"'
        return match[0]

    text = re.sub(r'href="([^"]+)\.pdf"', image_link, text)
    return re.sub(r'<a\b[^>]*href="(?:carsim_native/[^"]*|effective_config\.ini|simulation\.csv|summary\.txt|tire_data\.csv)"[^>]*>(.*?)</a>',
                  r'\1', text, flags=re.DOTALL)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        self.targets.extend(value for key, value in attrs if key in ('href', 'src') and value)


def verify_links(root):
    root = root.resolve(strict=True)
    for path in root.rglob('*.html'):
        if path.name == 'README.html':
            continue
        links = Links()
        links.feed(path.read_text(encoding='utf-8-sig'))
        for value in links.targets:
            url = urlsplit(value)
            if url.scheme in ('http', 'https', 'data', 'mailto') or not url.path:
                continue
            target = (path.parent / unquote(url.path)).resolve()
            if url.scheme or not target.is_relative_to(root) or not target.exists():
                raise ValueError(f'Broken local link in {path.relative_to(root)}: {value}')


def write_table(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', encoding='utf-8', newline='') as fp:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(fp, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def export_columns(path, target, columns):
    rows = table(path)
    required = set(columns)
    if not rows or not required <= rows[0].keys():
        raise ValueError(f'Missing control data in {path}')
    write_table(target, [{k: row[k] for k in columns} for row in rows])


def copy_report(source, target):
    for path in source.rglob('*'):
        rel = path.relative_to(source)
        if (not path.is_file() or path.suffix.lower() not in PUBLIC_SUFFIXES or
                set(rel.parts) & PRIVATE_DIRS or path.name in PRIVATE_FILES):
            continue
        dst = target / rel
        if dst.exists():
            if path.suffix in ('.png', '.svg') and file_sha(path) != file_sha(dst):
                raise ValueError(f'Published figure differs from source: {rel}')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in ('.png', '.svg'):
            shutil.copyfile(path, dst)
            if file_sha(path) != file_sha(dst):
                raise ValueError(f'Copy verification failed: {rel}')
        else:
            raw = path.read_text(encoding='utf-8-sig')
            cleaned = clean_text(raw)
            if path.suffix == '.html':
                cleaned = public_index(path, cleaned)
            if path.suffix == '.json':
                json.loads(cleaned)
            dst.write_text(cleaned, encoding='utf-8', newline='')


def publish(source, target, commit):
    selection = json.loads((source / 'model_selection.json').read_text(encoding='utf-8'))
    models = selection['models']
    replay = Path(models['ddpg']['path']).parent / 'replay'
    replay_metrics = replay / 'policy_replay_metrics.csv'
    lock_path = replay / 'replay_lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if file_sha(replay_metrics) != lock['policy_replay_metrics_sha256']:
        raise ValueError('Replay metrics differ from the replay lock')
    plotted = {(row['scenario_id'], row['controller']): row for row in table(source / 'metrics.csv')
               if row['controller'] in ALGORITHMS}
    confirmed = []
    for row in table(replay_metrics):
        key = row['scenario_id'], row['controller']
        model = models[key[1]]
        model_sha = model['final_sha256']
        if any(abs(float(row[k])-float(plotted[key][k])) > 1e-10 for k in ('peak_y_m','mae_y_m','rmse_y_m')):
            raise ValueError(f'Replay is not the source of the published metrics for {key}')
        if (row['model_sha256'] != model_sha or
                file_sha(Path(model['path']) / 'final_model.zip') != model_sha):
            raise ValueError(f'Model differs from the selected replay: {key}')
        trace = Path(row['trace'])
        if file_sha(trace) != row['trace_sha256']:
            raise ValueError(f'Trace differs from the locked replay: {key}')
        confirmed.append((key, trace, model_sha, row, plotted[key]))
    if len(confirmed) != 18 or {group[0] for group in confirmed} != set(plotted):
        raise ValueError('Expected 18 distinct selected policy replays')
    target.mkdir(parents=True, exist_ok=True)
    copy_report(source, target)
    evidence = target / 'control_samples'
    evidence.mkdir(exist_ok=True)
    rows = []
    for (case, algo), trace, model_sha, row, metrics in confirmed:
        name = f'{case}_{algo}'
        compact, ref = evidence / f'{name}.csv', evidence / f'{name}_reference.csv'
        simulation = trace.with_name('simulation.csv')
        export_columns(trace, compact, CONTROL_FIELDS)
        export_columns(simulation, ref, REFERENCE_FIELDS)
        rows.append(dict(scenario_id=case, speed_kmh=metrics['speed_kmh'], road_mu=metrics['road_mu'],
                         algorithm=algo, model_sha256=model_sha, raw_trace_sha256=file_sha(trace),
                         archived_trace=compact.relative_to(target).as_posix(), archived_trace_sha256=file_sha(compact),
                         raw_reference_sha256=file_sha(simulation),
                         archived_reference=ref.relative_to(target).as_posix(),
                         archived_reference_sha256=file_sha(ref)))
    write_table(target / 'control_samples.csv', rows)
    metadata = target / 'archive_source.json'
    original = json.loads(metadata.read_text(encoding='utf-8')) if metadata.exists() else {}
    with metadata.open('w', encoding='utf-8', newline='\n') as fp:
        json.dump(original | dict(source_git_commit=commit, source_report=original.get('source_report', source.name),
                       source_index_sha256=file_sha(source / 'index.html'),
                       training_study_sha256=lock['study_lock_sha256'],
                       replay_lock_sha256=file_sha(lock_path), main_figures=selection['method'],
                       selected_models={k: v['final_sha256'] for k,v in models.items()}),
                  fp, ensure_ascii=False, indent=2)
        fp.write('\n')
    seal(target)


def seal(target):
    target = target.resolve(strict=True)
    verify_links(target)
    checksum = target / 'SHA256SUMS'
    paths = [p for p in sorted(target.rglob('*')) if p.is_file() and p != checksum]
    checksum.write_text(''.join(f'{archived_sha(p)}  {p.relative_to(target).as_posix()}\n' for p in paths),
                        encoding='utf-8', newline='\n')
    for line in checksum.read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        if archived_sha(target / name) != expected:
            raise ValueError(f'Archive verification failed: {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    publish(args.source.resolve(strict=True), args.destination.resolve(), args.source_commit)
