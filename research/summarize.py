"""Aggregate comparable final evaluations; never select a winning configuration."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from .config import ROOT, MODES, digest, sha256, protocol


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def comparison_key(config, cross_variant=False):
    value = {k: v for k, v in config.items() if k not in ('seed', 'config_sha256')}
    if cross_variant:
        value.pop('mode')
        value.pop('variant')
    return digest(value)


def collect(root):
    rows, configs, traces, group_keys, seen = [], {}, [], {}, set()
    for path in sorted(root.rglob('test_metrics.json')):
        source = path.parent
        pointer = source / 'backup_current.json'
        if pointer.is_file():
            name = json.loads(pointer.read_text(encoding='utf-8'))['current']
            base = (source / 'backup_generations').resolve()
            source = (base / name).resolve()
            if source.parent != base:
                raise ValueError('Unsafe backup generation')
        config = json.loads((path.parent / 'config.json').read_text(encoding='utf-8'))
        metrics = json.loads(path.read_text(encoding='utf-8'))
        if config.get('debug'):
            continue
        environment = json.loads((path.parent / 'environment.json').read_text(encoding='utf-8'))
        if config.get('environment_sha256') != digest(environment):
            raise ValueError('Environment hash mismatch: ' + str(path))
        mode, seed = config['mode'], config['seed']
        expected = protocol(mode, seed)
        if any(config.get(k) != expected[k] for k in expected):
            raise ValueError('Evaluation does not match the locked protocol: ' + str(path))
        check = {k: v for k, v in config.items() if k != 'config_sha256'}
        if digest(check) != config['config_sha256'] or metrics.get('config_sha256') != config['config_sha256']:
            raise ValueError('Config hash mismatch: ' + str(path))
        if (metrics.get('source_type') != 'measured' or metrics.get('debug') is not False or
                metrics.get('epoch') != 240 or metrics.get('n') != 10000 or
                metrics.get('mode') != mode or metrics.get('seed') != seed or
                metrics.get('protocol') != config['protocol']):
            raise ValueError('Incomplete/unrecognized evaluation: ' + str(path))
        if not 0 <= metrics['top1'] <= metrics['top5'] <= 100:
            raise ValueError('Invalid accuracy values')
        if sha256(source / 'latest.pt') != metrics['checkpoint_sha256']:
            raise ValueError('Evaluated checkpoint changed: ' + str(path))
        if (mode, seed) in seen:
            raise ValueError('Duplicate variant/seed; choose one fixed run collection')
        seen.add((mode, seed))
        key = comparison_key(config)
        if mode in group_keys and group_keys[mode] != key:
            raise ValueError('Different configurations within variant ' + mode)
        group_keys[mode] = key
        configs[(mode, seed)] = config
        rows.append(dict(metrics, run=str(path.parent)))
        history = [json.loads(x) for x in (source / 'epochs.jsonl').read_text(encoding='utf-8').splitlines() if x]
        if [r['epoch'] for r in history] != list(range(1, 241)) or any(r.get('debug') for r in history):
            raise ValueError('Expected exactly 240 non-debug epoch records')
        traces.extend(dict(r, mode=mode, seed=seed) for r in history)
    return rows, configs, traces


def summarize(root, destination):
    rows, configs, traces = collect(root)
    destination.mkdir(parents=True, exist_ok=False)
    fields = ['source_type', 'mode', 'seed', 'top1', 'top5', 'epoch', 'ce',
              'elapsed_train_seconds', 'peak_allocated_bytes', 'run', 'config_sha256', 'checkpoint_sha256']
    write_csv(destination / 'measured_runs.csv', rows, fields)
    groups = []
    for mode in MODES:
        part = [r for r in rows if r['mode'] == mode]
        if not part:
            continue
        row = dict(mode=mode, n=len(part), seeds=','.join(str(r['seed']) for r in part), source_type='measured')
        for key in ('top1', 'top5', 'elapsed_train_seconds', 'peak_allocated_bytes'):
            values = [r[key] for r in part]
            row[key + '_mean'] = statistics.mean(values)
            row[key + '_sample_sd'] = statistics.stdev(values) if len(values) > 1 else None
        groups.append(row)
    group_fields = ['source_type', 'mode', 'n', 'seeds'] + [k + s for k in ('top1', 'top5', 'elapsed_train_seconds', 'peak_allocated_bytes') for s in ('_mean', '_sample_sd')]
    write_csv(destination / 'variant_summary.csv', groups, group_fields)
    by_key = {(r['mode'], r['seed']): r for r in rows}
    required_modes = ('dot_fixed', 'adaptive', 'neutral_fixed', 'warmup_neutral')
    missing = [dict(mode=mode, seed=seed) for mode in required_modes for seed in (42,43,44)
               if (mode, seed) not in by_key]
    (destination / 'matrix_status.json').write_text(json.dumps(dict(
        protocol='cifar100_final240_audit_v3', expected_runs=12,
        complete=not missing, missing=missing,
        note='Incomplete groups are exploratory; no automatic significance claim.'), indent=2), encoding='utf-8')
    paired = []
    for other in ('dot_fixed', 'neutral_fixed', 'warmup_neutral', 'schedule', 'adaptive_no_score_smoothing'):
        for seed in (42, 43, 44):
            a, b = by_key.get(('adaptive', seed)), by_key.get((other, seed))
            if a and b:
                if comparison_key(configs[('adaptive', seed)], True) != comparison_key(configs[(other, seed)], True):
                    raise ValueError('Cross-variant configurations differ beyond declared variant')
                paired.append(dict(comparison='adaptive minus ' + other, seed=seed,
                                   top1_difference_pp=a['top1'] - b['top1'], top5_difference_pp=a['top5'] - b['top5']))
    write_csv(destination / 'paired_seed_differences.csv', paired,
              ['comparison', 'seed', 'top1_difference_pp', 'top5_difference_pp'])
    paired_stats = []
    for comparison in sorted({r['comparison'] for r in paired}):
        part = [r for r in paired if r['comparison'] == comparison]
        result = dict(comparison=comparison, n=len(part))
        for metric in ('top1', 'top5'):
            values = [r[metric + '_difference_pp'] for r in part]
            result[metric + '_mean_difference_pp'] = statistics.mean(values)
            result[metric + '_sample_sd_pp'] = statistics.stdev(values) if len(values) > 1 else None
        paired_stats.append(result)
    write_csv(destination / 'paired_summary.csv', paired_stats,
              ['comparison', 'n', 'top1_mean_difference_pp', 'top1_sample_sd_pp', 'top5_mean_difference_pp', 'top5_sample_sd_pp'])
    with (ROOT / 'reported_baselines.csv').open(encoding='utf-8', newline='') as f:
        reported = list(csv.DictReader(f))
    differences = [dict(mode=g['mode'], reported_method=r['Method'], label='difference vs reported value',
                        top1_difference_pp=g['top1_mean'] - float(r['Top1']),
                        top5_difference_pp=g['top5_mean'] - float(r['Top5'])) for g in groups for r in reported]
    write_csv(destination / 'differences_vs_reported.csv', differences,
              ['mode', 'reported_method', 'label', 'top1_difference_pp', 'top5_difference_pp'])
    write_csv(destination / 'training_curves.csv', traces,
              ['mode', 'seed', 'epoch', 'ce', 'crd', 'cosine', 'stability', 'delta', 'mu_ce', 'mu_crd', 'train_accuracy', 'train_seconds', 'peak_allocated_bytes'])
    if rows:
        plot(rows, traces, destination)
    message = ('No measured final evaluations. CSV headers only; no inferred accuracy.' if not rows else
               'Final-epoch evaluations only. SD is sample SD; missing SD means n=1. No paper inferential test.')
    (destination / 'README.txt').write_text(message, encoding='utf-8')
    print(message)
    for row in groups:
        print(json.dumps(row, allow_nan=False))


def plot(rows, traces, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, keys in [('loss', ('ce', 'crd')), ('delta_stability', ('delta', 'stability')), ('train_accuracy', ('train_accuracy',))]:
        fig, axes = plt.subplots(len(keys), 1, figsize=(10, 4 * len(keys)), squeeze=False)
        for ax, key in zip(axes.flat, keys):
            for mode, seed in sorted({(r['mode'], r['seed']) for r in rows}):
                part = [r for r in traces if r['mode'] == mode and r['seed'] == seed and r.get(key) is not None]
                if part:
                    ax.plot([r['epoch'] for r in part], [r[key] for r in part], label=f'{mode} s{seed}')
            ax.set(xlabel='Epoch', ylabel=key)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(destination / (name + '.png'), dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ('top1', 'top5')):
        for mode in MODES:
            part = [r for r in rows if r['mode'] == mode]
            if part:
                ax.plot([r['seed'] for r in part], [r[key] for r in part], 'o-', label=mode)
        ax.set(xlabel='Seed', ylabel=key + ' (%)', xticks=[42, 43, 44])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(destination / 'final_accuracy_by_seed.png', dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path, required=True, help='New report directory; refuses overwrite')
    a = p.parse_args()
    if not a.root.is_dir():
        p.error('Run root does not exist')
    summarize(a.root, a.output)


if __name__ == '__main__':
    main()
