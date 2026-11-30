"""Verify metadata-only exports and recompute paired results without torch or weights."""
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    runs = {}
    for seed in (42, 43, 44):
        for k in (16384, 4096):
            folder = root / f'D_K{k}_s{seed}'
            variant = folder / f'D_K{k}'
            meta, config, manifest, metrics = (
                read(folder / 'run.json'), read(variant / 'config.json'),
                read(variant / 'manifest.json'), read(variant / 'test_metrics.json'))
            history = [json.loads(line) for line in (variant / 'epochs.jsonl').read_text().splitlines() if line.strip()]
            label = f'K{k} seed{seed}'
            require(not meta['debug'] and not config['debug'] and not metrics['debug'], label + ': debug output')
            require(meta['spec']['seed'] == metrics['seed'] == seed, label + ': seed mismatch')
            require(config['variant']['K'] == k, label + ': K mismatch')
            require(config['config_sha256'] == digest({a: b for a, b in config.items() if a != 'config_sha256'})
                    == manifest['config_sha256'] == metrics['config_sha256'], label + ': config digest')
            for name in ('config.json', 'epochs.jsonl'):
                require(hashlib.sha256((variant / name).read_bytes()).hexdigest() == manifest['files'][name], label + ': file hash')
            require(metrics['checkpoint_sha256'] == manifest['files']['latest.pt'], label + ': checkpoint reference')
            require(metrics['epoch'] == manifest['epoch'] == 240 and metrics['n'] == 10000, label + ': evaluation scope')
            require([x['epoch'] for x in history] == list(range(1, 241)), label + ': incomplete history')
            split = read(folder / 'split.json')
            require(split == dict(train_ids=list(range(50000)), validation_ids=[]), label + ': split')
            require(digest(split) == meta['split_sha256'], label + ': split digest')
            for row in history:
                expected_lr = .05 * .1 ** sum(row['epoch'] > stage for stage in (150, 180, 210))
                require(math.isclose(row['lr'], expected_lr) and row['n'] == 50000 and row['steps'] == 782
                        and row['validation'] is None, label + ': epoch protocol')
                require(all(math.isfinite(row[key]) for key in ('ce', 'crd', 'train_accuracy', 'train_seconds', 'peak_allocated_bytes')),
                        label + ': non-finite metric')
            runs[k, seed] = dict(meta=meta, config=config, history=history, metrics=metrics)
    reference = runs[16384, 42]['meta']
    for run in runs.values():
        require(all(run['meta'][key] == reference[key] for key in ('identity', 'environment', 'split_sha256')), 'Cohort mismatch')
    pairs = []
    for seed in (42, 43, 44):
        a, b = runs[16384, seed], runs[4096, seed]
        require(a['config']['initial_state_sha256'] == b['config']['initial_state_sha256'], 'Initialization mismatch')
        require([r['positive_order_sha256'] for r in a['history']] == [r['positive_order_sha256'] for r in b['history']], 'Order mismatch')
        recipes = [dict(r['meta']['spec']) for r in (a, b)]
        for recipe in recipes:
            recipe.pop('variants')
        require(recipes[0] == recipes[1], 'Paired recipe mismatch')
        delta = b['metrics']['top1'] - a['metrics']['top1']
        reduction = 1 - statistics.mean(r['peak_allocated_bytes'] for r in b['history'][-5:]) / statistics.mean(r['peak_allocated_bytes'] for r in a['history'][-5:])
        time_reduction = 1 - sum(r['train_seconds'] for r in b['history']) / sum(r['train_seconds'] for r in a['history'])
        pairs.append(dict(seed=seed, delta_top1_pp=delta, allocated_reduction_fraction=reduction,
                          train_time_reduction_fraction=time_reduction, quality_screen_pass=delta >= -.5, memory_gate_pass=reduction >= .5))
    aggregate = {str(k): dict(top1_mean=statistics.mean(runs[k, s]['metrics']['top1'] for s in (42, 43, 44)),
                             top1_sample_sd=statistics.stdev(runs[k, s]['metrics']['top1'] for s in (42, 43, 44))) for k in (16384, 4096)}
    return dict(scope='Metadata verification only; checkpoint tensors absent', pairs=pairs, aggregate=aggregate)


if __name__ == '__main__':
    print(json.dumps(verify(ROOT / 'results/t4_three_seed'), indent=2))
