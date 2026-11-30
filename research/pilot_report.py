"""Test-free pilot diagnostics and separate per-variant compute budgets."""
import argparse
import csv
import json
import statistics
from pathlib import Path
from .config import digest


def load_lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x] if path.exists() else []


def budget(times, io=None, counts=None):
    counts = counts or {'adaptive': 3, 'dot_fixed': 3}
    missing = [mode for mode, n in counts.items() if n and times.get(mode) is None]
    if missing:
        return dict(status='insufficient_data', missing=missing, train_hours=None, measured_io_hours=None, with_buffer_hours=None)
    hours = 240 * sum(n * times[mode] for mode, n in counts.items()) / 3600
    io = io or {}
    io_hours = (240 * sum(n * io[mode] for mode, n in counts.items()) / 3600
                if all(io.get(mode) is not None for mode in counts) else None)
    return dict(status='ok' if io_hours is not None else 'insufficient_io_data', train_hours=hours,
                measured_io_hours=io_hours, with_buffer_hours=(hours + (io_hours or 0)) * 1.3)


def read_run(run):
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    if config.get('debug'):
        raise ValueError('Synthetic debug cannot estimate real GPU budget: ' + str(run))
    if digest({k:v for k,v in config.items() if k != 'config_sha256'}) != config['config_sha256']:
        raise ValueError('Config hash mismatch')
    env = json.loads((run / 'environment.json').read_text(encoding='utf-8'))
    if digest(env) != config['environment_sha256']:
        raise ValueError('Environment hash mismatch')
    rows = load_lines(run / 'epochs.jsonl')
    if any(r.get('debug') for r in rows) or [r['epoch'] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError('Invalid epoch history')
    stable = [r['train_seconds'] for r in rows if r['epoch'] > 1]
    seconds = statistics.median(stable) if stable else None
    def pooled_fraction(key, count_key):
        samples = [(r.get('diagnostics', {}).get(key), r.get('diagnostics', {}).get(count_key)) for r in rows]
        valid = [(value, s['count']) for value, s in samples if value is not None and s and s['count']]
        return sum(v*n for v,n in valid)/sum(n for _,n in valid) if valid else None
    delta_values = [(r.get('diagnostics', {}).get('delta')) for r in rows]
    delta_values = [v for v in delta_values if v and v['count']]
    delta = sum(v['mean']*v['count'] for v in delta_values)/sum(v['count'] for v in delta_values) if delta_values else None
    io = [json.loads(p.read_text())['checkpoint_and_log_io_seconds'] for p in run.glob('io_epoch_*.json')]
    sessions = load_lines(run / 'sessions.jsonl')
    result = dict(variant=config['mode'], seed=config['seed'], completed_epochs=len(rows),
        status='ok' if stable else 'insufficient_data', seconds_per_epoch=seconds,
        peak_allocated_vram=max((r['peak_allocated_bytes'] for r in rows), default=None),
        cosine_negative_fraction=pooled_fraction('cosine_negative_fraction','cosine'), delta_mean=delta,
        delta_small_fraction=pooled_fraction('delta_small_fraction','delta'),
        resume_status='recorded_resume' if any(s.get('resume') for s in sessions) else 'not_observed',
        checkpoint_io_seconds=statistics.median(io) if io else None,
        end_to_end_invocation_seconds=sum(s['invocation_seconds'] for s in sessions) if sessions else None)
    return result, config, load_lines(run / 'trace.jsonl'), rows


def plots(trace, rows, output, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, keys, zoom in [('cosine_score', ('cosine','stability'), False),
        ('delta_momenta', ('delta','mu_ce','mu_crd'), False), ('warmup_80_120',('cosine','stability','delta','mu_ce','mu_crd'),True)]:
        fig, ax = plt.subplots(figsize=(10,4))
        for key in keys:
            part = [r for r in trace if r.get(key) is not None and (not zoom or 80 <= r['step'] <= 120)]
            if part:
                ax.plot([r['step'] for r in part], [r[key] for r in part], label=key)
        ax.set(xlabel='Global step', title=label + ' ' + name)
        if ax.lines: ax.legend()
        else: ax.text(.1,.5,'insufficient_data',transform=ax.transAxes)
        fig.tight_layout(); fig.savefig(output / f'{label}_{name}.png'); plt.close(fig)
    fig, ax = plt.subplots()
    for key in ('ce','crd'):
        if rows: ax.plot([r['epoch'] for r in rows], [r[key] for r in rows],label=key)
    ax.set(xlabel='Epoch', ylabel='Weighted train loss')
    if rows: ax.legend()
    fig.tight_layout(); fig.savefig(output / f'{label}_loss.png'); plt.close(fig)
    fig, ax = plt.subplots()
    if trace: ax.hist([r['delta'] for r in trace], bins=30)
    ax.set(title='Sampled trace delta distribution (not all steps)',xlabel='Delta')
    fig.tight_layout(); fig.savefig(output / f'{label}_delta_distribution.png'); plt.close(fig)


def report(runs, output, available_hours=None, vram_bytes=None):
    data = [read_run(p) for p in runs]
    identities = []
    for _, config, _, _ in data:
        identities.append(digest({k:v for k,v in config.items() if k not in ('variant','mode','seed','config_sha256')}))
    if len(set(identities)) > 1:
        raise ValueError('Pilot common config/teacher/code/GPU/environment not compatible')
    if len({(r['variant'],r['seed']) for r,_,_,_ in data}) != len(data):
        raise ValueError('Duplicate variant/seed pilot')
    output.mkdir(parents=True, exist_ok=False)
    fields = ['variant','seed','completed_epochs','status','seconds_per_epoch','peak_allocated_vram',
        'cosine_negative_fraction','delta_mean','delta_small_fraction','resume_status','checkpoint_io_seconds','end_to_end_invocation_seconds']
    with (output/'pilot_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r,_,_,_ in data)
    times, ios = {}, {}
    for mode in ('adaptive','dot_fixed','schedule'):
        for destination,key in ((times,'seconds_per_epoch'),(ios,'checkpoint_io_seconds')):
            values=[r[key] for r,_,_,_ in data if r['variant']==mode and r[key] is not None]
            destination[mode]=statistics.median(values) if values else None
    budgets={'6_AD':budget(times,ios), '9_ADB':budget(times,ios,{'adaptive':3,'dot_fixed':3,'schedule':3})}
    warnings=[]
    for row,config,trace,epochs in data:
        label=f"{row['variant']}_s{row['seed']}"
        plots(trace,epochs,output,label)
        if config['variant']['feedback'] and row['delta_small_fraction'] is not None and row['delta_small_fraction'] >= .9:
            warnings.append(label+': >=90% steps delta<=.005 (heuristic only)')
        boundary={r['step']:r['delta'] for r in trace}
        if 100 in boundary and 101 in boundary and abs(boundary[101]-boundary[100])>=.025:
            warnings.append(label+': |delta101-delta100|>=.025 at warmup boundary (heuristic only)')
        if any(not __import__('math').isfinite(r[k]) for r in trace for k in ('ce','crd','delta')):
            warnings.append(label+': NaN/Inf in scalar trace')
        if vram_bytes is not None and row['peak_allocated_vram'] is not None and row['peak_allocated_vram']>vram_bytes:
            warnings.append(label+': observed allocated VRAM exceeds stated budget')
    if available_hours is not None:
        for key,b in budgets.items():
            if b['with_buffer_hours'] is not None and b['with_buffer_hours']>available_hours:
                warnings.append(key+': estimated time exceeds stated available GPU hours')
    (output/'budget.json').write_text(json.dumps(budgets,indent=2,allow_nan=False))
    text='# Pilot report — no test evaluation\n\n'+json.dumps(budgets,indent=2)+'\n\n'
    text+='Train time includes data/forward/backward/controller/diagnostics/synchronization; checkpoint I/O is separate. Invocation wall time includes setup and I/O; never add it again to compute+I/O. Add unmeasured downloads/final evaluation separately. 30% buffer applied once. Missing values are insufficient_data, not zero.\n\n'
    text+='Diagnostics/trace overhead is included in train time; incremental overhead has NOT been isolated/measured on GPU. Delta histogram uses sampled trace; epoch fractions use ALL steps. Heuristics do not establish accuracy success/failure. No accuracy inferred from train loss. Resume status records a successful resumed invocation, not cross-GPU bitwise proof.\n\n'
    text+='\n'.join(warnings) if warnings else 'No diagnostic heuristic warning from available data; this is not an accuracy conclusion.'
    (output/'pilot_report.md').write_text(text,encoding='utf-8')
    print(output/'pilot_report.md')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--available-hours',type=float)
    p.add_argument('--vram-gib',type=float)
    a=p.parse_args()
    report(a.runs,a.output,a.available_hours,None if a.vram_gib is None else a.vram_gib*1024**3)


if __name__=='__main__': main()
