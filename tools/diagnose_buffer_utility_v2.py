"""Bounded train-only mechanism diagnostic. Never a full-run/controller or test evaluator."""
import argparse
import copy
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'configs/signal_diagnostic_v2.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identity():
    from research.config import sha256, code_hash, upstream_identity
    files = ['configs/signal_diagnostic_v2.json', 'docs/SIGNAL_DIAGNOSTIC_V2_PROTOCOL.md',
             'tools/diagnose_buffer_utility_v2.py', 'tools/diagnose_gradient_signal.py',
             'tools/check_buffer_utility_cpu.py', 'research/config.py', 'tools/cloud_resume.py']
    return dict(files={p: sha256(ROOT / p) for p in files}, research_sha256=code_hash(),
                upstream_commit=upstream_identity())


def check_lock(path):
    lock = read(path)
    if lock.get('identity') != identity() or lock.get('confirmation44_unopened') is not True:
        raise ValueError('Screening lock mismatch or confirmation44 acknowledgement missing')


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, seconds):
        self.begin = time.monotonic()
        self.seconds = seconds

    def check(self):
        if time.monotonic() - self.begin >= self.seconds:
            raise BudgetExceeded('Wall budget exhausted; no automatic extension')


def snapshot(model, optimizer):
    from tools.diagnose_gradient_signal import cpu_copy
    from research import runtime as rt
    if any(getattr(optimizer, k) for k in ('kd_grad_buffer', 'kd_grad_params', 'kd_momentum_buffer')):
        raise ValueError('Snapshot only at complete DOT step boundaries')
    return dict(model=cpu_copy(model.state_dict()), optimizer=cpu_copy(optimizer.state_dict()),
                rng=rt.capture_rng(), modes={n: m.training for n, m in model.named_modules()},
                grads=[None if p.grad is None else p.grad.detach().cpu().clone() for p in model.parameters()])


def restore(model, optimizer, state):
    from research import runtime as rt
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    for k in ('kd_grad_buffer', 'kd_grad_params', 'kd_momentum_buffer'):
        setattr(optimizer, k, [])
    for p, g in zip(model.parameters(), state['grads']):
        p.grad = None if g is None else g.to(p.device).clone()
    for n, m in model.named_modules():
        m.training = state['modes'][n]
    rt.restore_rng(state['rng'])


@contextmanager
def evaluation_state(model):
    """CRD forward mutates memory even in eval; restore it and every module mode/RNG."""
    from research import runtime as rt
    modes = {n: m.training for n, m in model.named_modules()}
    memory = {k: v.detach().clone() for k, v in model.contrast.state_dict().items()}
    rng = rt.capture_rng()
    try:
        model.eval()
        yield
    finally:
        model.contrast.load_state_dict(memory, strict=True)
        for n, m in model.named_modules():
            m.training = modes[n]
        rt.restore_rng(rng)


def losses(model, batch, optimizer=None, q=None):
    import torch
    with evaluation_state(model), torch.set_grad_enabled(q is not None):
        x, y, index, negative = batch
        _, values = model.forward_train(image=x, target=y, index=index, contrastive_index=negative)
        ce, crd = values['loss_ce'].mean(), values['loss_kd'].mean()
        result = dict(ce=float(ce.detach()), crd=float(crd.detach()))
        if not all(math.isfinite(v) for v in result.values()):
            raise FloatingPointError('Nonfinite probe loss')
        if q is not None:
            params = optimizer.param_groups[0]['params']
            grads = torch.autograd.grad(ce, params, allow_unused=True)
            utility = -sum(float((g.detach().double() * direction.double()).sum())
                           for g, direction in zip(grads, q) if g is not None)
            if not math.isfinite(utility):
                raise FloatingPointError('Nonfinite utility')
            result['utility'] = utility
        return result


def step(model, optimizer, batch, delta, lr, direction=False):
    """Same two backwards and upstream DOT; collect membership before the update."""
    import torch
    from research.train import finite_gradients
    params = optimizer.param_groups[0]['params']
    optimizer.zero_grad(set_to_none=True)
    x, y, index, negative = batch
    _, values = model(image=x, target=y, index=index, contrastive_index=negative)
    ce, kd = values['loss_ce'].mean(), values['loss_kd'].mean()
    if not torch.isfinite(ce + kd):
        raise FloatingPointError('Nonfinite training loss')
    kd.backward(retain_graph=True)
    finite_gradients(params, 'CRD')
    kd_members = {id(p) for p in params if p.grad is not None}
    optimizer.param_groups[0].update(lr=lr, momentum=.9-delta, momentum_kd=.9+delta)
    optimizer.step_kd()
    optimizer.zero_grad(set_to_none=True)
    ce.backward()
    finite_gradients(params, 'CE')
    q = []
    if direction:
        for p in params:
            value = torch.zeros_like(p)
            if p.grad is not None and id(p) in kd_members:
                state = optimizer.state[p]
                if state.get('momentum_buffer') is not None:
                    value.add_(state['momentum_buffer'], alpha=lr)
                if state.get('momentum_kd_buffer') is not None:
                    value.add_(state['momentum_kd_buffer'], alpha=-lr)
            q.append(value)
    optimizer.step()
    if model.teacher.training or any(p.grad is not None or p.requires_grad for p in model.teacher.parameters()):
        raise RuntimeError('Teacher backbone must be frozen/eval')
    return q


def choose(utility):
    if not math.isfinite(utility):
        raise FloatingPointError('Nonfinite utility')
    return 'positive' if utility > 0 else 'negative' if utility < 0 else 'neutral'


def probe(model, optimizer, batches, discovery, confirmation, config, lr, budget,
          selection_sink, order=None, timing=False):
    """Restore caller's exact state on success/failure, including partial budget stop."""
    import torch
    before = snapshot(model, optimizer)
    params = optimizer.param_groups[0]['params']
    try:
        budget.check()
        pre = dict(discovery=losses(model, discovery), confirmation=None)
        # Confirmation is intentionally not read until the selection is persisted.
        q = step(model, optimizer, batches[0], 0., lr, direction=True)
        measured = losses(model, discovery, optimizer, q)
        utility = measured['utility']
        selection = dict(utility=utility, q_norm=math.sqrt(sum(float(v.double().square().sum()) for v in q)),
                         chosen=choose(utility), discovery_neutral=measured)
        selection_sink(selection)  # flush before any confirmation forward
        neutral_params = [p.detach().clone() for p in params]
        h = config['finite_difference_h']
        fd = []
        displacement = []
        for sign in (-1, 1):
            budget.check()
            restore(model, optimizer, before)
            step(model, optimizer, batches[0], sign*h, lr)
            fd.append(losses(model, discovery)['ce'])
            displacement.append(max(float((p.detach()-base-sign*h*d).abs().max())
                                    for p, base, d in zip(params, neutral_params, q)))
        selection['finite_difference_loss_derivative'] = (fd[1]-fd[0])/(2*h)
        selection['analytic_loss_derivative'] = -utility
        selection['derivative_residual'] = abs(selection['finite_difference_loss_derivative']+utility)
        selection['max_displacement_residual'] = max(displacement)
        restore(model, optimizer, before)
        pre['confirmation'] = losses(model, confirmation)
        trials = {}
        costs = {}
        for name in order or config['actions']:
            budget.check()
            start = time.monotonic()
            restore(model, optimizer, before)
            delta, scale = config['actions'][name]
            horizons = {}
            for i, batch in enumerate(batches, 1):
                budget.check()
                step(model, optimizer, batch, delta if i == 1 else 0., lr*scale if i == 1 else lr)
                if i in config['horizons']:
                    horizons[str(i)] = dict(discovery=losses(model, discovery), confirmation=losses(model, confirmation))
                budget.check()
            trials[name] = horizons
            costs[name] = time.monotonic()-start
        result = dict(selection=selection, before=pre, trials=trials)
        if timing:
            result['action_wall_seconds'] = costs
        return result
    finally:
        restore(model, optimizer, before)


class TrainData:
    """No DataLoader worker/lookahead RNG leakage; exact cached five-batch windows."""
    def __init__(self, args, cohort, cfg):
        import numpy as np
        from mdistiller.dataset.cifar100 import CIFAR100InstanceSample, get_cifar100_train_transform, get_cifar100_test_transform
        self.dataset = CIFAR100InstanceSample(str(args.data_root), train=True, download=False,
            transform=get_cifar100_train_transform(), k=cohort['common']['negatives'], mode='exact')
        if len(self.dataset) != 50000:
            raise ValueError('Expected train-only 50000 images')
        self.probe_dataset = copy.copy(self.dataset)
        self.probe_dataset.transform = get_cifar100_test_transform()
        perm = np.random.default_rng(args.seed+cfg['split_seed_offset']).permutation(50000)
        self.pool, self.train_ids = perm[:cfg['heldout_train_images']], perm[cfg['heldout_train_images']:]
        self.seed, self.cfg, self.device = args.seed, cfg, args.device
        self.order = np.random.default_rng(args.seed+702).permutation(self.train_ids)
        self.metadata = dict(train_indices=self.train_ids.tolist(), discovery_confirmation_pool=self.pool.tolist(),
                             negatives='upstream full train pool; not positive-split isolation', train_set_only=True)

    def batch(self, ids, dataset, seed):
        from research import runtime as rt
        from torch.utils.data import default_collate
        saved = rt.capture_rng()
        try:
            rt.seed_all(seed)
            return tuple(t.to(self.device) for t in default_collate([dataset[int(i)] for i in ids]))
        finally:
            rt.restore_rng(saved)

    def training(self, absolute_step, late=False):
        import numpy as np
        bs = self.cfg['batch_size']
        if late:
            ids = np.random.default_rng(self.seed+50000+absolute_step).choice(50000, bs, replace=False)
        else:
            start = ((absolute_step-1)*bs) % len(self.order)
            ids = self.order.take(range(start, start+bs), mode='wrap')
        return self.batch(ids, self.dataset, self.seed+60000+absolute_step+(1000000 if late else 0))

    def probes(self, probe_id):
        import numpy as np
        seed = self.seed+self.cfg['probe_seed_offset']+probe_id
        ids = np.random.default_rng(seed).choice(self.pool, 2*self.cfg['batch_size'], replace=False)
        a, b = ids[:self.cfg['batch_size']], ids[self.cfg['batch_size']:]
        return (self.batch(a, self.probe_dataset, seed+1), self.batch(b, self.probe_dataset, seed+2),
                dict(discovery_ids=a.tolist(), confirmation_ids=b.tolist(), probe_seed=seed))


def late_metadata(args):
    from tools import cloud_resume as cloud
    from research.config import code_hash, upstream_identity, sha256
    from research import runtime as rt
    if args.late_root is None:
        return None
    if not (args.late_root/'backup_current.json').is_file():
        raise ValueError('Late root requires verified generation backup_current.json')
    snap = cloud.select_snapshot(args.late_root, 'warmup_neutral')
    cfg = snap['config']
    if cfg['seed'] != args.seed or snap['epoch'] < read(CONFIG)['late_min_epoch']:
        raise ValueError('Late W seed/epoch mismatch')
    if cfg['code_sha256'] != code_hash() or cfg['upstream_commit'] != upstream_identity():
        raise ValueError('Late source identity mismatch; never bypass')
    if cfg['teacher_sha256'] != sha256(args.teacher):
        raise ValueError('Late teacher mismatch')
    if snap['environment'] != rt.environment():
        raise ValueError('Late runtime environment mismatch; use recorded environment')
    return snap


def preflight(args):
    import torch
    from research.config import code_hash, sha256
    cfg = read(CONFIG)
    if args.seed == 44:
        if args.lock is None:
            raise ValueError('Seed44 requires frozen protocol/source lock')
        check_lock(args.lock)
    if code_hash() != cfg['research_sha256']:
        raise ValueError('Frozen research source mismatch')
    if not torch.cuda.is_available() or args.device != 'cuda':
        raise RuntimeError('GPU preflight requires CUDA; CPU tests are separate')
    if not args.teacher.is_file():
        raise FileNotFoundError(args.teacher)
    if not (args.data_root/'cifar-100-python/train').is_file():
        raise FileNotFoundError('Prepare CIFAR training files first (assets data), no test evaluation')
    if args.output.exists() or (args.backup and args.backup.exists()):
        raise FileExistsError('New v2 output/backup only; do not overwrite or reuse partial runs')
    if args.backup:
        a, b = args.output.resolve(), args.backup.resolve()
        if a == b or a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError('Local and durable trees must be separate')
    snap = late_metadata(args)
    result = dict(status='preflight_only_no_train', seed=args.seed, identity=identity(),
                  config=cfg, teacher_sha256=sha256(args.teacher), gpu=torch.cuda.get_device_name(0),
                  late='missing_late' if snap is None else dict(epoch=snap['epoch'], sha256=snap['checkpoint_sha256']),
                  budget_seconds=cfg['wall_seconds'], max_probes=cfg['max_probes'])
    return result, snap


def summarize(rows, cfg, status):
    groups = {}
    for row in rows:
        for h in cfg['horizons']:
            group = groups.setdefault((row['seed'], row['stage'], h), [])
            group.append(row)
    summaries = []
    tol = cfg['loss_tie_tolerance']
    for (seed, stage, h), items in groups.items():
        comparisons = []
        for action in cfg['actions']:
            for reference in ('neutral', 'no_update'):
                gains = [r['trials'][reference][str(h)]['confirmation']['ce']-
                         r['trials'][action][str(h)]['confirmation']['ce'] for r in items]
                comparisons.append(stats(action, reference, gains, tol))
            gains = [r['trials'][action][str(h)]['confirmation']['ce']-
                     r['trials'][r['selection']['chosen']][str(h)]['confirmation']['ce'] for r in items]
            comparisons.append(stats('utility_selected', action, gains, tol))
        gate = all(c['mean_gain'] > tol and c['median_gain'] > tol for c in comparisons if c['action']=='utility_selected')
        summaries.append(dict(seed=seed, stage=stage, horizon=h, n=len(items), comparisons=comparisons,
                              descriptive_gate=gate, action_frequencies={a:sum(r['selection']['chosen']==a for r in items) for a in cfg['actions']}))
    ready = status == 'complete' and {g['stage'] for g in summaries} == {'early','late'}
    recommendation = ('REVIEW_CROSS_SEED_AND_LOCKED_SCREENING; never auto fullrun' if ready and all(g['descriptive_gate'] for g in summaries)
                      else 'STOP_OR_SIMPLIFY: controls gate not passed' if ready else 'INSUFFICIENT: incomplete or missing late stage')
    return dict(status=status, groups=summaries, recommendation=recommendation,
                limitations=['probes are correlated, not independent training seeds', 'CE gain is not accuracy',
                             'horizon5 does not solve short-horizon bias', 'late images may have been trained on',
                             'no novelty or efficacy claim; inspect all controls and missing stages'])


def stats(action, reference, gains, tolerance):
    return dict(action=action, reference=reference, mean_gain=statistics.mean(gains), median_gain=statistics.median(gains),
                wins=sum(v>tolerance for v in gains), ties=sum(abs(v)<=tolerance for v in gains), losses=sum(v< -tolerance for v in gains))


def markdown_report(summary, status):
    lines = ['# Mechanism diagnostic v2', '', f'Status: {summary["status"]}',
             f'Wall seconds: {status["wall_seconds"]:.2f}; completed probes: {status["completed_probes"]}',
             '', summary['recommendation'], '',
             'Gain dương = confirmation CE của reference cao hơn action. Không phải accuracy.',
             'Các probes cùng trạng thái/trajectory không phải independent training seeds.', '']
    for group in summary['groups']:
        lines += [f'## Seed {group["seed"]}, {group["stage"]}, horizon {group["horizon"]}', '',
                  f'n={group["n"]}; descriptive gate={group["descriptive_gate"]}',
                  'Action frequencies: '+json.dumps(group['action_frequencies']), '',
                  '| Action | Reference | Mean CE gain | Median CE gain | Win/tie/loss |',
                  '|---|---|---:|---:|---:|']
        for c in group['comparisons']:
            lines.append(f'| {c["action"]} | {c["reference"]} | {c["mean_gain"]:.8g} | {c["median_gain"]:.8g} | {c["wins"]}/{c["ties"]}/{c["losses"]} |')
        lines.append('')
    lines += ['Raw CE/CRD, utility/q norm, action costs, IDs và finite differences: probes.jsonl.',
              'Selection trước confirmation: selection.jsonl. Missing late/incomplete không đủ để tiếp tục.',
              'Horizon5 chỉ sensitivity check; chưa chứng minh hiệu quả hoặc novelty.']
    return '\n'.join(lines)+'\n'


def backup(output, destination):
    """Latest diagnostic checkpoint + logs, hashed before publishing backup manifest."""
    from tools.cloud_resume import verified_copy, atomic_json
    destination.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for file in output.iterdir():
        if file.is_file() and file.suffix in ('.json', '.jsonl', '.md', '.pt'):
            checksums[file.name] = verified_copy(file, destination/file.name)
    atomic_json(dict(files=checksums, scope='diagnostic v2 only; never cohort backup'), destination/'diagnostic_backup_manifest.json')


def run(args):
    import torch
    from research import runtime as rt
    from research.config import protocol, sha256
    from research.model import build
    meta, late = preflight(args)
    print(json.dumps(meta, indent=2), flush=True)
    if not args.run:
        return
    if late is not None and not args.trusted_project_checkpoint:
        raise PermissionError('Late state contains RNG pickle; explicitly trust your own project checkpoint')
    cfg = read(CONFIG)
    budget = Budget(cfg['wall_seconds'])
    args.output.mkdir(parents=True, exist_ok=False)
    if args.backup:
        args.backup.mkdir(parents=True, exist_ok=False)
    rows = []
    status = dict(status='running', completed_probes=0, completed_early_steps=0, missing_late=late is None)
    rt.atomic_json(dict(**meta, environment=rt.environment(), test_set_used=False), args.output/'metadata.json')
    rt.atomic_json(status, args.output/'status.json')
    try:
        rt.seed_all(args.seed)
        cohort = protocol('warmup_neutral', args.seed)
        cohort['debug'] = False
        data = TrainData(args, cohort, cfg)
        rt.atomic_json(data.metadata, args.output/'split.json')
        budget.check()
        model, optimizer = build(cohort, args.teacher, torch.device(args.device))
        model.train()
        with (args.output/'selection.jsonl').open('x', encoding='utf-8', buffering=1) as sf, (args.output/'probes.jsonl').open('x', encoding='utf-8', buffering=1) as pf:
            def perform(stage, absolute_step, epoch, lr, snapshot_step=None):
                if len(rows) >= cfg['max_probes']:
                    raise BudgetExceeded('Probe cap reached')
                budget.check()
                probe_id = len(rows)+1
                probe_start = time.monotonic()
                ds, cs, ids = data.probes(probe_id)
                batches = [data.training(absolute_step+i, late=stage=='late') for i in range(5)]
                state_step = absolute_step-1 if snapshot_step is None else snapshot_step
                tags = dict(probe_id=probe_id, seed=args.seed, stage=stage, step=state_step,
                            first_action_step=state_step+1, batch_stream_start=absolute_step, epoch=epoch, lr=lr,
                            **ids, training_ids=[b[2].detach().cpu().tolist() for b in batches],
                            checkpoint_sha256=None if late is None or stage=='early' else late['checkpoint_sha256'])
                def sink(selection):
                    sf.write(json.dumps(dict(**tags, **selection), allow_nan=False)+'\n')
                    sf.flush()
                trial = probe(model, optimizer, batches, ds, cs, cfg, lr, budget, sink, timing=True)
                row = dict(**tags, **trial, probe_wall_seconds=time.monotonic()-probe_start,
                           cumulative_wall_seconds=time.monotonic()-budget.begin)
                pf.write(json.dumps(row, allow_nan=False)+'\n'); pf.flush()
                rows.append(row)
                status.update(completed_probes=len(rows))
                rt.atomic_json(status, args.output/'status.json')
                rt.atomic_save(dict(protocol=cfg['protocol'], identity=identity(), seed=args.seed,
                    snapshot=snapshot(model, optimizer), stage=stage, step=state_step, epoch=epoch,
                    note='diagnostic snapshot only; not a cohort checkpoint or fullrun resume'), args.output/'diagnostic_latest.pt')
                if args.backup:
                    backup(args.output, args.backup)
                budget.check()
                print(f'PROBE {stage} id={probe_id} utility={trial["selection"]["utility"]:.8g} chosen={trial["selection"]["chosen"]}', flush=True)
            for s in range(1, cfg['early_steps']+1):
                budget.check()
                if s in cfg['early_probe_steps']:
                    perform('early', s, 1, .05)
                step(model, optimizer, data.training(s), .05 if s<=100 else 0., .05)
                status['completed_early_steps'] = s
                budget.check()
            if late is not None:
                from tools.cloud_resume import trusted_state
                if sha256(late['directory']/'latest.pt') != late['checkpoint_sha256']:
                    raise ValueError('Late checkpoint changed since preflight')
                state = trusted_state(late, trusted=args.trusted_project_checkpoint)
                model.load_state_dict(state['model'], strict=True)
                optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
                model.train(); optimizer.zero_grad(set_to_none=True)
                rt.restore_rng(state['rng'])
                epoch = state['epoch']
                lr = .05*(.1**sum(epoch>m for m in (150,180,210)))
                for i in range(cfg['late_probes']):
                    perform('late', state['global_step']+1+i*5, epoch, lr, snapshot_step=state['global_step'])
            status['status'] = 'complete_early_only_missing_late' if late is None else 'complete'
    except BaseException as exc:
        status.update(status='incomplete', error=type(exc).__name__, message=str(exc))
        if not isinstance(exc, BudgetExceeded):
            raise
    finally:
        status['wall_seconds'] = time.monotonic()-budget.begin
        rt.atomic_json(status, args.output/'status.json')
        summary = summarize(rows, cfg, status['status'])
        rt.atomic_json(summary, args.output/'summary.json')
        (args.output/'report.md').write_text(markdown_report(summary, status), encoding='utf-8')
        if args.backup:
            backup(args.output, args.backup)
        if identity() != meta['identity']:
            raise RuntimeError('Source identity changed during diagnostic')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backup', type=Path)
    p.add_argument('--teacher', type=Path, default=ROOT/'download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth')
    p.add_argument('--data-root', type=Path, default=ROOT/'data')
    p.add_argument('--seed', type=int, choices=(42,43,44), default=42)
    p.add_argument('--device', choices=('cuda',), default='cuda')
    p.add_argument('--late-root', type=Path)
    p.add_argument('--trusted-project-checkpoint', action='store_true')
    p.add_argument('--lock', type=Path)
    p.add_argument('--freeze-lock', type=Path)
    p.add_argument('--confirm-44-unopened', action='store_true')
    p.add_argument('--run', action='store_true', help='Absent: preflight only, no model/data loading')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    if args.freeze_lock:
        if not args.confirm_44_unopened or args.run:
            raise ValueError('Freeze separately, explicitly acknowledge unopened confirmation44')
        with args.freeze_lock.open('x', encoding='utf-8') as f:
            json.dump(dict(identity=identity(), confirmation44_unopened=True,
                           created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()), f, indent=2)
    else:
        run(args)
