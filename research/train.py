"""One run at a time; end-of-epoch resume; test only through explicit --evaluate.

Derived from the supplied starter runner; see docs/AUDIT.md for corrections.
"""
import argparse
import json
from pathlib import Path
import time
from .config import ROOT, MODES, protocol, digest, sha256, code_hash, upstream_identity


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=MODES)
    p.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    p.add_argument('--manifest', type=Path, default=ROOT / 'experiments.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--teacher', type=Path, default=ROOT / 'download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth')
    p.add_argument('--data-root', type=Path, default=ROOT / 'data')
    p.add_argument('--trace-first', type=int, default=150)
    p.add_argument('--trace-every', type=int, default=100)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--stop-after', type=int, help='Absolute last epoch for this invocation; total schedule remains 240')
    actions = p.add_mutually_exclusive_group()
    actions.add_argument('--resume', action='store_true')
    actions.add_argument('--evaluate', action='store_true')
    p.add_argument('--debug', action='store_true', help='Synthetic data, random teacher, K=8; never research results')
    p.add_argument('--device', choices=('cpu', 'cuda'), default=None, help='CPU is debug-only')
    return p


def validate_evaluation(config, epoch):
    if config['debug'] or epoch != 240:
        raise RuntimeError('Only final epoch 240, non-debug checkpoints can be evaluated')


def finite_gradients(parameters, phase):
    import torch
    checks = [torch.isfinite(p.grad).all() for p in parameters if p.grad is not None]
    if checks and not torch.stack(checks).all():
        raise FloatingPointError('Non-finite gradient during ' + phase)


def train_step(model, optimizer, controller, batch, config, epoch, batch_id, batches):
    import torch
    from .controller import momenta, scheduled_delta
    x, y, index, contrastive = batch
    optimizer.zero_grad(set_to_none=True)
    logits, losses = model(image=x, target=y, index=index, contrastive_index=contrastive)
    ce, crd = losses['loss_ce'].mean(), losses['loss_kd'].mean()
    if not torch.isfinite(ce) or not torch.isfinite(crd):
        raise FloatingPointError('Non-finite CE/CRD loss')
    params = optimizer.param_groups[0]['params']
    crd.backward(retain_graph=True)
    finite_gradients(params, 'CRD')
    common = config['common']
    if config['variant']['feedback']:
        monitor = dict(model.student.named_parameters())[common['monitor']]
        delta = controller.observe(monitor.grad)
        cosine, score = controller.last['cosine'], controller.last['score']
    elif config['mode'] == 'dot_fixed':
        delta = common['delta_max']
        cosine = score = None
    elif config['mode'] in ('neutral_fixed', 'warmup_neutral'):
        # Absolute step reconstructed from epoch and fixed loader length; resume
        # does not restart the warmup. Keep the upstream two-buffer DOT update.
        step = (epoch - 1) * batches + batch_id + 1
        delta = (common['delta_max'] if config['mode'] == 'warmup_neutral'
                 and step <= common['warmup_steps'] else 0.)
        cosine = score = None
    else:
        delta = scheduled_delta(epoch, batch_id, batches, common['delta_max'], common['ramp_epochs'])
        cosine = score = None  # schedule never observes gradient feedback
    mu_ce, mu_crd = momenta(delta)
    optimizer.param_groups[0].update(momentum=mu_ce, momentum_kd=mu_crd)
    optimizer.step_kd()
    optimizer.zero_grad(set_to_none=True)
    ce.backward()
    finite_gradients(params, 'CE')
    optimizer.step()
    if any(p.grad is not None for p in model.teacher.parameters()) or model.teacher.training:
        raise RuntimeError('Teacher must stay frozen and in eval mode')
    return dict(ce=float(ce.detach()), crd=float(crd.detach()), delta=delta, cosine=cosine,
                stability=score, grad_norm=controller.last.get('grad_norm') if config['variant']['feedback'] else None, mu_ce=mu_ce, mu_crd=mu_crd,
                correct=int((logits.argmax(1) == y).sum()), n=y.numel())


def make_loader(args, config):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from .runtime import seed_worker
    if args.debug:
        # All tensors are generated before capturing/restoring epoch-boundary RNG.
        # Dataset construction must not change resume RNG, so use a local generator.
        gen = torch.Generator().manual_seed(config['seed'] + 1000)
        x = torch.randn(4, 3, 32, 32, generator=gen)
        y = torch.randint(0, 100, (4,), generator=gen)
        index = torch.arange(4)
        negatives = torch.randint(4, 16, (4, 8), generator=gen)
        contrast = torch.cat((index[:, None], negatives), dim=1)
        dataset = TensorDataset(x, y, index, contrast)
        return DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
    from mdistiller.dataset.cifar100 import CIFAR100InstanceSample, get_cifar100_train_transform
    dataset = CIFAR100InstanceSample(str(args.data_root), train=True, download=True,
                  transform=get_cifar100_train_transform(), k=config['common']['negatives'], mode='exact')
    if len(dataset) != 50000:
        raise RuntimeError('Expected 50000 CIFAR-100 train samples')
    return DataLoader(dataset, batch_size=64, shuffle=True, num_workers=args.workers,
                      worker_init_fn=seed_worker, pin_memory=True, persistent_workers=False)


def run(args):
    import torch
    from .controller import StabilityController
    from . import runtime as rt
    from .model import build
    from .metrics import evaluate
    from .diagnostics import Streaming, trace_due
    invocation_begin = time.perf_counter()
    if args.trace_first < 0 or args.trace_every < 1:
        raise ValueError('trace-first >= 0 and trace-every >= 1')
    if args.workers < 0 or (args.stop_after is not None and not 1 <= args.stop_after <= 240):
        raise ValueError('workers >= 0; stop-after in [1,240]')
    if args.evaluate and (args.debug or args.stop_after is not None):
        raise ValueError('Evaluation is only for completed research runs')
    if args.debug and args.stop_after is not None and args.stop_after > 3:
        raise ValueError('Synthetic debug is capped at 3 short epochs')
    device = torch.device(args.device or ('cpu' if args.debug else 'cuda'))
    if not args.debug and (device.type != 'cuda' or not torch.cuda.is_available()):
        raise RuntimeError('Research runs require one CUDA GPU. Use --debug for CPU mechanics.')
    if device.type == 'cuda':
        torch.cuda.set_device(0)
    if args.debug and device.type == 'cpu':
        torch.set_num_threads(2)
    env = rt.environment()
    config = protocol(args.mode, args.seed, args.manifest)
    config.update(trace_first=args.trace_first, trace_every=args.trace_every, debug=args.debug, workers=0 if args.debug else args.workers,
                  upstream_commit=upstream_identity(), code_sha256=code_hash(),
                  teacher_sha256=None if args.debug else sha256(args.teacher), device=device.type,
                  environment_sha256=digest(env))
    config['config_sha256'] = digest(config)
    # Prevent both unintentional reuse of an empty-looking failed run and concurrent writers.
    out = args.output.resolve()
    if args.resume or args.evaluate:
        if not out.is_dir():
            raise FileNotFoundError(out)
    else:
        out.mkdir(parents=True, exist_ok=False)
    with rt.run_lock(out):
        state = None
        if args.resume or args.evaluate:
            stored_config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
            if stored_config != config:
                raise ValueError('Resume/evaluation config, teacher, code, or upstream hash mismatch')
            stored_env = json.loads((out / 'environment.json').read_text(encoding='utf-8'))
            # Strict within-environment replay; GPU/package changes require a separate protocol.
            if stored_env != env:
                raise ValueError('Environment changed; resume requires the recorded environment')
            state = rt.trusted_load(out / 'latest.pt')
            if state['config'] != config:
                raise ValueError('Checkpoint config/hash mismatch')
            if args.evaluate:
                validate_evaluation(state['config'], state['epoch'])
        else:
            rt.atomic_json(config, out / 'config.json')
            rt.atomic_json(env, out / 'environment.json')
        rt.seed_all(args.seed)
        model, optimizer = build(config, args.teacher, device)
        common = config['common']
        controller = (StabilityController(common['delta_max'], common['rho'], config['variant']['beta'],
                                         common['warmup_steps']) if config['variant']['feedback'] else None)
        history = []
        if state:
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            if controller is not None:
                controller.load_state_dict(state['controller'], device)
            history = state['history']
        if args.evaluate:
            metrics_path = out / 'test_metrics.json'
            if metrics_path.exists():
                print('Existing final evaluation retained: ' + str(metrics_path))
                return
            from torchvision.datasets import CIFAR100
            from mdistiller.dataset.cifar100 import get_cifar100_test_transform
            from torch.utils.data import DataLoader
            ds = CIFAR100(str(args.data_root), train=False, download=True, transform=get_cifar100_test_transform())
            if len(ds) != 10000:
                raise RuntimeError('Expected 10000 CIFAR-100 test samples')
            metrics = evaluate(model, DataLoader(ds, batch_size=128, shuffle=False, num_workers=args.workers), device)
            metrics.update(source_type='measured', mode=args.mode, seed=args.seed, epoch=240, debug=False,
                           config_sha256=config['config_sha256'], checkpoint_sha256=sha256(out / 'latest.pt'),
                           elapsed_train_seconds=state['elapsed_train_seconds'],
                           peak_allocated_bytes=state['peak_allocated_bytes'], protocol=config['protocol'])
            rt.atomic_json(metrics, metrics_path)
            print(json.dumps(metrics, indent=2))
            return
        loader = make_loader(args, config)
        if state:
            rt.restore_rng(state['rng'])  # after all initialization and before creating loader iterator
        trace = state.get('trace', []) if state else []
        global_step = state.get('global_step', 0) if state else 0
        lifetime = Streaming()
        if state:
            lifetime.load_state_dict(state['diagnostics_state'])
        resume_events = list(state.get('resume_events', [])) if state else []
        if args.resume:
            resume_events.append(dict(from_epoch=state['epoch'], environment_sha256=digest(env), device=str(device), workers=config['workers']))
        # The checkpoint history is authoritative, including crash between checkpoint and log write.
        def write_history():
            payload = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in history).encode()
            rt.atomic_write(out / 'epochs.jsonl', lambda f: f.write(payload))
            data = ''.join(json.dumps(row, allow_nan=False)+'\n' for row in trace).encode()
            rt.atomic_write(out / 'trace.jsonl', lambda f: f.write(data))
        write_history()
        start = state['epoch'] + 1 if state else 1
        total = state['elapsed_train_seconds'] if state else 0.
        peak = state['peak_allocated_bytes'] if state else 0
        stop = args.stop_after or (1 if args.debug else 240)
        for epoch in range(start, stop + 1):
            lr = common['lr'] * common['lr_decay_rate'] ** sum(epoch > e for e in common['lr_decay_stages'])
            optimizer.param_groups[0]['lr'] = lr
            model.train()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            rt.synchronize(device)
            begin = time.perf_counter()
            sums = {k: 0. for k in ('ce', 'crd', 'delta', 'cosine', 'stability', 'mu_ce', 'mu_crd')}
            epoch_stats = Streaming()
            correct = n = steps = 0
            for batch_id, batch in enumerate(loader):
                batch = tuple(x.to(device, non_blocking=True) for x in batch)
                values = train_step(model, optimizer, controller, batch, config, epoch, batch_id, len(loader))
                global_step += 1
                epoch_stats.update(values)
                lifetime.update(values)
                if trace_due(global_step, args.trace_first, args.trace_every):
                    trace.append(dict(step=global_step, epoch=epoch, **{k:v for k,v in values.items() if k not in ('correct','n')}))
                correct += values['correct']
                n += values['n']
                steps += 1
                for key in sums:
                    if values[key] is not None:
                        sums[key] += values[key] * (values['n'] if key in ('ce', 'crd') else 1)
            checks = [torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()]
            if not torch.stack(checks).all():
                raise FloatingPointError('Non-finite model or memory bank at epoch boundary')
            rt.synchronize(device)
            seconds = time.perf_counter() - begin
            total += seconds
            peak = max(peak, torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0)
            row = {k: v / (n if k in ('ce', 'crd') else steps) for k, v in sums.items()}
            if not config['variant']['feedback']:
                row.update(cosine=None, stability=None)
            row.update(diagnostics=epoch_stats.summary(), epoch=epoch, lr=lr, n=n, steps=steps, train_accuracy=100 * correct / n,
                       train_seconds=seconds, elapsed_train_seconds=total, peak_allocated_bytes=peak,
                       debug=args.debug, source_type='debug' if args.debug else 'measured',
                       timing='data_iteration_forward_backward_optimizer_included_checkpoint_io_excluded')
            history.append(row)
            checkpoint = dict(format_version=1, epoch=epoch, config=config, model=model.state_dict(),
                              optimizer=optimizer.state_dict(), controller=controller.state_dict() if controller else None, history=history,
                              trace=trace, global_step=global_step, diagnostics_state=lifetime.state_dict(), resume_events=resume_events,
                              rng=rt.capture_rng(), elapsed_train_seconds=total, peak_allocated_bytes=peak)
            io_begin = time.perf_counter()
            rt.atomic_save(checkpoint, out / 'latest.pt')
            write_history()
            # Auxiliary I/O telemetry is not needed for state replay; current checkpoint cannot time itself.
            io = dict(epoch=epoch, checkpoint_and_log_io_seconds=time.perf_counter() - io_begin)
            rt.atomic_json(io, out / ('io_epoch_%03d.json' % epoch))
            print(json.dumps(row, allow_nan=False), flush=True)
        sessions = out / 'sessions.jsonl'
        with sessions.open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(resume=args.resume, start_epoch=start, end_epoch=min(stop, max(start-1, stop)), invocation_seconds=time.perf_counter()-invocation_begin, includes_setup_and_checkpoint_io=True))+'\n')
        print('Saved epoch boundary. Resume explicitly; evaluate separately only after epoch 240.')


def main():
    run(parser().parse_args())


if __name__ == '__main__':
    main()
