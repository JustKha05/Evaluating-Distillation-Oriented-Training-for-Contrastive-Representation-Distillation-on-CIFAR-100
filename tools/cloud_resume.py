"""Trusted-project resume with local epoch commits and verified durable generations.

Research source/hash must match the locked cohort. Metadata preflight never loads pickle.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.config import MODES, code_hash, digest, protocol, sha256, upstream_identity

BASELINE_HASHES = {
    'dot_fixed': 'd56d4a122a0933af3bee3b0b52b28c8b457a3c0536aeaa7786b28896d5f9031c',
    'adaptive': 'd0312ae53daa51cf87f618d2ed3989ebd7f534a1edec3ef945352b2fd0587dd1',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(value, path):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def verified_copy(source, destination):
    """Never replace a valid destination until a complete, fsynced hash-matching copy exists."""
    source, destination = Path(source), Path(destination)
    expected = sha256(source)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix='.tmp', dir=destination.parent)
    try:
        with source.open('rb') as inp, os.fdopen(fd, 'wb') as out:
            shutil.copyfileobj(inp, out, length=1024**2)
            out.flush(); os.fsync(out.fileno())
        if sha256(temporary) != expected:
            raise IOError('SHA256 mismatch while copying ' + str(source))
        os.replace(temporary, destination)
        if sha256(destination) != expected:
            raise IOError('Destination hash mismatch: ' + str(destination))
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return expected


def child(root, name):
    root = Path(root).resolve()
    if not isinstance(name, str) or Path(name).name != name or any(c in name for c in '/\\:'):
        raise ValueError('Unsafe generation name')
    result = (root/name).resolve()
    if result.parent != root:
        raise ValueError('Generation escapes backup root')
    return result


def validate_config(directory, mode):
    cfg = read_json(directory/'config.json')
    env = read_json(directory/'environment.json')
    if digest({k:v for k,v in cfg.items() if k != 'config_sha256'}) != cfg.get('config_sha256'):
        raise ValueError('Config hash mismatch')
    if digest(env) != cfg.get('environment_sha256'):
        raise ValueError('Environment hash mismatch')
    if cfg.get('debug') is not False or mode not in MODES:
        raise ValueError('Only locked research modes supported')
    expected = protocol(mode, cfg.get('seed'))
    if any(cfg.get(k) != value for k,value in expected.items()):
        raise ValueError('Wrong run identity/protocol (expected ' + mode + ', recorded seed)')
    if cfg.get('device') != 'cuda' or cfg['common']['precision'] != 'FP32':
        raise ValueError('Expected one CUDA GPU, FP32; no AMP/scaler in this protocol')
    return cfg, env


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def select_snapshot(durable, mode, expected_legacy_hash=None):
    durable = Path(durable).resolve()
    pointer_path = durable/'backup_current.json'
    if pointer_path.exists():
        pointer = read_json(pointer_path)
        directory = child(durable/'backup_generations', pointer['current'])
        manifest = read_json(directory/'backup_manifest.json')
        if manifest['mode'] != mode or manifest['seed'] not in (42, 43, 44):
            raise ValueError('Backup pointer belongs to another run')
        for name, checksum in manifest['files'].items():
            path = child(directory, name)
            if not path.is_file() or sha256(path) != checksum:
                raise ValueError('Backup SHA256 mismatch: ' + str(path))
        if 'latest.pt' not in manifest['files']:
            raise ValueError('Backup manifest missing latest.pt')
        cfg, env = validate_config(directory, mode)
        if manifest['seed'] != cfg['seed']:
            raise ValueError('Manifest seed differs from config')
        if manifest['config_sha256'] != cfg['config_sha256']:
            raise ValueError('Backup config identity mismatch')
        epoch = manifest['epoch']
        checkpoint_hash = manifest['files']['latest.pt']
    else:
        directory = durable
        checkpoint = directory/'latest.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError('Resume requires existing checkpoint: ' + str(checkpoint))
        cfg, env = validate_config(directory, mode)
        checkpoint_hash = sha256(checkpoint)
        expected = expected_legacy_hash or BASELINE_HASHES.get(mode)
        if expected is None:
            raise ValueError('Generation backup or independently verified checkpoint SHA256 required')
        if checkpoint_hash != expected:
            raise ValueError('Legacy checkpoint hash differs from verified pilot. Supply its independently verified SHA256 explicitly; never bypass mismatch.')
        history = lines(directory/'epochs.jsonl')
        if not history:
            raise ValueError('Missing checkpoint epoch metadata/history')
        epoch = history[-1]['epoch']
    history = lines(directory/'epochs.jsonl')
    if [row['epoch'] for row in history] != list(range(1, epoch+1)) or any(r.get('debug') for r in history):
        raise ValueError('Invalid/mismatched epoch history')
    if not isinstance(epoch, int) or not 1 <= epoch <= 240:
        raise ValueError('Invalid epoch')
    return dict(directory=directory, config=cfg, environment=env, epoch=epoch,
                checkpoint_sha256=checkpoint_hash)


def probe_writable(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix='.preflight-', dir=directory)
    os.close(fd); os.unlink(path)


def preflight(durable, local, mode, target=240, expected_legacy_hash=None,
              check_runtime=False, teacher=None):
    if target not in range(1, 241): raise ValueError('target must be in [1,240]')
    durable, local = Path(durable).resolve(), Path(local).resolve()
    if durable == local or local.is_relative_to(durable) or durable.is_relative_to(local):
        raise ValueError('Local runtime output and durable backup must be separate trees')
    snap = select_snapshot(durable, mode, expected_legacy_hash)
    cfg = snap['config']
    if cfg['code_sha256'] != code_hash(): raise ValueError('Research source hash mismatch')
    if cfg['upstream_commit'] != upstream_identity(): raise ValueError('Upstream mismatch')
    probe_writable(local.parent)
    probe_writable(durable)
    size = (snap['directory']/'latest.pt').stat().st_size
    for directory in (local.parent, durable):
        if shutil.disk_usage(directory).free < size * 3:
            raise OSError('Insufficient disk for checkpoint staging + previous copy: ' + str(directory))
    completed = snap['epoch'] >= target
    if check_runtime and not completed:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Không có CUDA. Chọn Colab GPU kernel, không chọn .venv Windows/CPU.')
        from research.runtime import environment
        actual = environment()
        if actual != snap['environment']:
            different = [key for key in actual if actual[key] != snap['environment'].get(key)]
            raise ValueError('Environment changed: ' + ', '.join(different) + '. No automatic compatibility override.')
        if teacher is None or not Path(teacher).is_file(): raise FileNotFoundError('Teacher path missing')
        if sha256(teacher) != cfg['teacher_sha256']: raise ValueError('Teacher hash mismatch')
    snap['preview'] = dict(mode=mode, seed=cfg['seed'], config_sha256=cfg['config_sha256'],
        checkpoint=str(snap['directory']/'latest.pt'), checkpoint_sha256=snap['checkpoint_sha256'],
        completed_epoch=snap['epoch'], next_epoch=None if completed else snap['epoch']+1,
        target_epoch=target, output=str(local), backup_root=str(durable), already_completed=completed,
        runtime_checked=check_runtime and not completed, metadata_only=True,
        scheduler='analytic LR from absolute epoch; no scheduler object', amp='FP32; no scaler')
    print(json.dumps(snap['preview'], indent=2, ensure_ascii=False))
    return snap


def validate_state(state, config):
    required = ('model','optimizer','controller','history','trace','global_step','diagnostics_state',
                'resume_events','rng','epoch','config','elapsed_train_seconds','peak_allocated_bytes')
    missing = [key for key in required if key not in state]
    if missing: raise ValueError('Checkpoint missing state: ' + ', '.join(missing))
    if state['config'] != config: raise ValueError('Checkpoint config mismatch')
    if state.get('format_version') != 1: raise ValueError('Unknown checkpoint format')
    history, epoch = state['history'], state['epoch']
    if [r['epoch'] for r in history] != list(range(1,epoch+1)):
        raise ValueError('Checkpoint history/epoch mismatch')
    if state['global_step'] != sum(r['steps'] for r in history):
        raise ValueError('Checkpoint global_step mismatch')
    model = state['model']
    for prefix in ('student.', 'teacher.', 'embed_s.', 'embed_t.'):
        if not any(key.startswith(prefix) for key in model): raise ValueError('Missing model ' + prefix)
    for key in ('contrast.memory_v1', 'contrast.memory_v2', 'contrast.params'):
        if key not in model: raise ValueError('Missing CRD memory state: ' + key)
    if config['variant']['feedback'] and not isinstance(state['controller'], dict):
        raise ValueError('Missing adaptive controller')
    if config['variant']['feedback'] and state['controller'].get('steps') != state['global_step']:
        raise ValueError('Controller step count mismatch')
    rng_missing = [k for k in ('python','numpy','torch','cuda') if k not in state['rng']]
    if rng_missing: raise ValueError('Missing RNG: ' + ', '.join(rng_missing))
    if not state['rng']['cuda']: raise ValueError('Missing CUDA RNG for GPU checkpoint')
    opt = state['optimizer']
    if not opt.get('state') or len(opt.get('param_groups', [])) != 1:
        raise ValueError('Missing DOT optimizer buffers/parameter group')
    expected_lr = config['common']['lr'] * config['common']['lr_decay_rate'] ** sum(epoch > e for e in config['common']['lr_decay_stages'])
    if opt['param_groups'][0]['lr'] != expected_lr: raise ValueError('Saved LR schedule mismatch')
    return state


def trusted_state(snapshot, trusted=False):
    if not trusted:
        raise PermissionError('Checkpoint có pickle RNG. Set TRUST_PROJECT_CHECKPOINTS=True only for your own project checkpoints.')
    # Explicit opt-in, only after identity + SHA256 validation. Never used by metadata preflight.
    from research.runtime import trusted_load
    state = validate_state(trusted_load(snapshot['directory']/'latest.pt'), snapshot['config'])
    if state['epoch'] != snapshot['epoch']: raise ValueError('Checkpoint epoch differs from metadata')
    return state


def restore(durable, local, mode, target=240, expected_legacy_hash=None, trusted=False):
    snap = preflight(durable, local, mode, target, expected_legacy_hash)
    state = trusted_state(snap, trusted)
    destination = Path(local).resolve()
    # Restore into a new local run only. Existing local run is never overwritten.
    if destination.exists():
        cfg, _ = validate_config(destination, mode)
        if cfg != snap['config'] or sha256(destination/'latest.pt') != snap['checkpoint_sha256']:
            raise FileExistsError('Local run differs. Use another LOCAL_RUN_ROOT or inspect unsaved local checkpoint; no overwrite.')
        print('Local checkpoint already matches verified backup:', destination)
        return snap
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=destination.parent) as temp:
        stage = Path(temp)/'run'; stage.mkdir()
        for path in snap['directory'].iterdir():
            if path.is_file() and path.suffix in ('.json', '.jsonl', '.pt') and path.name != 'backup_manifest.json':
                verified_copy(path, stage/path.name)
        # Checkpoint is authoritative; regenerate full logs even if export was interrupted.
        (stage/'epochs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in state['history']), encoding='utf-8')
        (stage/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in state['trace']), encoding='utf-8')
        stage.rename(destination)
    print('Restored and hash-verified:', destination)
    return snap


@contextmanager
def backup_lock(durable):
    lock = Path(durable)/'.cloud-resume.lock'
    with lock.open('x', encoding='utf-8') as stream: stream.write(str(os.getpid()))
    try: yield
    finally: lock.unlink()


def initialize_backup_metadata(local, durable):
    """Under the backup lock, initialize metadata or reject a different run."""
    local, durable = Path(local), Path(durable)
    for name in ('config.json', 'environment.json'):
        source, destination = local/name, durable/name
        if destination.exists():
            if read_json(destination) != read_json(source):
                raise ValueError('Durable metadata belongs to a different run: ' + name)
        else:
            verified_copy(source, destination)


def backup_epoch(local, durable, state):
    """Publish checkpoint generation only after every copied file passes SHA256."""
    local, durable = Path(local), Path(durable)
    cfg, env = validate_config(local, state['config']['mode'])
    validate_state(state, cfg)
    # Never back up another run's checkpoint into this durable root.
    original_cfg = read_json(durable/'config.json')
    if original_cfg != cfg: raise ValueError('Durable destination run identity/config differs')
    generations = durable/'backup_generations'; generations.mkdir(exist_ok=True)
    name = f"epoch_{state['epoch']:03d}_{uuid.uuid4().hex[:12]}"
    generation = child(generations, name); generation.mkdir()
    try:
        files = {}
        for filename in ('latest.pt','config.json','environment.json'):
            files[filename] = verified_copy(local/filename, generation/filename)
        for filename, rows in (('epochs.jsonl',state['history']), ('trace.jsonl',state['trace'])):
            (generation/filename).write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
            files[filename] = sha256(generation/filename)
        for path in local.glob('io_epoch_*.json'):
            files[path.name] = verified_copy(path, generation/path.name)
        if (local/'sessions.jsonl').is_file():
            files['sessions.jsonl'] = verified_copy(local/'sessions.jsonl', generation/'sessions.jsonl')
        manifest = dict(format_version=1, mode=cfg['mode'], seed=cfg['seed'], epoch=state['epoch'],
                        config_sha256=cfg['config_sha256'], files=files,
                        orchestration_sha256=sha256(__file__))
        atomic_json(manifest, generation/'backup_manifest.json')
        for filename, checksum in files.items():
            if sha256(generation/filename) != checksum: raise IOError('Backup verification failed')
        pointer = durable/'backup_current.json'
        old = read_json(pointer) if pointer.exists() else {}
        atomic_json(dict(current=name, previous=old.get('current')), pointer)
        if read_json(pointer)['current'] != name: raise IOError('Backup pointer verification failed')
    except Exception:
        # Keep incomplete generation for inspection; previous pointer + checkpoint stay intact.
        raise
    # Retain current + previous complete generations; legacy pilot latest.pt is never touched.
    obsolete = old.get('previous')
    if obsolete and obsolete not in (name, old.get('current')):
        path = child(generations, obsolete)
        if path.is_dir() and path.parent == generations.resolve():
            try: shutil.rmtree(path)
            except OSError as exc: print('Backup committed; old-generation cleanup skipped:', exc)
    print(f"BACKUP OK epoch={state['epoch']} SHA256={files['latest.pt']} -> {generation}", flush=True)
    return manifest


def resume(durable, local, mode, teacher, target=240, trusted=False, expected_legacy_hash=None, data_root=None):
    snap = preflight(durable, local, mode, target, expected_legacy_hash, check_runtime=True, teacher=teacher)
    if snap['preview']['already_completed']:
        print('Target already completed; no training/model/dataset initialization.')
        return
    restore(durable, local, mode, target, expected_legacy_hash, trusted)
    from research import runtime as rt
    from research import train
    cfg = snap['config']
    args = train.parser().parse_args([
        '--mode',mode,'--seed',str(cfg['seed']),'--output',str(local),'--resume','--stop-after',str(target),
        '--teacher',str(teacher),'--workers',str(cfg['workers']),
        '--trace-first',str(cfg['trace_first']),'--trace-every',str(cfg['trace_every']),
        '--data-root',str(data_root or Path(local).parent.parent/'cifar100_data'),'--device','cuda'])
    original_save = rt.atomic_save
    def save_and_backup(state, path):
        original_save(state, path)  # atomic fsynced LOCAL runtime checkpoint first
        if Path(path).name == 'latest.pt':
            begin = time.perf_counter()
            try: backup_epoch(local, durable, state)
            except Exception as exc:
                raise RuntimeError('DURABLE BACKUP FAILED. Training stopped before next epoch. Local checkpoint retained at '+str(path)) from exc
            print('Backup wall seconds:', time.perf_counter()-begin, flush=True)
    with backup_lock(durable):
        # Tools-only I/O adapter keeps frozen research source and its exact resume hash.
        # Replacement is process-scoped and reverted even if training/backup raises.
        rt.atomic_save = save_and_backup
        try: train.run(args)
        finally: rt.atomic_save = original_save


def recover_backup(durable, local, mode, expected_local_hash, trusted=False):
    """Retry a failed durable copy without training or rolling back a newer local epoch."""
    local, durable = Path(local).resolve(), Path(durable).resolve()
    if not trusted: raise PermissionError('Explicit trust is required for your own local checkpoint')
    if not expected_local_hash or sha256(local/'latest.pt') != expected_local_hash:
        raise ValueError('Supply verified --expected-local-sha256 before reading local pickle')
    cfg, _ = validate_config(local, mode)
    if cfg['code_sha256'] != code_hash(): raise ValueError('Research source mismatch')
    from research.runtime import trusted_load
    state = validate_state(trusted_load(local/'latest.pt'), cfg)
    with backup_lock(durable):
        if (durable/'backup_current.json').exists() or (durable/'latest.pt').exists():
            current = select_snapshot(durable, mode)
            if state['epoch'] < current['epoch']: raise ValueError('Refusing to publish older local epoch')
        initialize_backup_metadata(local, durable)
        backup_epoch(local, durable, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('preflight','restore','train','backup-local'))
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--durable',type=Path,required=True)
    p.add_argument('--local',type=Path,required=True)
    p.add_argument('--target',type=int,default=240)
    p.add_argument('--teacher',type=Path)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--trusted-project-checkpoint',action='store_true')
    p.add_argument('--expected-legacy-sha256')
    p.add_argument('--expected-local-sha256')
    p.add_argument('--check-runtime',action='store_true',help='Preflight: require compatible CUDA environment and teacher hash')
    a=p.parse_args()
    if a.action=='preflight': preflight(a.durable,a.local,a.mode,a.target,a.expected_legacy_sha256,check_runtime=a.check_runtime,teacher=a.teacher)
    elif a.action=='restore': restore(a.durable,a.local,a.mode,a.target,a.expected_legacy_sha256,a.trusted_project_checkpoint)
    elif a.action=='train': resume(a.durable,a.local,a.mode,a.teacher,a.target,a.trusted_project_checkpoint,a.expected_legacy_sha256,a.data_root)
    else: recover_backup(a.durable,a.local,a.mode,a.expected_local_sha256,a.trusted_project_checkpoint)


if __name__=='__main__': main()
