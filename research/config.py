"""Locked protocol and content identity (standard library only)."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = 'a08d46f10d6102bd6e3f258ca5ac880b020ea259'
MODES = ('adaptive', 'dot_fixed', 'neutral_fixed', 'warmup_neutral', 'schedule', 'adaptive_no_score_smoothing')
MANIFEST_SHA256 = 'e1d9f92969573b747de3176feb62e0ed5ddaf211d619edbb71d31a93eee9a3ff'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    files = sorted((ROOT / 'research').glob('*.py'))
    return digest({p.relative_to(ROOT).as_posix(): sha256(p) for p in files})


def protocol(mode, seed, manifest=None):
    path = Path(manifest) if manifest else ROOT / 'experiments.json'
    spec = json.loads(path.read_text(encoding='utf-8'))
    # This version deliberately rejects protocol edits; use a separately reviewed protocol for tuning.
    if digest(spec) != MANIFEST_SHA256 or mode not in MODES or seed not in spec['seeds']:
        raise ValueError('Unsupported manifest, variant, or seed')
    return dict(common=spec['common'], variant=spec['variants'][mode], mode=mode, seed=seed,
                protocol=spec['protocol'])


def upstream_identity():
    root = ROOT / 'upstream'
    # Scope Windows ownership exception to this known checkout and this process only.
    command = ['git', '-c', 'safe.directory=' + root.as_posix(), '-C', str(root)]
    rev = subprocess.check_output(command + ['rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(command + ['status', '--porcelain', '--untracked-files=no'], text=True)
    if rev != PIN or dirty:
        raise RuntimeError('Upstream must be clean at pinned commit ' + PIN)
    return rev
