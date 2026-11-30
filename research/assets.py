"""Explicit asset setup. Archive extraction rejects traversal, links and overwrite."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from .config import ROOT, PIN, sha256, upstream_identity

TEACHER_URL = 'https://github.com/megvii-research/mdistiller/releases/download/checkpoints/cifar_teachers.tar'
TEACHER_MEMBER = 'cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth'


def safe_target(root, name):
    if '\\' in name or PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive:
        raise ValueError('Unsafe archive name: ' + name)
    if '..' in PurePosixPath(name).parts or ':' in name:
        raise ValueError('Unsafe archive name: ' + name)
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Archive path escapes destination')
    return target


def extract_zip(archive, destination, max_bytes=100000000):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Refusing archive overwrite: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='extract-', dir=destination.parent) as temporary:
        stage = Path(temporary) / 'payload'
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            seen = set()
            total = 0
            for member in z.infolist():
                target = safe_target(stage, member.filename)
                key = str(target).casefold()
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode) or key in seen:
                    raise ValueError('Archive link or duplicate path')
                seen.add(key)
                total += member.file_size
                if total > max_bytes:
                    raise ValueError('Archive exceeds size limit')
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as source, target.open('xb') as output:
                        shutil.copyfileobj(source, output)
        stage.rename(destination)


def download(url, target):
    target = Path(target)
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=target.name, suffix='.partial', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as output, urllib.request.urlopen(url, timeout=60) as source:
            shutil.copyfileobj(source, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def teacher(archive=None, expected_hash=None):
    archive = Path(archive) if archive else ROOT / 'download_ckpts/cifar_teachers.tar'
    if not archive.exists():
        if archive != ROOT / 'download_ckpts/cifar_teachers.tar':
            raise FileNotFoundError(archive)
        download(TEACHER_URL, archive)
    archive_hash = sha256(archive)
    if expected_hash and archive_hash != expected_hash:
        raise ValueError('Teacher archive SHA256 mismatch')
    root = ROOT / 'download_ckpts'
    final = root / TEACHER_MEMBER
    root.mkdir(parents=True, exist_ok=True)
    # Validate every member before selecting the one checkpoint we actually need.
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for member in members:
            safe_target(root, member.name)
            if not (member.isfile() or member.isdir()):
                raise ValueError('Reject tar symlink/hardlink/device')
        matches = [m for m in members if PurePosixPath(m.name).as_posix().removeprefix('./') == TEACHER_MEMBER]
        if len(matches) != 1 or not matches[0].isfile():
            raise ValueError('Official teacher checkpoint not found exactly once')
        final.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='teacher-', dir=root) as temp:
            candidate = Path(temp) / 'teacher.pth'
            with tar.extractfile(matches[0]) as source, candidate.open('xb') as output:
                shutil.copyfileobj(source, output)
            if final.exists():
                if sha256(final) != sha256(candidate):
                    raise FileExistsError('Existing teacher differs; refusing overwrite')
            else:
                candidate.rename(final)
    provenance = dict(source_url=TEACHER_URL, archive_sha256=archive_hash,
                      teacher_sha256=sha256(final), checksum_note='Recorded locally; no publisher checksum assumed')
    record = final.parent / 'provenance.json'
    if not record.exists():
        record.write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(final)
    print(json.dumps(provenance, indent=2))


def setup_upstream():
    target = ROOT / 'upstream'
    if target.exists():
        print('Verified existing upstream: ' + upstream_identity())
        return
    subprocess.run(['git', 'clone', 'https://github.com/megvii-research/mdistiller.git', str(target)], check=True)
    subprocess.run(['git', '-C', str(target), 'checkout', '--detach', PIN], check=True)
    print(upstream_identity())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='action', required=True)
    s.add_parser('setup-upstream')
    t = s.add_parser('teacher')
    t.add_argument('--archive', type=Path)
    t.add_argument('--sha256')
    z = s.add_parser('extract-zip')
    z.add_argument('archive', type=Path)
    z.add_argument('destination', type=Path)
    a = p.parse_args()
    if a.action == 'setup-upstream':
        setup_upstream()
    elif a.action == 'teacher':
        teacher(a.archive, a.sha256)
    else:
        extract_zip(a.archive, a.destination)


if __name__ == '__main__':
    main()
