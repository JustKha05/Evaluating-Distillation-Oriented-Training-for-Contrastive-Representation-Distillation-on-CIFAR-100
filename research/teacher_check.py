"""Strict official teacher architecture/hash check on synthetic input; no test data."""
import argparse
import json
from pathlib import Path
from .config import ROOT, sha256, upstream_identity
from .teacher_weights import load_teacher_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', type=Path, default=ROOT / 'download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import torch
    from . import runtime as rt
    from mdistiller.models.cifar.resnet import resnet32x4
    upstream_identity()
    if a.output.exists():
        raise FileExistsError(a.output)
    checksum = sha256(a.teacher)
    model = resnet32x4(num_classes=100)
    model.load_state_dict(load_teacher_weights(a.teacher), strict=True)
    model.requires_grad_(False).eval().to(a.device)
    with torch.no_grad():
        logits, _ = model(torch.randn(2, 3, 32, 32, device=a.device))
    if logits.shape != (2, 100) or not torch.isfinite(logits).all():
        raise RuntimeError('Invalid teacher synthetic forward')
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rt.atomic_json(dict(teacher_sha256=checksum, strict_load=True, frozen=True, eval=True,
        synthetic_forward=True, accuracy_evaluated=False, device=a.device, environment=rt.environment()), a.output)
    print(a.output)


if __name__ == '__main__':
    main()
