"""Separate T4 cohort; reuse the frozen L4 training implementation without changing it."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import full_independent as full

CONFIG=ROOT/'configs/full_independent_t4_v2.json'


def preflight(args,spec):
    import torch
    from research.config import code_hash,sha256
    a,b=args.local.resolve(),args.durable.resolve()
    if a==b or a.is_relative_to(b) or b.is_relative_to(a):raise ValueError('Separate local and durable trees required')
    if not args.debug:
        if any(not all(x in p.parts for x in ('crd_full240','staticK_t4_v2')) for p in (a,b)):raise ValueError('Use separate staticK_t4_v2 namespace')
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        if sha256(args.teacher)!=spec['teacher_sha256']:raise ValueError('Teacher hash mismatch')
        if not (args.data_root/'cifar-100-python/train').is_file():raise FileNotFoundError('Missing train data')
    if code_hash()!=spec['research_sha256']:raise ValueError('Frozen research source changed')
    if args.stop_after is not None and not 1<=args.stop_after<=spec['epochs']:raise ValueError('Invalid stop epoch')


def run(args):
    old_config,old_identity,old_preflight=full.CONFIG,full.execution_identity,full.preflight
    def identity():
        from research.config import sha256
        result=old_identity()
        for name in ('tools/full_independent_t4.py','configs/full_independent_t4_v2.json'):
            result['files'][name]=sha256(ROOT/name)
        return result
    try:
        full.CONFIG,full.execution_identity,full.preflight=CONFIG,identity,preflight
        return full.run(args)
    finally:full.CONFIG,full.execution_identity,full.preflight=old_config,old_identity,old_preflight


if __name__=='__main__':run(full.parser().parse_args())
