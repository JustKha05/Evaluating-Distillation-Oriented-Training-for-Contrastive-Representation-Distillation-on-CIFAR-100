"""Full training pool; no validation/test loader during training."""
import numpy as np
from tools.check_quality_core import build_model, TrainPool


def loaders(data,targets,split,k,spec,debug=False):
    import torch
    from torch.utils.data import DataLoader
    from mdistiller.dataset.cifar100 import get_cifar100_train_transform
    from research import runtime as rt
    if split['validation_ids']:raise ValueError('Full240 has no student validation pool')
    train=TrainPool(data,targets,split['train_ids'],k,get_cifar100_train_transform(),debug)
    generator=torch.Generator().manual_seed(spec['seed']+428100)
    loader=DataLoader(train,batch_size=2 if debug else spec['batch_size'],shuffle=True,
        num_workers=0 if debug else spec['workers'],generator=generator,worker_init_fn=rt.seed_worker,
        persistent_workers=False,pin_memory=not debug)
    return loader,[],generator


def source_and_split(args,spec):
    if args.debug:
        rng=np.random.default_rng(428005)
        data=rng.integers(0,256,(16,32,32,3),dtype=np.uint8);targets=np.arange(16)%2
    else:
        from torchvision.datasets import CIFAR100
        source=CIFAR100(str(args.data_root),train=True,download=False)
        data=source.data;targets=np.asarray(source.targets)
        if len(data)!=50000:raise ValueError('Full240 requires all50000 training images')
    return data,targets,dict(train_ids=list(range(len(data))),validation_ids=[])
