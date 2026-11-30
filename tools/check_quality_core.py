"""Train-only split, local-index CRD sampling and read-only student validation."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from research import runtime as rt


def stratified_split(targets,per_class,seed):
    rng=np.random.default_rng(seed);targets=np.asarray(targets);train=[];val=[]
    for c in sorted(np.unique(targets)):
        ids=np.flatnonzero(targets==c)
        if len(ids)<=per_class:raise ValueError('Insufficient samples per class')
        order=rng.permutation(ids);val.extend(order[:per_class].tolist());train.extend(order[per_class:].tolist())
    return dict(train_ids=sorted(train),validation_ids=sorted(val))


class TrainPool(Dataset):
    def __init__(self,data,targets,global_ids,k,transform,debug=False):
        self.data=data[np.asarray(global_ids)];self.targets=np.asarray(targets)[global_ids]
        self.global_ids=list(global_ids);self.k=k;self.transform=transform;self.debug=debug
        self.negative={int(c):np.flatnonzero(self.targets!=c) for c in np.unique(self.targets)}
        if not debug and min(len(ids) for ids in self.negative.values())<k:raise ValueError('K exceeds train-only negative pool')
    def __len__(self):return len(self.data)
    def __getitem__(self,i):
        target=int(self.targets[i]);image=self.transform(Image.fromarray(self.data[i]))
        pool=self.negative[target]
        negatives=np.random.choice(pool,self.k,replace=self.debug and self.k>len(pool))
        return image,target,i,np.concatenate(([i],negatives)).astype(np.int64)


class ValidationPool(Dataset):
    def __init__(self,data,targets,ids,transform):
        self.data=data[np.asarray(ids)];self.targets=np.asarray(targets)[ids];self.transform=transform
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.transform(Image.fromarray(self.data[i])),int(self.targets[i])


def source_and_split(args,spec):
    if args.debug:
        rng=np.random.default_rng(428005);data=rng.integers(0,256,(16,32,32,3),dtype=np.uint8);targets=np.arange(16)%2
    else:
        from torchvision.datasets import CIFAR100
        source=CIFAR100(str(args.data_root),train=True,download=False);data=source.data;targets=np.asarray(source.targets)
        if len(data)!=50000:raise ValueError('Expected CIFAR train images')
    split=stratified_split(targets,2 if args.debug else spec['validation_per_class'],spec['split_seed'])
    return data,targets,split


def build_model(k,n,teacher,device,seed,debug=False):
    from tools.check_crd_budget import build_profile
    from research.model import DebugMemory,ContrastMemory,ContrastLoss
    rt.seed_all(seed);model,opt,math_config=build_profile(k,teacher,device,debug)
    # Memory/criterion cardinality matches ONLY the remapped training pool.
    model.contrast=(DebugMemory if debug else ContrastMemory)(128,n,k,.07,.5).to(device)
    model.criterion_s=ContrastLoss(n);model.criterion_t=ContrastLoss(n)
    math_config['common']=dict(math_config['common'],train_samples=n)
    return model,opt,math_config


def loaders(data,targets,split,k,spec,debug=False):
    from mdistiller.dataset.cifar100 import get_cifar100_train_transform,get_cifar100_test_transform
    train=TrainPool(data,targets,split['train_ids'],k,get_cifar100_train_transform(),debug)
    val=ValidationPool(data,targets,split['validation_ids'],get_cifar100_test_transform())
    generator=torch.Generator().manual_seed(spec['seed']+428100)
    loader=DataLoader(train,batch_size=2 if debug else spec['batch_size'],shuffle=True,num_workers=0 if debug else spec['workers'],
        generator=generator,worker_init_fn=rt.seed_worker,persistent_workers=False,pin_memory=not debug)
    return loader,val,generator


def validate(model,dataset,spec,epoch,device,debug=False,budget=None):
    saved=rt.capture_rng();modes={n:m.training for n,m in model.named_modules()}
    try:
        model.eval();correct=top5=n=0;ce_sum=0.
        g=torch.Generator().manual_seed(spec['seed']+429000+epoch)
        loader=DataLoader(dataset,batch_size=2 if debug else spec['validation_batch_size'],shuffle=False,num_workers=0 if debug else spec['workers'],
            generator=g,worker_init_fn=rt.seed_worker,persistent_workers=False,pin_memory=not debug)
        with torch.no_grad():
            for x,y in loader:
                if budget:budget.check()
                x,y=x.to(device),y.to(device);logits,_=model.student(x)
                ce=torch.nn.functional.cross_entropy(logits,y,reduction='sum')
                if not torch.isfinite(ce):raise FloatingPointError('Nonfinite validation CE')
                n+=y.numel();correct+=int((logits.argmax(1)==y).sum());top5+=int(logits.topk(5,1).indices.eq(y[:,None]).any(1).sum());ce_sum+=float(ce)
        return dict(top1=100*correct/n,top5=100*top5/n,correct=correct,top5_correct=top5,ce=ce_sum/n,n=n,split='student_side_validation_teacher_seen',test_set_used=False)
    finally:
        for name,m in model.named_modules():m.training=modes[name]
        rt.restore_rng(saved)
