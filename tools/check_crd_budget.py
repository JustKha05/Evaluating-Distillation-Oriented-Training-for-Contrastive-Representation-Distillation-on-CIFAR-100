"""Bounded cost feasibility relative to original CRD+DOT D; no test/accuracy claim."""
import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CONFIG=ROOT/'configs/check_crd_budget_v1.json'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def build_profile(k,teacher,device,debug=False):
    """Explicit K override outside frozen research source; real upstream objective."""
    import torch
    from research import runtime as rt
    from research.config import protocol
    from research.model import DebugMemory,resnet8x4,resnet32x4,Embed,ContrastLoss,CRD,CFG,DistillationOrientedTrainer
    from research.teacher_weights import load_teacher_weights
    cfg=CFG.clone();cfg.merge_from_file(str(ROOT/'upstream/configs/cifar100/crd.yaml'));cfg.LOG.WANDB=False
    cfg.CRD.NCE.K=k
    student,teacher_model=resnet8x4(num_classes=100),resnet32x4(num_classes=100)
    if not debug:teacher_model.load_state_dict(load_teacher_weights(teacher),strict=True)
    teacher_model.requires_grad_(False).eval()
    cls=CRD
    if debug:
        class SyntheticCRD(CRD):
            def init_crd_modules(self,s,t,dim,n,k=8,momentum=.5,temperature=.07):
                self.embed_s,self.embed_t=Embed(s,dim),Embed(t,dim)
                self.contrast=DebugMemory(dim,n,k,temperature,momentum)
                self.criterion_s,self.criterion_t=ContrastLoss(n),ContrastLoss(n)
        cls=SyntheticCRD
    model=cls(student,teacher_model,cfg,num_data=16 if debug else 50000).to(device);model.train()
    opt=DistillationOrientedTrainer(model.get_learnable_parameters(),lr=.05,momentum=.85,momentum_kd=.95,weight_decay=.0005)
    math_config=protocol('dot_fixed',42);math_config['debug']=debug
    math_config['common']=dict(math_config['common'],negatives=k)
    return model,opt,math_config


def initial_hash(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        if name=='contrast.params':continue
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def loader_for(args,k):
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from research import runtime as rt
    generator=torch.Generator().manual_seed(427001)
    if args.debug:
        g=torch.Generator().manual_seed(427002);ids=torch.arange(16)
        data=TensorDataset(torch.randn(16,3,32,32,generator=g),ids%100,ids,torch.cat((ids[:,None],torch.randint(0,16,(16,k),generator=g)),1))
        return DataLoader(data,batch_size=2,shuffle=True,generator=generator,num_workers=0)
    from mdistiller.dataset.cifar100 import CIFAR100InstanceSample,get_cifar100_train_transform
    dataset=CIFAR100InstanceSample(str(args.data_root),train=True,download=False,transform=get_cifar100_train_transform(),k=k,mode='exact')
    if len(dataset)!=50000:raise ValueError('Expected train data only')
    return DataLoader(dataset,batch_size=64,shuffle=True,num_workers=2,generator=generator,worker_init_fn=rt.seed_worker,pin_memory=True,persistent_workers=False)


def measure(args,k,repeat,cfg,budget,log):
    import torch
    from research import runtime as rt
    from research.train import train_step
    rt.seed_all(cfg['seed']);device=torch.device('cpu' if args.debug else 'cuda')
    if device.type=='cuda':torch.cuda.empty_cache()
    model,opt,math_cfg=build_profile(k,args.teacher,device,args.debug)
    init=initial_hash(model);loader=loader_for(args,k);iterator=iter(loader);ids_hash=hashlib.sha256();steps=[]
    try:
        for s in range(cfg['warmup_steps']+cfg['measured_steps']):
            budget.check();rt.synchronize(device);begin=time.perf_counter()
            try:batch=next(iterator)
            except StopIteration:iterator=iter(loader);batch=next(iterator)
            ready=time.perf_counter();ids_hash.update(batch[2].numpy().tobytes())
            batch=tuple(t.to(device,non_blocking=device.type=='cuda') for t in batch)
            start=end=None
            if device.type=='cuda':
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
            values=train_step(model,opt,None,batch,math_cfg,1,s,len(loader))
            if device.type=='cuda':end.record()
            rt.synchronize(device);finished=time.perf_counter()
            if s+1==cfg['warmup_steps'] and device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            if s>=cfg['warmup_steps']:
                row=dict(repeat=repeat,K=k,step=s-cfg['warmup_steps']+1,step_ms=1000*(finished-begin),data_wait_ms=1000*(ready-begin),train_transfer_ms=1000*(finished-ready),
                    device_interval_ms=None if start is None else start.elapsed_time(end),ce=values['ce'],crd=values['crd'])
                steps.append(row);log(row)
            budget.check()
        import numpy as np
        times=[r['step_ms'] for r in steps]
        result=dict(repeat=repeat,K=k,n=len(steps),median_step_ms=statistics.median(times),mean_step_ms=statistics.mean(times),
            p10_step_ms=float(np.percentile(times,10)),p90_step_ms=float(np.percentile(times,90)),images_per_second=(2 if args.debug else 64)*1000/statistics.mean(times),
            median_data_wait_ms=statistics.median(r['data_wait_ms'] for r in steps),median_train_transfer_ms=statistics.median(r['train_transfer_ms'] for r in steps),
            peak_allocated_bytes=None if args.debug else torch.cuda.max_memory_allocated(device),peak_reserved_bytes=None if args.debug else torch.cuda.max_memory_reserved(device),
            initial_state_sha256=init,positive_order_sha256=ids_hash.hexdigest(),final_NCE_params=model.contrast.params.detach().cpu().tolist(),
            measured_training_updates=cfg['warmup_steps']+cfg['measured_steps'])
        return result
    finally:
        del iterator,loader,opt,model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()


def summarize(records,cfg,status,debug=False):
    expected=sum(len(order) for order in cfg['orders'])
    matched=(len({r['initial_state_sha256'] for r in records})==1 and len({r['positive_order_sha256'] for r in records})==1)
    ready=status=='complete' and len(records)==expected and matched and not debug
    rows=[]
    for k in cfg['candidates_K']:
        comparisons=[]
        for repeat in range(len(cfg['orders'])):
            baseline=next((r for r in records if r['repeat']==repeat and r['K']==cfg['baseline']['K']),None)
            candidate=next((r for r in records if r['repeat']==repeat and r['K']==k),None)
            if baseline and candidate:
                comparisons.append(dict(repeat=repeat,speedup=baseline['median_step_ms']/candidate['median_step_ms'],
                    allocated_reduction=None if debug else 1-candidate['peak_allocated_bytes']/baseline['peak_allocated_bytes']))
        time_pass=ready and len(comparisons)==2 and all(r['speedup']>=cfg['minimum_speedup_each_repeat'] for r in comparisons)
        mem_pass=ready and len(comparisons)==2 and all(r['allocated_reduction']>=cfg['memory_only_reduction'] for r in comparisons)
        rows.append(dict(K=k,comparisons=comparisons,time_gate=time_pass,memory_only_gate=mem_pass))
    selected=max([r['K'] for r in rows if r['time_gate']],default=None)
    decision=('TIME_FEASIBLE_QUALITY_NOT_TESTED' if selected else 'MEMORY_ONLY_OPPORTUNITY' if any(r['memory_only_gate'] for r in rows) else 'STOP_COST_DIRECTION_FOR_THIS_RECIPE') if ready else 'PROFILE_NOT_VALIDATED'
    return dict(status=status,debug=debug,matched_initial_state_and_positive_order=matched,decision=decision,selected_K=selected,
        baseline='original D: CRD+DOT .85/.95 K16384',comparisons=rows,quality_gate='NOT_TESTED',test_set_used=False,
        claim='Profiling feasibility only; no accuracy-preserving optimization or novelty established')


def preflight(args,cfg):
    import torch
    from research.config import code_hash,upstream_identity,sha256
    if code_hash()!=cfg['research_sha256']:raise ValueError('Original research identity changed')
    upstream_identity()
    a,b=args.output.resolve(),args.backup.resolve()
    if a==b or a.is_relative_to(b) or b.is_relative_to(a):raise ValueError('Separate local and durable output required')
    if a.exists() or b.exists():raise FileExistsError('New output names required; no overwrite/auto-resume')
    if not args.debug:
        if any(not all(part in p.parts for part in ('crd_cost_checks','check_v1')) for p in (a,b)):raise ValueError('Use the separate cost-check namespace')
        if not torch.cuda.is_available():raise RuntimeError('GPU required for real cost results; CPU debug is synthetic only')
        if sha256(args.teacher)!=cfg['teacher_sha256']:raise ValueError('Teacher hash mismatch')
        if not (args.data_root/'cifar-100-python/train').is_file():raise FileNotFoundError('Prepare CIFAR train data first')


def run(args):
    import torch
    from research import runtime as rt
    from research.config import sha256,code_hash,upstream_identity
    from tools.diagnose_buffer_utility_v2 import Budget
    from tools.diagnose_memory_consistency import backup,export_logs
    cfg=read(CONFIG)
    if args.debug:
        torch.set_num_threads(2);cfg=copy.deepcopy(cfg)
        cfg.update(orders=[[8,4,2],[2,4,8]],candidates_K=[4,2],warmup_steps=1,measured_steps=2,baseline=dict(cfg['baseline'],K=8))
    preflight(args,cfg)
    print(json.dumps(dict(preflight='OK',debug=args.debug,budget=cfg['wall_seconds'],profile_config=cfg),indent=2),flush=True)
    if not args.run:return
    args.output.mkdir(parents=True,exist_ok=False);args.backup.mkdir(parents=True,exist_ok=False)
    budget=Budget(cfg['wall_seconds']);records=[];status=dict(status='running',completed_runs=0,debug=args.debug)
    rt.atomic_json(dict(protocol_config=cfg,source_type='synthetic_debug' if args.debug else 'measured_cost_profile',environment=rt.environment(),research_sha256=code_hash(),upstream_commit=upstream_identity(),tool_sha256=sha256(__file__),config_sha256=sha256(CONFIG),protocol_sha256=sha256(ROOT/'docs/CHECK_CRD_BUDGET_PROTOCOL.md')),args.output/'metadata.json')
    try:
        with (args.output/'steps.jsonl').open('x',encoding='utf-8',buffering=1) as stream:
            def log(row):stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            for repeat,order in enumerate(cfg['orders']):
                for k in order:
                    budget.check();r=measure(args,k,repeat,cfg,budget,log);records.append(r)
                    status['completed_runs']=len(records);rt.atomic_json(records,args.output/'runs.json');rt.atomic_json(status,args.output/'status.json')
                    backup(args.output,args.backup);budget.check()
                    print(f'PROFILE {len(records)}/6 K={k} repeat={repeat} median={r["median_step_ms"]:.3f}ms',flush=True)
        status['status']='complete'
    except BaseException as exc:
        status.update(status='incomplete',error=type(exc).__name__,message=str(exc));print('Stopped safely: '+repr(exc),flush=True)
    finally:
        status['wall_seconds']=time.monotonic()-budget.begin
        if status['wall_seconds']>=budget.seconds:status['status']='incomplete'
        summary=summarize(records,cfg,status['status'],args.debug)
        rt.atomic_json(status,args.output/'status.json');rt.atomic_json(records,args.output/'runs.json');rt.atomic_json(summary,args.output/'summary.json')
        lines=['# CHECK: CRD cost relative to original D','',summary['decision'],'','Quality gate: NOT_TESTED. No test accuracy or novelty claim.','',
               '| Repeat | K | Median ms/step | Images/s | Peak allocated MB |','|---|---:|---:|---:|---:|']
        for r in records:lines.append(f'| {r["repeat"]} | {r["K"]} | {r["median_step_ms"]:.3f} | {r["images_per_second"]:.1f} | {None if args.debug else round(r["peak_allocated_bytes"]/1e6,2)} |')
        (args.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');backup(args.output,args.backup)
        if time.monotonic()-budget.begin>=budget.seconds:
            status.update(status='incomplete',wall_seconds=time.monotonic()-budget.begin)
            rt.atomic_json(status,args.output/'status.json');rt.atomic_json(summarize(records,cfg,'incomplete',args.debug),args.output/'summary.json')
            (args.output/'report.md').write_text('# Incomplete: final backup exceeded wall budget\n',encoding='utf-8');backup(args.output,args.backup)
        print('RESULT ZIP:',export_logs(args.backup),flush=True)
        print(json.dumps(status),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--backup',type=Path,required=True)
    p.add_argument('--teacher',type=Path,default=ROOT/'download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth')
    p.add_argument('--data-root',type=Path,default=Path('/content/cifar100_data'))
    p.add_argument('--run',action='store_true');p.add_argument('--debug',action='store_true')
    return p


if __name__=='__main__':run(parser().parse_args())
