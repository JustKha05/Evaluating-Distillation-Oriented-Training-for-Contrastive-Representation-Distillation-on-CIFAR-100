"""Paired full50k training, final240 explicit test; modified CRD+DOT reproduction."""
import argparse
import copy
from contextlib import contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import uuid
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CONFIG=ROOT/'configs/full_independent_l4_v2.json'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def learning_rate(spec,epoch):
    return spec['lr']*spec['lr_decay_rate']**sum(epoch>m for m in spec['lr_decay_stages'])


def execution_identity():
    from research.config import sha256,code_hash,upstream_identity
    names=['tools/full_independent.py','tools/full_independent_core.py','tools/full240_core.py','tools/check_quality_core.py','tools/check_crd_budget.py','configs/full_independent_l4_v2.json','docs/FULL_INDEPENDENT_PROTOCOL.md']
    return dict(files={n:sha256(ROOT/n) for n in names},research_sha256=code_hash(),upstream_commit=upstream_identity())


def safe_child(root,name):
    root=Path(root).resolve()
    if not isinstance(name,str) or name in ('','.','..') or any(c in name for c in '/\\:'):raise ValueError('Unsafe generation name')
    child=(root/name).resolve()
    if child.parent!=root:raise ValueError('Path escapes root')
    return child


@contextmanager
def writer_lock(root):
    p=root/'.quality.lock'
    with p.open('x',encoding='utf-8') as f:f.write(json.dumps(dict(owner=uuid.uuid4().hex,created=time.time())))
    try:yield
    finally:p.unlink()


def commit(local,durable,state,config):
    from research import runtime as rt
    from research.config import sha256
    from tools.cloud_resume import verified_copy
    local.mkdir(parents=True,exist_ok=True);durable.mkdir(parents=True,exist_ok=True)
    rt.atomic_json(config,local/'config.json');rt.atomic_save(state,local/'latest.pt')
    payload=''.join(json.dumps(r,allow_nan=False)+'\n' for r in state['history']).encode()
    rt.atomic_write(local/'epochs.jsonl',lambda f:f.write(payload))
    generations=durable/'generations';generations.mkdir(exist_ok=True)
    name=f'epoch_{state["epoch"]:03d}_{uuid.uuid4().hex[:10]}'
    generation=safe_child(generations,name);generation.mkdir()
    hashes={n:verified_copy(local/n,generation/n) for n in ('config.json','latest.pt','epochs.jsonl')}
    rt.atomic_json(dict(epoch=state['epoch'],config_sha256=config['config_sha256'],files=hashes),generation/'manifest.json')
    pointer=durable/'current.json';old=read(pointer) if pointer.exists() else {}
    rt.atomic_json(dict(current=name,previous=old.get('current')),pointer)
    obsolete=old.get('previous')
    if obsolete and obsolete not in (name,old.get('current')):
        target=safe_child(generations,obsolete)
        if target.is_dir() and target.resolve().parent==generations.resolve():
            try:shutil.rmtree(target)
            except OSError as exc:print('Backup committed; cleanup deferred: '+str(exc),flush=True)
    print(f'QUALITY BACKUP OK epoch={state["epoch"]} SHA256={hashes["latest.pt"]}',flush=True)


def verified_snapshot(durable):
    from research.config import sha256,digest
    pointer=read(durable/'current.json');generation=safe_child(durable/'generations',pointer['current']);manifest=read(generation/'manifest.json')
    for name,h in manifest['files'].items():
        if sha256(safe_child(generation,name))!=h:raise ValueError('Checkpoint backup hash mismatch: '+name)
    cfg=read(generation/'config.json')
    if cfg['config_sha256']!=digest({k:v for k,v in cfg.items() if k!='config_sha256'}) or manifest['config_sha256']!=cfg['config_sha256']:raise ValueError('Config digest mismatch')
    history=[json.loads(l) for l in (generation/'epochs.jsonl').read_text().splitlines() if l.strip()]
    if not 0<=manifest['epoch']<=cfg['spec']['epochs'] or [r['epoch'] for r in history]!=list(range(1,manifest['epoch']+1)):raise ValueError('History is not contiguous')
    return generation,manifest,cfg,history


def restore_state(durable,local,config,trusted):
    from research import runtime as rt
    from research.config import sha256
    from tools.cloud_resume import verified_copy
    if not trusted:raise PermissionError('Resume needs --trusted-project-checkpoint for your own RNG pickle')
    generation,manifest,cfg,history=verified_snapshot(durable)
    if cfg!=config:raise ValueError('Resume config/source/environment/split mismatch')
    if (local/'latest.pt').exists() and sha256(local/'latest.pt')!=manifest['files']['latest.pt']:
        raise FileExistsError('Local checkpoint differs from Drive. Preserve it and choose a new local cache root; never discard unsynced state')
    state=rt.trusted_load(generation/'latest.pt')
    if state['config']!=config or state['epoch']!=manifest['epoch'] or state['history']!=history or state['global_step']!=sum(r['steps'] for r in history):raise ValueError('Checkpoint state/history/config mismatch')
    local.mkdir(parents=True,exist_ok=True)
    for n in ('latest.pt','config.json','epochs.jsonl'):verified_copy(generation/n,local/n)
    return state


def summarize(root):
    meta=read(root/'run.json');spec=meta['spec'];v=spec['variants'][0];d=root/v['name'];history=[];metrics=None;manifest=None
    if (d/'current.json').exists():
        _,manifest,c,history=verified_snapshot(d)
        if any(c.get(k)!=meta[k] for k in ('run_id','spec','identity','environment','split_sha256','debug')) or c['variant']!=v:raise ValueError('Wrong independent cohort')
        if not meta['debug'] and any(r['n']!=50000 or r['steps']!=782 for r in history):raise ValueError('Incomplete training epoch')
        if (d/'test_metrics.json').exists():
            metrics=read(d/'test_metrics.json')
            if metrics['checkpoint_sha256']!=manifest['files']['latest.pt'] or metrics['config_sha256']!=c['config_sha256']:raise ValueError('Test checkpoint mismatch')
            if manifest['epoch']!=240 or metrics['epoch']!=240 or metrics['seed']!=spec['seed'] or metrics['K']!=v['K'] or metrics['debug'] or metrics['n']!=10000 or metrics['protocol']!=spec['protocol']:raise ValueError('Invalid test metadata')
    complete=len(history)==spec['epochs']
    return dict(protocol=spec['protocol'],seed=spec['seed'],variant=v,debug=meta['debug'],status='complete' if complete else 'incomplete',
        completed_epoch=len(history),test_metrics=metrics,test_set_used=metrics is not None,
        total_train_seconds=sum(r['train_seconds'] for r in history),
        tail_allocated_bytes=sum(r['peak_allocated_bytes'] for r in history[-5:])/len(history[-5:]) if history else None,
        tail_reserved_bytes=sum(r['peak_reserved_bytes'] for r in history[-5:])/len(history[-5:]) if history else None,
        managed_invocation_wall_seconds=sum(read(p)['wall_seconds'] for p in root.glob('invocation_*.json')),
        decision='FINAL_RESULT_READY_FOR_PAIRED_REVIEW' if complete and metrics and not meta['debug'] else 'TRAINING_OR_EVALUATION_PENDING',
        claim='Independent modified CRD+DOT reproduction; compare matched seed/GPU/source, no paper-superiority claim')


def report(root):
    from research import runtime as rt
    summary=summarize(root);rt.atomic_json(summary,root/'summary.json')
    lines=['# Full240 static K','',summary['decision'],'','```json',json.dumps(summary,ensure_ascii=False,indent=2),'```']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def export(root):
    import datetime
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target=root.parent/(root.name+'_full240_results_'+stamp+'.zip')
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for n in ('run.json','split.json','summary.json','report.md','status.json'):
            if (root/n).is_file():z.write(root/n,n)
        for p in sorted(root.glob('invocation_*.json')):z.write(p,p.name)
        for variant in read(root/'run.json')['spec']['variants']:
            d=root/variant['name']
            if (d/'current.json').exists():
                generation,_,_,_=verified_snapshot(d)
                for n in ('config.json','epochs.jsonl','manifest.json'):z.write(generation/n,variant['name']+'/'+n)
                if (d/'test_metrics.json').exists():z.write(d/'test_metrics.json',variant['name']+'/test_metrics.json')
                z.write(d/'current.json',variant['name']+'/current.json')
    return target


def train_variant(args,meta,data,targets,split,variant,budget):
    import torch
    from research import runtime as rt
    from research.config import digest
    from research.train import train_step
    from tools.check_crd_budget import initial_hash
    from tools.full_independent_core import build_model,loaders
    spec=meta['spec'];local=args.local/variant['name'];durable=args.durable/variant['name'];device=torch.device('cpu' if args.debug else 'cuda')
    model,opt,math_config=build_model(variant['K'],len(split['train_ids']),args.teacher,device,spec['seed'],args.debug)
    loader,validation,generator=loaders(data,targets,split,variant['K'],spec,args.debug)
    config=dict(run_id=meta['run_id'],protocol=spec['protocol'],spec=spec,variant=variant,environment=meta['environment'],identity=meta['identity'],
        split_sha256=meta['split_sha256'],initial_state_sha256=initial_hash(model),debug=args.debug)
    config['config_sha256']=digest(config)
    state=None
    if (durable/'current.json').exists():
        state=restore_state(durable,local,config,args.trusted_project_checkpoint)
        model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);generator.set_state(state['loader_rng'])
        if int(model.contrast.params[0])!=variant['K'] or not math.isclose(opt.param_groups[0]['momentum'],.85,rel_tol=0,abs_tol=1e-12) or not math.isclose(opt.param_groups[0]['momentum_kd'],.95,rel_tol=0,abs_tol=1e-12):raise ValueError('Checkpoint K/momentum state mismatch')
        rt.restore_rng(state['rng'])
    history=[] if state is None else state['history'];global_step=0 if state is None else state['global_step']
    def save(epoch):
        checkpoint=dict(format='quality_pilot_v1',epoch=epoch,config=config,model=model.state_dict(),optimizer=opt.state_dict(),
            rng=rt.capture_rng(),loader_rng=generator.get_state(),history=history,global_step=global_step)
        commit(local,durable,checkpoint,config)
    if state is None:save(0)
    del state
    stop=min(args.stop_after or spec['epochs'],spec['epochs'])
    if len(history)>stop:raise ValueError('stop-after is earlier than committed epoch; never roll back implicitly')
    try:
        for epoch in range(len(history)+1,stop+1):
            budget.check();lr=learning_rate(spec,epoch);opt.param_groups[0]['lr']=lr;model.train()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            rt.synchronize(device);begin=time.perf_counter();ce=crd=correct=n=steps=0;order=hashlib.sha256()
            for i,batch in enumerate(loader):
                budget.check();order.update(batch[2].numpy().tobytes());batch=tuple(x.to(device,non_blocking=True) for x in batch)
                values=train_step(model,opt,None,batch,math_config,epoch,i,len(loader));n+=values['n'];correct+=values['correct'];ce+=values['ce']*values['n'];crd+=values['crd']*values['n'];steps+=1;global_step+=1
            if any(not torch.isfinite(v).all() for v in model.state_dict().values()):raise FloatingPointError('Nonfinite model/memory state')
            rt.synchronize(device);train_seconds=time.perf_counter()-begin
            peak=0 if args.debug else torch.cuda.max_memory_allocated(device);reserved=0 if args.debug else torch.cuda.max_memory_reserved(device)
            metrics=None
            history.append(dict(epoch=epoch,lr=lr,steps=steps,n=n,ce=ce/n,crd=crd/n,train_accuracy=100*correct/n,train_seconds=train_seconds,
                validation=metrics,validation_seconds=0.,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,positive_order_sha256=order.hexdigest()))
            budget.check();save(epoch);budget.check()
            print(f'QUALITY {variant["name"]} epoch={epoch}/{spec["epochs"]} train_top1={100*correct/n:.3f} peak_MB={peak/1e6:.1f}',flush=True)
    finally:
        del loader,validation,generator,opt,model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()


def preflight(args,spec):
    import torch
    from research.config import code_hash,sha256
    local,durable=args.local.resolve(),args.durable.resolve()
    if local==durable or local.is_relative_to(durable) or durable.is_relative_to(local):raise ValueError('Separate local and durable trees required')
    if not args.debug:
        if any(not all(x in p.parts for x in ('crd_full240','staticK_l4_v2')) for p in (local,durable)):raise ValueError('Use quality-pilot namespace')
        if not torch.cuda.is_available():raise RuntimeError('Research pilot requires CUDA; CPU only for --debug')
        if sha256(args.teacher)!=spec['teacher_sha256']:raise ValueError('Teacher hash mismatch')
        if not (args.data_root/'cifar-100-python/train').is_file():raise FileNotFoundError('Missing training data')
    if code_hash()!=spec['research_sha256']:raise ValueError('Frozen research source changed')
    if args.stop_after is not None and not 1<=args.stop_after<=spec['epochs']:raise ValueError('stop-after exceeds fixed pilot epochs')


def run(args):
    from research import runtime as rt
    if args.local.name!=f'D_K{args.K}_s{args.seed}_run1' or args.durable.name!=f'D_K{args.K}_s{args.seed}_run1':raise ValueError('Use separate D_K<K>_s<seed>_run1 roots')
    from research.config import digest
    from tools.full_independent_core import source_and_split
    from tools.diagnose_buffer_utility_v2 import Budget,BudgetExceeded
    spec=read(CONFIG);spec['seed']=args.seed;spec['variants']=[v for v in spec['variants'] if v['K']==args.K]
    if args.debug:
        import torch
        torch.set_num_threads(2);spec=copy.deepcopy(spec);spec.update(epochs=3,variants=[dict(name=f'D_K{args.K}',K=8 if args.K==16384 else 4)])
    if args.action=='evaluate':return evaluate_final(args)
    if args.action in ('report','export'):
        summary=report(args.durable);print(json.dumps(summary,indent=2))
        if args.action=='export':print('RESULT ZIP:',export(args.durable))
        return
    if args.action=='unlock':
        if not args.confirm_no_active_writer:raise PermissionError('Terminate old server first, then explicitly confirm no active writer')
        if read(args.durable/'run.json')['identity']!=execution_identity():raise ValueError('Wrong run/source identity')
        (args.durable/'.quality.lock').unlink();print('Removed explicitly confirmed stale lock only');return
    preflight(args,spec);identity=execution_identity();env=rt.environment()
    if not args.debug and env['gpu']!=spec['expected_gpu']:raise ValueError('GPU differs from locked full240 protocol: '+str(env['gpu']))
    if args.action=='preflight':
        print(json.dumps(dict(status='preflight_only',identity=identity,spec=spec,environment=env,output_exists=args.durable.exists()),indent=2));return
    if args.action=='start':
        if args.local.exists() or args.durable.exists():raise FileExistsError('Pilot already exists: use resume, never overwrite')
    elif args.action=='resume':
        if not args.trusted_project_checkpoint:raise PermissionError('Explicit trust required to resume own checkpoints')
        existing=read(args.durable/'run.json')
        if existing['identity']!=identity or existing['spec']!=spec or existing['environment']!=env:raise ValueError('Resume source/config/teacher/environment mismatch')
    budget=Budget(spec['wall_seconds_per_invocation']);data,targets,split=source_and_split(args,spec);split_sha=digest(split)
    if not args.debug and (len(split['train_ids'])!=spec['train_images'] or len(split['validation_ids'])!=spec['validation_images']):raise ValueError('Split cardinality mismatch')
    if args.action=='start':
        args.local.mkdir(parents=True,exist_ok=False);args.durable.mkdir(parents=True,exist_ok=False)
        meta=dict(run_id=uuid.uuid4().hex,spec=spec,identity=identity,environment=env,split_sha256=split_sha,debug=args.debug)
        rt.atomic_json(meta,args.durable/'run.json');rt.atomic_json(split,args.durable/'split.json')
    else:
        meta=existing
        if split_sha!=meta['split_sha256'] or read(args.durable/'split.json')!=split:raise ValueError('Split mismatch')
        args.local.mkdir(parents=True,exist_ok=True)
    status=dict(status='running',action=args.action,debug=args.debug,test_set_used=False)
    with writer_lock(args.durable):
        try:
            for variant in spec['variants']:
                budget.check();train_variant(args,meta,data,targets,split,variant,budget)
            status['status']='complete' if (args.stop_after or spec['epochs'])==spec['epochs'] else 'saved_boundary_partial'
        except BudgetExceeded:
            status['status']='budget_pause'
            print('FULL240 BUDGET PAUSE: run resume again from verified epoch; no automatic restart.',flush=True)
        except BaseException as exc:
            status.update(status='incomplete',error=type(exc).__name__,message=str(exc));raise
        finally:
            status['wall_seconds']=time.monotonic()-budget.begin
            if status['wall_seconds']>=budget.seconds and status['status']!='budget_pause':status['status']='incomplete'
            status['wall_timing']='managed training invocation including initialization/backups, excluding preflight/environment checks'
            status['invocation_id']=uuid.uuid4().hex
            rt.atomic_json(status,args.durable/('invocation_'+status['invocation_id']+'.json'))
            rt.atomic_json(status,args.durable/'status.json');summary=report(args.durable)
            print(json.dumps(summary,indent=2),flush=True)


def evaluate_final(args):
    import torch
    from research import runtime as rt
    from research.config import sha256
    from research.metrics import evaluate
    from tools.full_independent_core import build_model
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR100
    from mdistiller.dataset.cifar100 import get_cifar100_test_transform
    if args.debug or not args.trusted_project_checkpoint:raise PermissionError('Explicit trust and completed real240 required')
    meta=read(args.durable/'run.json');summary=summarize(args.durable)
    spec=read(CONFIG);spec['seed']=args.seed;spec['variants']=[v for v in spec['variants'] if v['K']==args.K]
    if meta['debug'] or meta['spec']!=spec or meta['identity']!=execution_identity() or meta['environment']!=rt.environment():raise ValueError('Evaluation source/config/environment mismatch')
    if summary['status']!='complete':raise ValueError('Finish this run at epoch240 before loading test')
    if sha256(args.teacher)!=spec['teacher_sha256']:raise ValueError('Teacher hash mismatch')
    with writer_lock(args.durable):
        for variant in spec['variants']:
            directory=args.durable/variant['name'];generation,m,c,h=verified_snapshot(directory)
            if m['epoch']!=240:raise ValueError('Final240 checkpoint required')
            output=directory/'test_metrics.json'
            if output.exists():
                old=read(output)
                if old['checkpoint_sha256']!=m['files']['latest.pt'] or old['config_sha256']!=c['config_sha256']:raise ValueError('Existing evaluation belongs to other weights')
                print('Retained final test:',old,flush=True);continue
            state=rt.trusted_load(generation/'latest.pt')
            if state['epoch']!=240 or state['config']!=c or state['history']!=h:raise ValueError('Checkpoint contents mismatch')
            model,opt,_=build_model(variant['K'],50000,args.teacher,torch.device('cuda'),spec['seed'],False)
            model.load_state_dict(state['model'],strict=True);del state,opt
            ds=CIFAR100(str(args.data_root),train=False,download=False,transform=get_cifar100_test_transform())
            if len(ds)!=10000:raise ValueError('Expected10000 test images')
            metrics=evaluate(model,DataLoader(ds,batch_size=128,shuffle=False,num_workers=spec['workers']),torch.device('cuda'))
            metrics.update(seed=args.seed,K=variant['K'],epoch=240,source_type='measured',debug=False,protocol=spec['protocol'],
                config_sha256=c['config_sha256'],checkpoint_sha256=m['files']['latest.pt'],test_set_used=True)
            rt.atomic_json(metrics,output);print(json.dumps(metrics),flush=True)
            del model;gc.collect();torch.cuda.empty_cache()
        report(args.durable)


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('preflight','start','resume','report','export','unlock','evaluate'))
    p.add_argument('--local',type=Path,required=True);p.add_argument('--durable',type=Path,required=True)
    p.add_argument('--teacher',type=Path,default=ROOT/'download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth')
    p.add_argument('--data-root',type=Path,default=Path('/content/cifar100_data'));p.add_argument('--stop-after',type=int)
    p.add_argument('--trusted-project-checkpoint',action='store_true');p.add_argument('--confirm-no-active-writer',action='store_true');p.add_argument('--debug',action='store_true')
    p.add_argument('--K',type=int,choices=(16384,4096),required=True)
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    return p


if __name__=='__main__':run(parser().parse_args())
