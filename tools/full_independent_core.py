"""Build once with the requested K; avoid allocating a second full memory bank."""
from tools.full240_core import loaders,source_and_split


def build_model(k,n,teacher,device,seed,debug=False):
    from research import runtime as rt
    from tools.check_crd_budget import build_profile
    if n!=(16 if debug else 50000):raise ValueError('Wrong full training cardinality')
    rt.seed_all(seed)
    model,opt,config=build_profile(k,teacher,device,debug)
    config['seed']=seed
    return model,opt,config
