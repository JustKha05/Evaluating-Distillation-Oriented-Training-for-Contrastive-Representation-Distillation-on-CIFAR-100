"""Unmodified upstream CRD in research; explicit small CPU adapter only for debug."""
import math
import torch
from torch import nn
from . import runtime  # sets upstream import path
from mdistiller.distillers.CRD import CRD, ContrastMemory, ContrastLoss, Embed
from mdistiller.engine.cfg import CFG
from mdistiller.engine.dot import DistillationOrientedTrainer
from mdistiller.models.cifar.resnet import resnet8x4, resnet32x4
from .config import ROOT
from .teacher_weights import load_teacher_weights


class DebugMemory(ContrastMemory):
    def __init__(self, inputSize, output_size, K, T=.07, momentum=.5):
        # Identical buffers/forward to upstream; no CUDA alias sampler is needed:
        # fake batches always pass explicit contrast indices. Never used for research.
        nn.Module.__init__(self)
        self.n_lem, self.K = output_size, K
        self.register_buffer('params', torch.tensor([K, T, -1, -1, momentum]))
        stdv = 1 / math.sqrt(inputSize / 3)
        for name in ('memory_v1', 'memory_v2'):
            self.register_buffer(name, torch.rand(output_size, inputSize).mul_(2 * stdv).add_(-stdv))


class DebugCRD(CRD):
    def init_crd_modules(self, s, t, dim, n, k=8, momentum=.5, temperature=.07):
        self.embed_s, self.embed_t = Embed(s, dim), Embed(t, dim)
        self.contrast = DebugMemory(dim, n, k, temperature, momentum)
        self.criterion_s, self.criterion_t = ContrastLoss(n), ContrastLoss(n)


def build(config, teacher_path, device):
    common, debug = config['common'], config['debug']
    cfg = CFG.clone()
    cfg.merge_from_file(str(ROOT / 'upstream/configs/cifar100/crd.yaml'))
    cfg.LOG.WANDB = False
    if debug:
        cfg.CRD.NCE.K = 8
    else:
        actual = (cfg.SOLVER.BATCH_SIZE, cfg.SOLVER.EPOCHS, cfg.SOLVER.LR,
                  cfg.SOLVER.WEIGHT_DECAY, list(cfg.SOLVER.LR_DECAY_STAGES),
                  cfg.CRD.LOSS.CE_WEIGHT, cfg.CRD.LOSS.FEAT_WEIGHT, cfg.CRD.NCE.K,
                  cfg.CRD.NCE.MOMENTUM, cfg.CRD.NCE.TEMPERATURE)
        expected = (64, 240, .05, .0005, [150, 180, 210], 1., .8, 16384, .5, .07)
        if actual != expected:
            raise RuntimeError('Pinned upstream CRD config differs from locked protocol')
    student, teacher = resnet8x4(num_classes=100), resnet32x4(num_classes=100)
    if not debug:
        # Official teacher weights only; weights_only=True avoids unrestricted pickle loading.
        teacher.load_state_dict(load_teacher_weights(teacher_path), strict=True)
    teacher.requires_grad_(False).eval()
    model = (DebugCRD if debug else CRD)(student, teacher, cfg, num_data=16 if debug else 50000).to(device)
    model.teacher.eval()
    optimizer = DistillationOrientedTrainer(model.get_learnable_parameters(), lr=common['lr'],
                  momentum=.85, momentum_kd=.95, weight_decay=common['weight_decay'])
    return model, optimizer
