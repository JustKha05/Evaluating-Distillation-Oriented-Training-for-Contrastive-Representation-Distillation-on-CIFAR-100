"""Audited and corrected from the supplied starter controller (see docs/AUDIT.md)."""
import math
import torch


class StabilityController:
    def __init__(self, delta_max=.05, rho=.9, beta=.9, warmup_steps=100):
        if not (0 <= delta_max < .1 and 0 <= rho < 1 and 0 <= beta < 1):
            raise ValueError('Invalid controller settings')
        if not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError('warmup_steps must be a nonnegative integer')
        self.delta_max, self.rho, self.beta = delta_max, rho, beta
        self.warmup_steps = warmup_steps
        self.reference = None
        self.score = 0.
        self.steps = 0
        self.last = dict(cosine=0., score=0., delta=delta_max)

    @torch.no_grad()
    def observe(self, gradient):
        if gradient is None:
            raise RuntimeError('Monitored tensor has no CRD gradient')
        g = gradient.detach().float().flatten()
        if not torch.isfinite(g).all():
            raise FloatingPointError('Non-finite monitored CRD gradient')
        norm = torch.linalg.vector_norm(g)
        if not torch.isfinite(norm):
            raise FloatingPointError('Gradient norm overflow')
        unit = torch.zeros_like(g) if norm <= 1e-12 else g / norm
        cosine = 0.
        if self.reference is not None:
            if self.reference.shape != g.shape:
                raise ValueError('Monitored tensor shape changed')
            refnorm = self.reference.norm()
            if norm > 1e-12 and refnorm > 1e-12:
                cosine = float((torch.dot(unit, self.reference) / refnorm).clamp(-1, 1))
        # Missing reference means h_0=0. Zero gradient means u_t=0 and decays history.
        # Always compute cosine BEFORE changing history.
        if self.reference is None:
            self.reference = torch.zeros_like(unit)
        self.reference.mul_(self.rho).add_(unit, alpha=1 - self.rho)
        self.score = self.beta * self.score + (1 - self.beta) * max(0., cosine)
        self.steps += 1
        delta = self.delta_max if self.steps <= self.warmup_steps else self.delta_max * self.score
        momenta(delta)
        self.last = dict(cosine=cosine, score=self.score, delta=delta, grad_norm=float(norm))
        return delta

    def state_dict(self):
        return dict(reference=None if self.reference is None else self.reference.detach().clone(),
                    score=self.score, steps=self.steps, last=dict(self.last),
                    settings=(self.delta_max, self.rho, self.beta, self.warmup_steps))

    def load_state_dict(self, state, device='cpu'):
        if tuple(state['settings']) != (self.delta_max, self.rho, self.beta, self.warmup_steps):
            raise ValueError('Controller settings mismatch')
        self.reference = None if state['reference'] is None else state['reference'].to(device).clone()
        self.score, self.steps, self.last = state['score'], state['steps'], dict(state['last'])
        if not math.isfinite(self.score) or not 0 <= self.score <= 1 or self.steps < 0:
            raise ValueError('Corrupt controller state')
        if self.reference is not None and not torch.isfinite(self.reference).all():
            raise ValueError('Corrupt reference')


def momenta(delta):
    ce, crd = .9 - delta, .9 + delta
    if not all(math.isfinite(m) and 0 <= m < 1 for m in (ce, crd)):
        raise ValueError('Momentum must lie in [0,1)')
    return ce, crd


def scheduled_delta(epoch, batch_id, batches, delta_max=.05, ramp_epochs=20):
    # First step is 0; boundary at the start of epoch 21 is delta_max.
    return delta_max * min(1., ((epoch - 1) + batch_id / batches) / ramp_epochs)
