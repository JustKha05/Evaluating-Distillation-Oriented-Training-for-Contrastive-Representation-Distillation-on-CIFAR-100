"""Scalar-only, checkpointable Welford statistics; population std across steps."""
import math


class Streaming:
    def __init__(self):
        self.stats = {}
        self.negative = self.small = self.large = self.zero = 0

    def update(self, values):
        keys = ('cosine', 'stability', 'delta', 'mu_ce', 'mu_crd', 'grad_norm')
        # Validate first so a bad sample never partially mutates statistics.
        for key in keys:
            value = values.get(key)
            if value is not None and not math.isfinite(value):
                raise FloatingPointError('Nonfinite diagnostic: ' + key)
        for key in keys:
            value = values.get(key)
            if value is None:
                continue
            s = self.stats.setdefault(key, dict(n=0, mean=0., m2=0., min=value, max=value))
            s['n'] += 1
            difference = value - s['mean']
            s['mean'] += difference / s['n']
            s['m2'] += difference * (value - s['mean'])
            s['min'], s['max'] = min(s['min'], value), max(s['max'], value)
        self.negative += values.get('cosine') is not None and values['cosine'] < 0
        self.small += values.get('delta') is not None and values['delta'] <= .005
        self.large += values.get('delta') is not None and values['delta'] >= .045
        self.zero += values.get('grad_norm') is not None and values['grad_norm'] <= 1e-12

    def summary(self):
        result = {}
        for key in ('cosine', 'stability', 'delta', 'mu_ce', 'mu_crd', 'grad_norm'):
            s = self.stats.get(key)
            result[key] = None if s is None else dict(count=s['n'], mean=s['mean'],
                std=math.sqrt(max(0., s['m2'] / s['n'])), min=s['min'], max=s['max'])
        def fraction(count, key):
            return count / self.stats[key]['n'] if key in self.stats else None
        result.update(cosine_negative_fraction=fraction(self.negative, 'cosine'),
                      delta_small_fraction=fraction(self.small, 'delta'),
                      delta_large_fraction=fraction(self.large, 'delta'),
                      near_zero_gradient_count=self.zero,
                      monitor_count=self.stats.get('grad_norm', {}).get('n', 0))
        return result

    def state_dict(self):
        import copy
        return copy.deepcopy(vars(self))

    def load_state_dict(self, state):
        import copy
        self.__dict__.update(copy.deepcopy(state))


def trace_due(step, first=150, every=100):
    return step <= first or step % every == 0
