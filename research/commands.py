"""Print commands only. Never executes a matrix."""
import argparse
from .config import MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--optional', action='store_true', help='Also print schedule ablation (15 runs)')
    group.add_argument('--main-only', action='store_true', help='Print D/A only (6 runs)')
    a = p.parse_args()
    for seed in (42, 43, 44):
        modes = ('dot_fixed', 'adaptive') if a.main_only else ('dot_fixed', 'adaptive', 'neutral_fixed', 'warmup_neutral')
        if a.optional:
            modes += ('schedule',)
        for mode in modes:
            label = '# optional ' if mode == 'schedule' else ''
            print(f'{label}python -m research.train --mode {mode} --seed {seed} --output runs/{mode}_s{seed}')


if __name__ == '__main__':
    main()
