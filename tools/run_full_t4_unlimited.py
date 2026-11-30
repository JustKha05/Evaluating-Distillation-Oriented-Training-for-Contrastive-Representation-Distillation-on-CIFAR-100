"""Operational wall-budget override; frozen training source/config remain unchanged."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def run(args):
    from tools import diagnose_buffer_utility_v2 as budgets
    from tools import full_independent_t4 as trainer
    from research import runtime as rt
    previous_budget,previous_json=budgets.Budget,rt.atomic_json
    class UnlimitedBudget(previous_budget):
        def __init__(self,seconds):
            super().__init__(float('inf'))
    def atomic_json(value,path):
        if Path(path).name=='status.json' or Path(path).name.startswith('invocation_'):
            value=dict(value,runtime_wall_limit_seconds=None,
                budget_note='90-minute config limit overridden for this invocation only; training/checkpoint protocol unchanged')
        return previous_json(value,path)
    try:
        budgets.Budget,rt.atomic_json=UnlimitedBudget,atomic_json
        print('T4: runtime wall limit DISABLED. Continue to epoch240 unless interrupted. Backup after every epoch remains enabled.',flush=True)
        return trainer.run(args)
    finally:budgets.Budget,rt.atomic_json=previous_budget,previous_json


if __name__=='__main__':
    from tools.full_independent import parser
    run(parser().parse_args())
