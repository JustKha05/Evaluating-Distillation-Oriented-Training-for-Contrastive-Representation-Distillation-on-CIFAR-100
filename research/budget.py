"""Display separate 6-run/9-run budgets from a pilot report; never trains."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot-report',required=True,type=Path)
    a=p.parse_args()
    budgets=json.loads((a.pilot_report/'budget.json').read_text(encoding='utf-8'))
    print(json.dumps(budgets,indent=2,allow_nan=False))
    print('Train + measured checkpoint I/O, buffer 30% once. Add unmeasured setup/evaluation separately; do not add invocation time again.')


if __name__=='__main__': main()
