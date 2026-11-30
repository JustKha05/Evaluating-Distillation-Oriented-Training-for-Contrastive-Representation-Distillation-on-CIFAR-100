import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import run_full_t4_unlimited as launcher
from tools import full_independent_t4 as trainer
from tools import diagnose_buffer_utility_v2 as budgets
from research import runtime as rt


class UnlimitedTests(unittest.TestCase):
    def test_wall_limit_disabled_and_restored_with_operational_metadata(self):
        original=budgets.Budget;writer=rt.atomic_json
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            path=Path(tmp)/'status.json'
            def fake(args):
                b=budgets.Budget(5400);b.begin-=1000000;b.check()
                self.assertEqual(b.seconds,float('inf'))
                rt.atomic_json(dict(status='complete'),path)
            with patch.object(trainer,'run',side_effect=fake):launcher.run(None)
            import json
            self.assertIsNone(json.loads(path.read_text())['runtime_wall_limit_seconds'])
        self.assertIs(budgets.Budget,original);self.assertIs(rt.atomic_json,writer)

    def test_exception_still_restores_shared_state(self):
        original=budgets.Budget;writer=rt.atomic_json
        with contextlib.redirect_stdout(io.StringIO()),patch.object(trainer,'run',side_effect=RuntimeError('fixture')):
            with self.assertRaises(RuntimeError):launcher.run(None)
        self.assertIs(budgets.Budget,original);self.assertIs(rt.atomic_json,writer)

    def test_checkpoint_from_capped_runner_resumes_without_identity_change(self):
        from tools.full_independent import parser,read,summarize
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            p=Path(tmp);name='D_K4096_s42_run1'
            common=['--debug','--K','4096','--local',str(p/'local'/name),'--durable',str(p/'drive'/name)]
            trainer.run(parser().parse_args(['start',*common,'--stop-after','1']))
            before=read(p/'drive'/name/'run.json')
            launcher.run(parser().parse_args(['resume',*common,'--stop-after','2','--trusted-project-checkpoint']))
            self.assertEqual(before,read(p/'drive'/name/'run.json'))
            self.assertEqual(summarize(p/'drive'/name)['completed_epoch'],2)
            self.assertIsNone(read(p/'drive'/name/'status.json')['runtime_wall_limit_seconds'])


if __name__=='__main__':unittest.main()
