import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import full_independent_t4 as t4,full_independent as full


class T4Tests(unittest.TestCase):
    def test_recipe_preserved_and_gpu_namespace_separate(self):
        a=full.read(full.CONFIG);b=full.read(t4.CONFIG)
        self.assertEqual(b['expected_gpu'],'Tesla T4')
        for k in ('protocol','expected_gpu','output_namespace'):a.pop(k);b.pop(k)
        b.pop('hardware_note');self.assertEqual(a,b)

    def test_debug_start_resume_and_identity_restored(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);p='D_K4096_s42_run1';base=['--debug','--K','4096','--seed','42','--local',str(root/'local'/p),'--durable',str(root/'drive'/p)]
            t4.run(full.parser().parse_args(['start',*base,'--stop-after','1']))
            t4.run(full.parser().parse_args(['resume',*base,'--stop-after','2','--trusted-project-checkpoint']))
            meta=full.read(root/'drive'/p/'run.json');self.assertEqual(meta['spec']['expected_gpu'],'Tesla T4');self.assertEqual(meta['spec']['seed'],42)
            self.assertIn('tools/full_independent_t4.py',meta['identity']['files'])
            self.assertEqual(full.summarize(root/'drive'/p)['completed_epoch'],2)
            self.assertEqual(full.read(full.CONFIG)['expected_gpu'],'NVIDIA L4')

    def test_T4_namespace_refuses_L4_output_before_GPU_checks(self):
        a=full.parser().parse_args(['preflight','--K','4096','--local','/content/crd_full240/staticK_l4_v2/D_K4096_s42_run1','--durable','/content/drive/MyDrive/crd_full240/staticK_l4_v2/D_K4096_s42_run1'])
        with self.assertRaisesRegex(ValueError,'staticK_t4_v2'):t4.preflight(a,full.read(t4.CONFIG))


if __name__=='__main__':unittest.main()
