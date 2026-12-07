"""Standard-library tests: python -m unittest discover -s tests -p test_v1_reselect10_runner.py"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location('reselect', Path(__file__).resolve().parents[1]/'scripts/run_v1_reselect10.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class ReselectTests(unittest.TestCase):
    def test_frozen_cohort(self):
        manifest = runner.load(runner.MANIFEST)
        users = manifest['users']
        self.assertEqual(len(users), 10)
        self.assertEqual(len({u.split('_')[1] for u in users}), 10)
        self.assertTrue(all(len(v) == 2 for v in manifest['groups'].values()))
        cfg = runner.load(runner.CONFIG)
        self.assertEqual(set(k for k in cfg if not k.startswith('_')), set(users))

    def test_missing_data_blocks_training(self):
        with tempfile.TemporaryDirectory() as temp:
            users = runner.load(runner.MANIFEST)['users']
            self.assertEqual(len(runner.precheck(Path(temp), users)), 10)

    def test_archive_excludes_weights_and_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)/'run'; run.mkdir()
            for name in ['meta.json','metrics_by_user.csv','transformer.pkl','raw.csv','inference_result.csv']:
                (run/name).write_text('{}', encoding='utf-8')
            with zipfile.ZipFile(runner.package(run)) as archive:
                self.assertIn('meta.json',archive.namelist())
                self.assertIn('upload_manifest.json',archive.namelist())
                for name in ['transformer.pkl','raw.csv','inference_result.csv']:
                    self.assertNotIn(name,archive.namelist())

    def test_strict_boundary_and_root_fold_agreement(self):
        user='a_b'
        header='user_key,model,split,state_path,f1,tp,fp,fn,tn\n'
        row='a_b,ridge,test,power,0.9,9,1,1,9\n'
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fold=root/('loo_hold_'+user);fold.mkdir()
            (fold/'_DONE').touch()
            (fold/'meta.json').write_text(json.dumps(dict(test_users=[user],train_users=[],selected_model_by_validation='ridge')),encoding='utf-8')
            (root/'louo_deployed_state_summary.csv').write_text(header+row,encoding='utf-8')
            (fold/'metrics_deployed_state_by_user.csv').write_text(header+row,encoding='utf-8')
            self.assertFalse(runner.audit(root,[user],.9)['passed'])
            self.assertTrue(runner.audit(root,[user],.8)['passed'])
            (fold/'metrics_deployed_state_by_user.csv').write_text(header+row.replace('0.9,','0.8,'),encoding='utf-8')
            with self.assertRaises(ValueError):runner.audit(root,[user],.9)


if __name__ == '__main__':
    unittest.main()
