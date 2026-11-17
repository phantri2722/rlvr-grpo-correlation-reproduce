import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pilot_gate import bootstrap_icc, icc_binary
from verifier_icc import analyze, load_groups, load_labels, summary


class VerifierICCChecks(unittest.TestCase):
    def test_invalid_or_duplicate_labels_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'labels.csv'
            path.write_text('group_id,cid,correctness\ng,0,1\ng,0,0\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_labels(path)
            path.write_text('group_id,cid,correctness\ng,0,2\n')
            with self.assertRaisesRegex(ValueError, 'Correctness'):
                load_labels(path)

    def test_incomplete_verdict_group_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'verdicts.jsonl'
            row = {'group_id':'g','cid':0,'prompt_id':'p','model':'m',
                   'verdicts':{name:1 for name in ['strict','loose','numeric','flex']}}
            path.write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError, 'all eight'):
                load_groups([path])

    def test_bootstrap_matches_existing_estimator(self):
        rng = random.Random(11)
        counts = [rng.randrange(9) for _ in range(50)]
        result = summary(counts, 40, 7)
        groups = [[1] * c + [0] * (8-c) for c in counts]
        self.assertAlmostEqual(result['icc'], icc_binary(groups)[0])
        for a, b in zip(result['ci95'], bootstrap_icc(groups, 40, 7)):
            self.assertAlmostEqual(a, b)

    def test_complement_preserves_icc(self):
        counts = [0, 1, 2, 3, 4, 5, 6, 7, 8] * 3
        self.assertAlmostEqual(summary(counts, 20, 7)['icc'], summary([8-c for c in counts], 20, 7)['icc'])

    def test_constant_and_sparse_bootstraps(self):
        self.assertIsNone(summary([0] * 20, 40, 7)['icc'])
        sparse = summary([0] * 18 + [3, 5], 100, 7)
        self.assertGreater(sparse['bootstrap_undefined'], 0)
        self.assertEqual(sparse['bootstrap_defined'] + sparse['bootstrap_undefined'], 100)

    def test_labels_change_estimand_and_missing_is_not_wrong(self):
        groups, labels = {}, {}
        for i in range(20):
            gid = str(i)
            groups[gid] = {}
            for cid in range(8):
                groups[gid][cid] = {'primary_cat':'small_numeric', 'verdicts':{'strict':1, 'loose':1, 'numeric':None if i == 0 else 1, 'flex':1}}
                labels[gid,cid] = int(i >= 10)
        with contextlib.redirect_stdout(io.StringIO()):
            judgments = analyze(groups, n_boot=20)
            errors = analyze(groups, labels, n_boot=20)
        self.assertEqual(judgments['measurement'], 'verifier_judgment')
        self.assertIsNone(judgments['verifiers']['strict']['icc'])
        self.assertEqual(errors['measurement'], 'verifier_error')
        self.assertEqual(errors['verifiers']['strict']['icc'], 1)
        self.assertEqual(errors['verifiers']['numeric']['n_groups'], 19)
        self.assertEqual(errors['verifiers']['numeric']['excluded_groups'], {'inapplicable_verdict':1})
        del labels['1',0]
        with contextlib.redirect_stdout(io.StringIO()):
            partial = analyze(groups, labels, n_boot=20)
        self.assertEqual(partial['verifiers']['strict']['n_groups'], 19)
        self.assertEqual(partial['common_support']['strict']['n_groups'], 18)


if __name__ == '__main__':
    unittest.main()
