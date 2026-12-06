"""Local checks; add --integration to exercise DuckDB and the CPU baseline."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import pandas as pd
from duplicates import screen
from integrity import atomic_json, dataset_id, sha256
from qwen import subset, codebook


class CoreTests(unittest.TestCase):
    def test_nested_subsets(self):
        frame = pd.DataFrame({'complaint_id': [str(i) for i in range(300)],
                              'product': ['A']*200+['B']*100})
        small = subset(frame, 40)
        large = subset(frame, 120)
        self.assertEqual(small.complaint_id.tolist(), large.complaint_id.iloc[:40].tolist())
        self.assertEqual(set(small['product']), {'A', 'B'})
        self.assertEqual(codebook(['A','B']), {'01':'A','02':'B'})
        with self.assertRaises(ValueError):
            subset(frame, 301)

    def test_cross_split_screen(self):
        text = ' '.join(f'word{i}' for i in range(120))
        frame = pd.DataFrame({'narrative': [text, text+' extra', 'different short complaint'],
                              'split': ['train','test','test']})
        clean, counts = screen(frame)
        self.assertEqual(len(clean), 2)
        self.assertEqual(counts, {'test':1})

    def test_manifest_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'train.jsonl').write_text('original')
            atomic_json(path/'manifest.json', {'files': {'train.jsonl':sha256(path/'train.jsonl')}})
            self.assertTrue(dataset_id(path))
            (path/'train.jsonl').write_text('modified')
            with self.assertRaises(RuntimeError):
                dataset_id(path)


def integration():
    import duckdb
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ['prepare.py','baseline.py','metrics.py','integrity.py','duplicates.py','olap.sql']:
            shutil.copy2(source/name, root/name)
        rows = []
        for split, date, count in [('train','2025-03-01',130),('validation','2025-07-01',35),('test','2025-11-01',35)]:
            for label, phrase in [('Credit card','card charge payment'),('Mortgage','home escrow mortgage')]:
                for i in range(count):
                    cid = str(len(rows)+1)
                    rows.append({'Complaint ID':cid,'Date received':date,'Product':label,
                                 'Consumer complaint narrative':f'{phrase} unique record {cid} event {cid} detail {cid}', 'State':'GA'})
        # A duplicate in the later split and an invalid record.
        rows.append(dict(rows[0], **{'Complaint ID':'9000','Date received':'2025-11-03'}))
        rows.append(dict(rows[1], **{'Complaint ID':'9001','Consumer complaint narrative':''}))
        with zipfile.ZipFile(root/'fixture.zip','w') as z:
            z.writestr('fixture.csv',pd.DataFrame(rows).to_csv(index=False))
        def run(*args):
            subprocess.run([sys.executable,*args],cwd=root,check=True)
        run('prepare.py','--input','fixture.zip','--sizes','200','50','50')
        audit=json.loads((root/'results/audit.json').read_text())
        assert audit['missing_or_invalid']==1 and audit['after_id_and_text_dedup']==400
        assert sum(audit[s]['n'] for s in ('train','validation','test'))==300
        with duckdb.connect(str(root/'data/complaints.duckdb'),read_only=True) as con:
            assert con.execute('SELECT count(*) FROM fact_complaint').fetchone()[0]==300
            statements = con.extract_statements((root/'olap.sql').read_text())
            assert len(statements) == 5, "Expected five OLAP queries"
            for i, stmt in enumerate(statements, 1):
                print(f"Testing OLAP query {i}/5", flush=True)
                rows = con.execute(stmt.query).fetchall()
                assert rows, f"OLAP query {i} returned no rows"
            print("All OLAP queries passed.")
        run('baseline.py')
        run('baseline.py','--final')
        assert json.loads((root/'results/tfidf_test.json').read_text())['n']==50
        print('Integration test passed (synthetic data only).')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--integration',action='store_true'); a=p.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CoreTests))
    if not result.wasSuccessful(): sys.exit(1)
    if a.integration: integration()
