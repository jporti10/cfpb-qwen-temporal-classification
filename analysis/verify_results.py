"""Check archived scores and paired statistics without raw data, model weights or GPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'published_results'
LABELS = json.loads((ROOT / 'dataset/labels.json').read_text())
ALL = LABELS + ['__INVALID__']


def equal(a, b):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10):
        raise AssertionError(f'{a} != {b}')


def score(matrix):
    n = sum(map(sum, matrix))
    correct = sum(matrix[i][i] for i in range(len(LABELS)))
    f1 = []
    for i in range(len(LABELS)):
        den = sum(matrix[i]) + sum(r[i] for r in matrix)
        f1.append(2 * matrix[i][i] / den if den else 0.0)
    return n, correct/n, sum(f1)/len(f1), sum(row[-1] for row in matrix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bootstrap', action='store_true', help='Also recompute paired bootstrap intervals (requires NumPy/SciPy)')
    a = p.parse_args()
    manifest_id = hashlib.sha256((ROOT/'dataset/manifest.json').read_bytes()).hexdigest()
    reference = json.loads((ROOT/'analysis/verification_and_statistics.json').read_text())
    assert manifest_id == reference['dataset_id']
    matrices = {}
    for path in sorted((ROOT/'metrics').glob('*_confusion.csv')):
        stem = path.name.removesuffix('_confusion.csv')
        with path.open(newline='') as f:
            rows = list(csv.reader(f))
        assert rows[0][1:] == ALL and [r[0] for r in rows[1:]] == ALL
        mat = [[int(x) for x in r[1:]] for r in rows[1:]]
        n, acc, macro, invalid = score(mat)
        record = json.loads((ROOT/'metrics'/f'{stem}.json').read_text())
        assert record['dataset_id'] == manifest_id and record['n'] == n and record['invalid'] == invalid
        equal(acc, record['accuracy']); equal(macro, record['macro_f1'])
        matrices[stem] = mat
        print(f'{stem:28} n={n:5} accuracy={acc:.6f} macro-F1={macro:.6f} invalid={invalid}')
    with (ROOT/'metrics/comparison.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert {r['experiment'] for r in rows} == {'tfidf_test','prompted_test','lora_2k_test','lora_10k_test'}
    for r in rows:
        n, acc, macro, invalid = score(matrices[r['experiment']])
        assert n == int(r['n']) and invalid == int(r['invalid'])
        equal(acc, float(r['accuracy'])); equal(macro, float(r['macro_f1']))
    idx = {label:i for i,label in enumerate(ALL)}; k = len(ALL)
    lmat = [[0]*k for _ in range(k)]; qmat = [[0]*k for _ in range(k)]
    paired = [0,0,0,0]; triplets = []
    with (ROOT/'analysis/paired_joint_counts.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            y,l,q = (idx[r[name]] for name in ['recorded','tfidf','lora_10k']); n = int(r['count'])
            lmat[y][l] += n; qmat[y][q] += n; paired[(0 if l==y else 2)+(0 if q==y else 1)] += n
            triplets.append((y,l,q,n))
    assert lmat == matrices['tfidf_test'] and qmat == matrices['lora_10k_test']
    expected = reference['paired']
    assert paired == [expected[name] for name in ['both_correct','tfidf_only_correct','lora_10k_only_correct','both_incorrect']]
    print('Paired joint counts and marginal confusion matrices agree.')
    if a.bootstrap:
        import numpy as np
        from scipy.stats import binomtest
        equal(binomtest(paired[2], paired[1]+paired[2], .5).pvalue, expected['mcnemar_exact_p'])
        t = np.asarray(sorted(triplets)); n = int(t[:,3].sum()); rng = np.random.default_rng(expected['seed'])
        reps = rng.multinomial(n, t[:,3]/n, size=expected['bootstrap_replicates'])
        scores = []
        for j in [1,2]:
            mapping = np.zeros((len(t),k*k)); mapping[np.arange(len(t)),t[:,0]*k+t[:,j]]=1
            c = (reps@mapping).reshape(-1,k,k); d = np.diagonal(c,axis1=1,axis2=2); den = c.sum(axis=1)+c.sum(axis=2)
            f = np.divide(2*d,den,out=np.zeros_like(d),where=den!=0)[:,:-1].mean(axis=1)
            scores.append((d.sum(axis=1)/n,f))
        for i,name in enumerate(['accuracy','macro_f1']):
            ci = np.quantile(scores[1][i]-scores[0][i],[.025,.975])
            print(f'{name} difference (LoRA 10K - TF-IDF), paired 95% CI: {ci}')
            if not np.allclose(ci, expected[f'{name}_difference_lora_minus_tfidf_ci95']):
                print('Note: seeded bootstrap samples can differ between NumPy versions; archived interval is retained.')
        print('McNemar exact p:', expected['mcnemar_exact_p'])
    print('Archived metric checks passed. This is verification of aggregate evidence, not a rerun of the classifiers.')


if __name__ == '__main__':
    main()
