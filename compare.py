"""Collect held-out metrics and verify that the evaluated records agree."""
import json
import pandas as pd
from metrics import RESULTS, DATA, read
from integrity import dataset_id


def main():
    names=['tfidf_test','prompted_test','lora_2k_test','lora_10k_test']
    dsid=dataset_id(DATA)
    test=read('test')
    rows=[]
    for name in names:
        p=RESULTS/f'{name}.json'
        if not p.exists():
            print('Missing:', name)
            continue
        m=json.loads(p.read_text())
        pred=pd.read_csv(RESULTS/f'{name}_predictions.csv',dtype={'complaint_id':str})
        if m['dataset_id']!=dsid or pred.complaint_id.tolist()!=test.complaint_id.tolist() or pred['product'].tolist()!=test['product'].tolist():
            raise RuntimeError(f'Incompatible evaluation: {name}')
        rows.append({'experiment':name,'n':m['n'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],'invalid':m['invalid']})
    if not rows: raise RuntimeError('No final test results')
    table=pd.DataFrame(rows)
    table.to_csv(RESULTS/'comparison.csv',index=False)
    print(table.to_string(index=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ax=table.set_index('experiment')[['accuracy','macro_f1']].plot.bar(rot=15,ylim=(0,1),figsize=(9,5))
    ax.set_ylabel('Score'); ax.figure.tight_layout(); ax.figure.savefig(RESULTS/'comparison.png',dpi=160); plt.close(ax.figure)


if __name__=='__main__': main()
