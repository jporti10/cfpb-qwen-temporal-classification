import time, json, argparse
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from metrics import read, save, ROOT, RESULTS, DATA
from integrity import dataset_id, atomic_json

def main():
    p=argparse.ArgumentParser(); p.add_argument('--final',action='store_true',help='Score test only after all configurations are frozen'); a=p.parse_args()
    dsid=dataset_id(DATA); path=ROOT/'models'/'tfidf.joblib'; path.parent.mkdir(exist_ok=True); meta=path.with_suffix('.json')
    if a.final:
        if json.loads(meta.read_text())['dataset_id']!=dsid: raise RuntimeError('Model dataset mismatch')
        model=joblib.load(path); te=read('test'); start=time.perf_counter(); pred=model.predict(te.narrative); save('tfidf_test',te,pred,{'inference_seconds':time.perf_counter()-start}); return
    tr=read('train'); va=read('validation')
    if (RESULTS/'tfidf_test.json').exists(): raise RuntimeError('Final test already scored; do not retune after test evaluation')
    best=-1
    for weight in [None,'balanced']:
        start=time.perf_counter(); m=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True)),('lr',LogisticRegression(max_iter=1000,C=1.0,class_weight=weight,random_state=7050))]); m.fit(tr.narrative,tr['product']); dur=time.perf_counter()-start
        result=save(f'tfidf_val_{weight or "unweighted"}',va,m.predict(va.narrative),{'training_seconds':dur,'class_weight':weight,'training_n':len(tr)})
        if result['macro_f1']>best:
            best=result['macro_f1']; tmp=path.with_suffix('.tmp'); joblib.dump(m,tmp); tmp.replace(path)
            atomic_json(meta,{'dataset_id':dsid,'class_weight':weight,'validation_macro_f1':best})
    print('Selected validation macro-F1:',best)
if __name__=='__main__': main()
