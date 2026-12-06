import json
from pathlib import Path
import pandas as pd
from integrity import atomic_json, dataset_id
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
ROOT=Path(__file__).resolve().parent; DATA=ROOT/'data'; RESULTS=ROOT/'results'
def labels(): return json.loads((DATA/'labels.json').read_text())
def read(split):
    frame=pd.read_json(DATA/f'{split}.jsonl',lines=True,dtype={'complaint_id':str},convert_dates=False)
    if frame.empty or frame.complaint_id.duplicated().any() or not set(frame['product']).issubset(labels()):
        raise ValueError(f'Invalid records in {split}')
    return frame
def save(name, frame, predictions, extra=None):
    RESULTS.mkdir(exist_ok=True); lab=labels(); y=frame['product'].tolist(); pred=list(predictions)
    if len(y)!=len(pred): raise ValueError('Prediction count mismatch')
    invalid='__INVALID__'; pred=[p if p in lab else invalid for p in pred]
    metrics={'n':len(y),'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=lab,average='macro',zero_division=0),'invalid':pred.count(invalid),'per_class':classification_report(y,pred,labels=lab,output_dict=True,zero_division=0)}
    metrics.update(extra or {}); metrics['dataset_id']=dataset_id(DATA)
    pd.DataFrame(confusion_matrix(y,pred,labels=lab+[invalid]),index=lab+[invalid],columns=lab+[invalid]).to_csv(RESULTS/f'{name}_confusion.csv')
    out=frame[['complaint_id','date_received','product']].copy(); out['prediction']=pred; out.to_csv(RESULTS/f'{name}_predictions.csv',index=False)
    out['month']=pd.to_datetime(out.date_received).dt.to_period('M').astype(str)
    by=[]
    for month,g in out.groupby('month'):
        supported=[l for l in lab if l in set(g['product'])]
        by.append({'month':month,'n':len(g),'accuracy':accuracy_score(g['product'],g.prediction),'macro_f1_present_classes':f1_score(g['product'],g.prediction,labels=supported,average='macro',zero_division=0),'n_present_classes':len(supported)})
    pd.DataFrame(by).to_csv(RESULTS/f'{name}_monthly.csv',index=False)
    atomic_json(RESULTS/f'{name}.json',metrics)
    print(name, 'accuracy',metrics['accuracy'],'macro F1',metrics['macro_f1'],'invalid',metrics['invalid'])
    return metrics
