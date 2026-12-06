"""Reproduce exploratory analyses from a complete experimental workspace. CPU only."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch

p=argparse.ArgumentParser();p.add_argument('project',type=Path);p.add_argument('--out',type=Path,default=Path('analysis_generated'));a=p.parse_args();root=a.project;out=a.out;tab=out/'tables';fig=out/'figures';tab.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
models=['tfidf','prompted','lora_2k','lora_10k']; names=['TF-IDF','Prompted','LoRA 2K','LoRA 10K']; splits=['train','validation','test']; labels=json.loads((root/'data/labels.json').read_text()); short=['Checking/savings','Credit card','Credit reporting','Debt collection','Debt management','Money transfer','Mortgage','Personal/payday loans','Prepaid card','Student loan','Vehicle loan']; invalid='__INVALID__'
manifest=json.loads((root/'data/manifest.json').read_text()); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); dsid=sha(root/'data/manifest.json'); assert all(sha(root/'data'/n)==h for n,h in manifest['files'].items()); assert sha(root/'data/complaints.duckdb')==manifest['warehouse_sha256'];assert sha(root/'results/audit.json')==manifest['audit_sha256']; assert all(sha(root/'data/raw'/s['name'])==s['sha256'] for s in manifest['sources'])
D={s:pd.read_json(root/f'data/{s}.jsonl',lines=True,dtype={'complaint_id':str}) for s in splits}; allids=pd.concat([d.complaint_id for d in D.values()]);assert allids.is_unique
for d in D.values(): d['words']=d.narrative.str.split().str.len();d['characters']=d.narrative.str.len()
L=pd.concat([d[['product','words','characters']].assign(split=s) for s,d in D.items()]);L.groupby('split')[['words','characters']].describe(percentiles=[.25,.5,.75,.9,.95,.99]).to_csv(tab/'length_summary.csv'); L.groupby(['split','product'])[['words','characters']].describe(percentiles=[.5,.95]).to_csv(tab/'length_by_class.csv'); counts=pd.crosstab(L['product'],L['split']).reindex(index=labels,columns=splits);shares=counts/counts.sum();counts.to_csv(tab/'class_counts.csv');shares.to_csv(tab/'class_shares.csv');pop=pd.read_csv(root/'results/population_counts.csv').pivot(index='product',columns='split',values='n').reindex(index=labels,columns=splits); (pop/pop.sum()).to_csv(tab/'population_class_shares.csv')
T=D['test'].set_index('complaint_id'); paired=pd.DataFrame({'actual':T['product']}); records=[]; pc={}; monthly={}; val=[]
for m in models:
    for split in ['validation','test']:
        stem='tfidf_val_balanced' if m=='tfidf' and split=='validation' else f'{m}_{split}'
        data=D[split].set_index('complaint_id'); pred=pd.read_csv(root/f'results/{stem}_predictions.csv',dtype={'complaint_id':str}).set_index('complaint_id'); j=json.loads((root/f'results/{stem}.json').read_text());assert pred.index.equals(data.index) and pred['product'].equals(data['product']); assert j['dataset_id']==dsid; y=data['product']; z=pred.prediction; acc=accuracy_score(y,z); f=f1_score(y,z,labels=labels,average='macro',zero_division=0); assert np.isclose(acc,j['accuracy']) and np.isclose(f,j['macro_f1']); records.append(dict(model=m,split=split,n=len(y),accuracy=acc,macro_f1=f,invalid=int((z==invalid).sum())))
        if split=='test':
            paired[m]=z;pc[m]=[j['per_class'][l]['f1-score'] for l in labels]; monthly[m]=pd.read_csv(root/f'results/{stem}_monthly.csv');
            assert np.array_equal(confusion_matrix(y,z,labels=labels+[invalid]),pd.read_csv(root/f'results/{stem}_confusion.csv',index_col=0).values)
R=pd.DataFrame(records);R.to_csv(tab/'model_comparison.csv',index=False); pd.DataFrame(pc,index=labels).to_csv(tab/'per_class_f1.csv');pd.concat([x.assign(model=m) for m,x in monthly.items()]).to_csv(tab/'monthly.csv',index=False)
train_sets={m:pd.read_csv(root/f'models/{m}/training_ids.csv',dtype=str).complaint_id for m in ['lora_2k','lora_10k']}; assert set(train_sets['lora_2k'])<=set(train_sets['lora_10k'])<=set(D['train'].complaint_id); assert all(len(x)==x.nunique() for x in train_sets.values());
for m,x in train_sets.items(): assert hashlib.sha256('\n'.join(x).encode()).hexdigest()==json.loads((root/f'models/{m}/training_summary.json').read_text())['config']['ids_sha256']
A=paired.tfidf==paired.actual;B=paired.lora_10k==paired.actual; lr_only=int((A&~B).sum()); lora_only=int((~A&B).sum()); both=int((A&B).sum()); neither=int((~A&~B).sum());
# Paired ordinary bootstrap: resample joint observed (truth, LR, LoRA) triplets.
enc={x:i for i,x in enumerate(labels+[invalid])}; trip=np.array([[enc[x] for x in paired[c]] for c in ['actual','tfidf','lora_10k']]).T; uniq, cnt=np.unique(trip,axis=0,return_counts=True);rng=np.random.default_rng(7050); reps=rng.multinomial(len(trip),cnt/len(trip),size=10000); K=len(labels)+1
scores=[]
for j in [1,2]:
    mat=np.zeros((len(uniq),K*K));mat[np.arange(len(uniq)),uniq[:,0]*K+uniq[:,j]]=1; C=(reps@mat).reshape(-1,K,K); diag=np.diagonal(C,axis1=1,axis2=2); denom=C.sum(axis=1)+C.sum(axis=2); ff=np.divide(2*diag,denom,out=np.zeros_like(diag),where=denom!=0)[:,:-1].mean(axis=1); scores.append((diag.sum(axis=1)/len(trip),ff))
summary={'dataset_id':dsid,'verified_manifest_files_and_sources':True,'verified_validation_and_test_alignment_and_metrics':True,'nested_training_subsets':True,'paired':{'both_correct':both,'tfidf_only_correct':lr_only,'lora_10k_only_correct':lora_only,'both_incorrect':neither,'mcnemar_exact_p':binomtest(lora_only,lr_only+lora_only,.5).pvalue,'bootstrap_replicates':10000,'seed':7050,'accuracy_difference_lora_minus_tfidf_ci95':np.quantile(scores[1][0]-scores[0][0],[.025,.975]).tolist(),'macro_f1_difference_lora_minus_tfidf_ci95':np.quantile(scores[1][1]-scores[0][1],[.025,.975]).tolist()},'prompted_loan_predictions':int(paired.prompted.str.startswith('Payday loan').sum()),'narrative_length_unit':'whitespace-delimited words; not model tokens','font':'Liberation Serif (Times-compatible fallback)'}; (tab/'verification_and_statistics.json').write_text(json.dumps(summary,indent=2))
# Descriptive performance by narrative-length bins (not a causal truncation analysis).
bins=[0,100,200,400,800,np.inf]; lengthbin=pd.cut(T.words,bins,right=True); lengthrows=[]
for b in lengthbin.cat.categories:
    mask=lengthbin==b
    for m in models:
        y=paired.loc[mask,'actual'];z=paired.loc[mask,m];lengthrows.append({'word_bin':str(b),'model':m,'n':len(y),'accuracy':accuracy_score(y,z),'macro_f1':f1_score(y,z,labels=labels,average='macro',zero_division=0)})
pd.DataFrame(lengthrows).to_csv(tab/'length_bin_performance.csv',index=False)
# Keep reviewed examples anonymous: no raw narratives or complaint IDs exported.
masks=[('TF-IDF only',A&~B),('LoRA only',~A&B),('Both wrong',~A&~B),('Debt management',(paired.actual=='Debt or credit management')&~B),('Student loan',(paired.actual=='Student loan')&~B),('Prompted loan error',paired.prompted.str.startswith('Payday loan')&~paired.actual.str.startswith('Payday loan'))];used=set(); rows=[]
for reason,mask in masks:
    e=paired[mask & ~paired.index.isin(used)].sample(3,random_state=7050);used.update(e.index)
    for idx,row in e.iterrows():rows.append({'case':len(rows)+1,'selection':reason,**row.to_dict(),'words':int(T.loc[idx,'words'])})
pd.DataFrame(rows).to_csv(tab/'review_cases.csv',index=False)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':8,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.6,'lines.linewidth':1.1,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':600})
def save(f,name):
    for ext in ['pdf','svg','png']:f.savefig(fig/f'{name}.{ext}',bbox_inches='tight',pad_inches=.035)
    plt.close(f)
def setup(w=3.5,h=2.3):
    f,ax=plt.subplots(figsize=(w,h),layout='constrained');ax.spines[['top','right']].set_visible(False);return f,ax
colors=['#202020','#8a8a8a','#577b9b','#b06335'];styles=['-','--','-.',':'];marks=['o','s','^','D']
f,ax=setup();x=np.arange(4);r=R[R.split=='test'].set_index('model').loc[models];ax.bar(x-.18,r.accuracy,.36,color='0.30',edgecolor='black',linewidth=.5,label='Accuracy');ax.bar(x+.18,r.macro_f1,.36,color='0.85',edgecolor='black',linewidth=.5,hatch='//',label='Macro-F1');ax.set(xticks=x,xticklabels=names,ylabel='Score',ylim=(0,1));ax.legend(loc='upper center',ncol=2,frameon=False);save(f,'01_test_comparison')
f,ax=setup();
for i,m in enumerate(models):ax.plot(np.arange(4),monthly[m].macro_f1_present_classes,color=colors[i],ls=styles[i],marker=marks[i],ms=3,label=names[i]);
ax.set(xticks=np.arange(4),xticklabels=['Sep.','Oct.','Nov.','Dec.'],ylabel='Macro-F1',xlabel='Month (2025)',ylim=(0,.8));ax.legend(ncol=2,frameon=False,loc='lower right');save(f,'02_monthly_macro_f1')
f,ax=setup(7.1,3.25);x=np.arange(11);w=.25
for i,s in enumerate(splits):ax.bar(x+(i-1)*w,shares[s]*100,w,label=s.capitalize(),color=['.25','.55','.85'][i],edgecolor='black',linewidth=.4,hatch=['','//','..'][i]);
ax.set(xticks=x,xticklabels=short,ylabel='Share of split (%)');ax.tick_params(axis='x',labelrotation=38);ax.legend(frameon=False,ncol=3);save(f,'03_class_distribution')
f,ax=setup();
for i,s in enumerate(splits):
    v=np.sort(D[s].words);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=colors[i],ls=styles[i],label=s.capitalize());
ax.set(xscale='log',xlabel='Narrative length (words)',ylabel='Cumulative fraction',ylim=(0,1.02));ax.legend(frameon=False,loc='lower right');save(f,'04_narrative_length_ecdf')
f,ax=setup(5.2,3.7);x=np.arange(11);ax.barh(x-.18,pc['tfidf'],.36,color='.3',label='TF-IDF');ax.barh(x+.18,pc['lora_10k'],.36,color='.83',edgecolor='black',linewidth=.4,hatch='//',label='LoRA 10K');ax.set(yticks=x,yticklabels=short,xlabel='Class F1-score',xlim=(0,1));ax.invert_yaxis();ax.legend(frameon=False,loc='lower right');save(f,'05_per_class_f1')
f,axs=plt.subplots(1,2,figsize=(7.1,3.7),layout='constrained');
for ax,m,title in zip(axs,['tfidf','lora_10k'],['(a) TF-IDF','(b) LoRA 10K']):
    C=confusion_matrix(paired.actual,paired[m],labels=labels);C=C/C.sum(axis=1,keepdims=True);im=ax.imshow(C,vmin=0,vmax=1,cmap='Greys');ax.set(title=title,xticks=range(11),yticks=range(11),xticklabels=[f'{i:02}' for i in range(1,12)],yticklabels=[f'{i:02}' for i in range(1,12)],xlabel='Predicted class',ylabel='Recorded class');
    for i in range(11):
        for j in range(11):
            if C[i,j]>=.1:ax.text(j,i,f'{C[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if C[i,j]>.55 else 'black')
f.colorbar(im,ax=axs,shrink=.75,label='Fraction of recorded class');save(f,'06_normalized_confusion')
f,ax=setup();
for i,m in enumerate(['lora_2k','lora_10k']):
    state=max((root/'models'/m).glob('checkpoint-*/trainer_state.json'),key=lambda p:int(p.parent.name.split('-')[-1]));logs=pd.DataFrame(json.loads(state.read_text())['log_history']);logs=logs.dropna(subset=['loss']);ax.plot(logs.step,logs.loss,color=colors[i],ls=styles[i],label=['LoRA 2K','LoRA 10K'][i]);logs[['step','loss']].to_csv(tab/f'{m}_training_loss.csv',index=False)
ax.set(xlabel='Optimizer step',ylabel='Training loss');ax.legend(frameon=False);save(f,'07_training_loss')
f,ax=setup();times=[json.loads((root/f'results/{m}_test.json').read_text()).get('inference_seconds' if m=='tfidf' else 'inference_seconds_this_session') for m in models];ax.barh(range(4),times,color='.55',edgecolor='black',linewidth=.5);ax.set(xscale='log',yticks=range(4),yticklabels=names,xlabel='Inference time (s; log scale)',xlim=(1,700));ax.invert_yaxis();
for i,v in enumerate(times):ax.text(v*1.07,i,f'{v:.1f}',va='center',fontsize=8)
save(f,'08_inference_runtime')
# Data pipeline, an explicit schematic based on the implemented code.
f,ax=plt.subplots(figsize=(7.1,2.05));ax.set_xlim(0,7.1);ax.set_ylim(0,2.05);ax.axis('off')
items=[(.05,1.15,1.25,.65,'CFPB archives\n5.44M rows'),(1.53,1.15,1.25,.65,'ETL and\ndeduplication'),(3.01,1.15,1.25,.65,'DuckDB mart\n39,719 records'),(4.49,1.15,1.25,.65,'Temporal\npartitions'),(5.97,1.15,1.08,.65,'Held-out\nevaluation'),(3.01,.15,1.25,.65,'OLAP\nsummaries'),(4.49,.15,1.25,.65,'TF-IDF / Qwen\nclassification')]
for x,y,w,h,t in items:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='square,pad=0',facecolor='white',edgecolor='black',linewidth=.7));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8)
for x1,y1,x2,y2 in [(1.3,1.475,1.53,1.475),(2.78,1.475,3.01,1.475),(4.26,1.475,4.49,1.475),(3.635,1.15,3.635,.8),(5.115,1.15,5.115,.8),(5.74,.475,6.51,1.15)]:ax.annotate('',(x2,y2),(x1,y1),arrowprops={'arrowstyle':'->','lw':.7});
save(f,'09_pipeline')
print(json.dumps(summary,indent=2)); print('class shares\n',shares.to_string()); print('length bins\n',pd.DataFrame(lengthrows).to_string(index=False))
# Dimensional schema as implemented (logical links, not asserted SQL FK constraints).
f,ax=plt.subplots(figsize=(7.1,3.3));ax.set_xlim(0,7.1);ax.set_ylim(0,3.3);ax.axis('off')
def table(x,y,w,head,fields):
    h=.28+.24*len(fields);ax.add_patch(plt.Rectangle((x,y),w,h,facecolor='white',edgecolor='black',linewidth=.7));ax.add_patch(plt.Rectangle((x,y+h-.28),w,.28,facecolor='.88',edgecolor='black',linewidth=.7));ax.text(x+w/2,y+h-.14,head,ha='center',va='center',weight='bold');
    for i,s in enumerate(fields):ax.text(x+.09,y+h-.42-i*.24,s,va='center',fontsize=8)
    return h
h=table(2.46,.38,2.2,'fact_complaint',['complaint_id','date_key','product_key','state_key','split, narrative','text_hash, source','narrative_chars','complaint_count']);table(.08,1.78,1.82,'dim_date',['date_key','yr, qtr, mo']);table(.08,.45,1.82,'dim_product',['product_key','product']);table(5.22,1.08,1.8,'dim_state',['state_key','state']);
for x,y,u,v in [(1.9,2.1,2.46,2.06),(1.9,.76,2.46,1.83),(5.22,1.4,4.66,1.59)]:ax.annotate('',(u,v),(x,y),arrowprops={'arrowstyle':'->','lw':.75})
ax.text(3.55,.12,'Logical dimensional joins; one fact row per retained complaint.',ha='center',fontsize=8);save(f,'10_dimensional_schema')
# Filtering stages, with a log axis to retain readable labels across orders of magnitude.
audit=json.loads((root/'results/audit.json').read_text());f,ax=setup(5.2,2.75);stages=['Source rows','Eligible narratives','Exact ID/text dedup.','Stratified sample','Final sample'];values=[audit['rows_read'],audit['eligible_before_dedup'],audit['after_id_and_text_dedup'],sum(len(d) for d in D.values())+sum(audit['near_duplicates_removed'].values()),sum(len(d) for d in D.values())];ax.barh(range(5),values,color='.65',edgecolor='black',linewidth=.5);ax.set(xscale='log',yticks=range(5),yticklabels=stages,xlabel='Records (log scale)',xlim=(1e4,2e7));ax.invert_yaxis();
for i,v in enumerate(values):ax.text(v*1.06,i,f'{v:,}',va='center',fontsize=8)
save(f,'11_dataset_filtering')
