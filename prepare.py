"""Download official archives, audit, deduplicate, and create a dated data mart."""
import argparse, hashlib, json, re, zipfile, urllib.request, time, shutil
from integrity import sha256, atomic_json
from duplicates import screen
from pathlib import Path
import pandas as pd
import duckdb

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; RAW=DATA/'raw'; RESULTS=ROOT/'results'
URL='https://files.consumerfinance.gov/f/documents/'
MONTHS=['January_2025_through_February_2025','March_2025_through_April_2025','May_2025_through_June_2025','July_2025_through_August_2025','September_2025_through_October_2025','November_2025_through_December_2025']
SOURCES=[f'CCDB_Export_{i}_{m}.zip' for i,m in enumerate(MONTHS,9)]
COLS={'complaintid':'complaint_id','datereceived':'date_received','product':'product','consumercomplaintnarrative':'narrative','complaintwhathappened':'narrative','narrative':'narrative','state':'state'}
def key(s): return re.sub(r'[^a-z0-9]','',str(s).lower())
def norm(s): return ' '.join(re.findall(r'\w+',s.casefold()))
def fingerprint(s): return hashlib.sha256(norm(s).encode()).hexdigest()
def download():
    for name in SOURCES:
        p=RAW/name
        if p.exists() and zipfile.is_zipfile(p):
            print('Using cached',name,p.stat().st_size,flush=True)
            continue
        tmp=p.with_suffix('.part')
        for attempt in range(3):
            try:
                request=urllib.request.Request(URL+name)
                with urllib.request.urlopen(request,timeout=60) as response, tmp.open('wb') as f:
                    expected=response.headers.get('Content-Length')
                    shutil.copyfileobj(response,f,length=1024*1024)
                if expected and tmp.stat().st_size!=int(expected): raise IOError('Incomplete download')
                if not zipfile.is_zipfile(tmp): raise ValueError('Response is not a ZIP file')
                tmp.replace(p)
                break
            except (OSError,ValueError) as e:
                tmp.unlink(missing_ok=True)
                if attempt==2: raise RuntimeError(f'Download failed: {URL+name}. Use --input with downloaded files.') from e
                print(f'Retrying {name}: {e}',flush=True); time.sleep(2**attempt)
        print(name,p.stat().st_size,flush=True)
def frames(path):
    def csv_frames(f):
        yield from pd.read_csv(f, dtype=str, chunksize=30000, encoding='utf-8-sig', usecols=lambda c:key(c) in COLS, keep_default_na=False)
    if path.suffix.lower()=='.csv': yield from csv_frames(path); return
    with zipfile.ZipFile(path) as z:
        members=[n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX')]
        if not members: raise ValueError(f'No CSV in {path.name}; archive members: {z.namelist()[:20]}')
        for n in members:
            print('Reading',n,flush=True)
            with z.open(n) as f: yield from csv_frames(f)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--download',action='store_true'); p.add_argument('--input',nargs='+',type=Path); p.add_argument('--sizes',nargs=3,type=int,default=[30000,5000,5000]); a=p.parse_args()
    if min(a.sizes)<=0: p.error('Sample sizes must be positive')
    if a.download and a.input: p.error('Choose --download or --input')
    if (DATA/'manifest.json').exists(): p.error('Prepared dataset already exists. Keep it frozen; use a separate project directory for a new dataset.')
    RAW.mkdir(parents=True,exist_ok=True); RESULTS.mkdir(exist_ok=True)
    if a.download: download()
    files=a.input or [RAW/name for name in SOURCES]
    if any(not x.is_file() for x in files): p.error('Missing source files; use --download or --input PATH ...')
    if not files: p.error('Use --download or --input PATH ...')
    db=DATA/'complaints.duckdb'; tmp=DATA/'complaints.build.duckdb'
    if tmp.exists(): tmp.unlink()
    con=duckdb.connect(str(tmp)); con.execute('CREATE TABLE staging(complaint_id VARCHAR,date_received DATE,product VARCHAR,narrative VARCHAR,state VARCHAR,text_hash VARCHAR,source VARCHAR)')
    audit={'source_files':[], 'rows_read':0,'missing_or_invalid':0,'outside_2025':0,'eligible_before_dedup':0}
    for path in files:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
        audit['source_files'].append({'name':path.name,'sha256':h.hexdigest(),'url':URL+path.name if path.name in SOURCES else None})
        for df in frames(path):
            df=df.rename(columns={c:COLS[key(c)] for c in df.columns})
            if df.columns.duplicated().any(): raise ValueError(f'{path.name}: ambiguous duplicate mapped columns')
            req={'complaint_id','date_received','product','narrative'}
            if not req.issubset(df.columns): raise ValueError(f'{path.name}: missing {req-set(df.columns)}, columns={list(df.columns)}')
            if 'state' not in df: df['state']='Unknown'
            audit['rows_read']+=len(df)
            df=df.fillna(''); df['date_received']=pd.to_datetime(df.date_received,errors='coerce').dt.date
            for c in ['complaint_id','product','narrative','state']: df[c]=df[c].str.strip()
            df['state']=df.state.replace('','Unknown')
            valid=df.date_received.notna() & df.complaint_id.ne('') & df['product'].ne('') & df.narrative.str.contains(r'\w',regex=True)
            audit['missing_or_invalid']+=int((~valid).sum()); df=df[valid].copy()
            from datetime import date
            in_year=df.date_received.between(date(2025,1,1),date(2025,12,31)); audit['outside_2025']+=int((~in_year).sum()); df=df[in_year].copy()
            df['text_hash']=df.narrative.map(fingerprint); df['source']=path.name
            audit['eligible_before_dedup']+=len(df)
            if len(df):
                con.register('batch',df); con.execute('INSERT INTO staging SELECT complaint_id,date_received,product,narrative,state,text_hash,source FROM batch'); con.unregister('batch')
    # Keep earliest occurrence, before any sampling or split. Case/punctuation/whitespace variants collapse.
    con.execute('''CREATE TABLE cleaned AS WITH ids AS (SELECT * FROM staging QUALIFY row_number() OVER(PARTITION BY complaint_id ORDER BY date_received,text_hash,product,source,state)=1)
    SELECT *, CASE WHEN date_received < DATE '2025-07-01' THEN 'train' WHEN date_received < DATE '2025-09-01' THEN 'validation' ELSE 'test' END AS split
    FROM ids QUALIFY row_number() OVER(PARTITION BY text_hash ORDER BY date_received,complaint_id)=1''')
    audit['after_id_and_text_dedup']=con.execute('SELECT count(*) FROM cleaned').fetchone()[0]
    counts=con.execute('SELECT split,product,count(*) n FROM cleaned GROUP BY ALL ORDER BY split,product').df(); counts.to_csv(RESULTS/'population_counts.csv',index=False)
    pivot=counts.pivot(index='product',columns='split',values='n').fillna(0).reindex(columns=['train','validation','test'],fill_value=0)
    print(pivot.to_string(),flush=True)
    # Require sufficient observations in each time interval. Keep original product labels.
    labels=sorted(pivot[(pivot.train>=100)&(pivot.validation>=20)&(pivot.test>=20)].index.tolist())
    audit['included_labels']=labels; audit['excluded_labels']=sorted(set(pivot.index)-set(labels))
    if len(labels)<2: raise ValueError('Insufficient shared product categories; inspect population_counts.csv')
    con.register('eligible_labels',pd.DataFrame({'product':labels}))
    # Stratified, approximately proportional sampling, with 20 minimum per label where available.
    parts=[]
    for split,target in zip(['train','validation','test'],a.sizes):
        pop=pivot.loc[labels,split].astype(int); total=int(pop.sum()); target=min(target,total)
        if target<20*len(labels): raise ValueError(f'Sample target too small for coverage: {split}')
        allocation={l:min(20,int(pop[l])) for l in labels}; remaining=target-sum(allocation.values())
        while remaining:
            capacity={l:int(pop[l])-allocation[l] for l in labels}; denom=sum(capacity.values())
            adds={l:min(capacity[l],int(remaining*capacity[l]/denom)) for l in labels}
            if not sum(adds.values()):
                for l in sorted(labels,key=lambda x:(-capacity[x],x))[:remaining]:
                    if capacity[l]: adds[l]=1
            for l,v in adds.items(): allocation[l]+=v
            remaining-=sum(adds.values())
        quotas=pd.DataFrame({'product':list(allocation),'quota':list(allocation.values())}); con.register('quotas',quotas)
        part=con.execute('''SELECT c.* FROM cleaned c JOIN quotas q USING(product) WHERE split=? QUALIFY row_number() OVER(PARTITION BY product ORDER BY md5(complaint_id || ':7050'),complaint_id)<=quota''',[split]).df(); parts.append(part); con.unregister('quotas')
    sample=pd.concat(parts,ignore_index=True); sample=sample.sort_values(['date_received','complaint_id'])
    sample, near_removed=screen(sample.reset_index(drop=True))
    audit['near_duplicates_removed']=near_removed
    coverage=sample.groupby('split')['product'].nunique()
    if any(coverage.get(sp,0)!=len(labels) for sp in ['train','validation','test']): raise ValueError('Class coverage lost after near-duplicate screening; inspect source and revise sampling before training')
    con.register('sample',sample)
    con.execute('CREATE TABLE dim_date AS SELECT DISTINCT date_received AS date_key, year(date_received) AS yr, quarter(date_received) AS qtr, month(date_received) AS mo FROM sample')
    con.execute('CREATE TABLE dim_product AS SELECT row_number() OVER(ORDER BY product)::INTEGER AS product_key, product FROM (SELECT DISTINCT product FROM sample)')
    con.execute('CREATE TABLE dim_state AS SELECT row_number() OVER(ORDER BY state)::INTEGER AS state_key, state FROM (SELECT DISTINCT state FROM sample)')
    con.execute('''CREATE TABLE fact_complaint AS SELECT complaint_id,date_received AS date_key,product_key,state_key,split,narrative,text_hash,source,length(narrative) AS narrative_chars,1 AS complaint_count FROM sample JOIN dim_product USING(product) JOIN dim_state USING(state)''')
    con.execute('CREATE UNIQUE INDEX complaint_pk ON fact_complaint(complaint_id)')
    con.execute('CREATE UNIQUE INDEX text_hash_unique ON fact_complaint(text_hash)')
    con.execute('''CREATE VIEW model_records AS SELECT f.complaint_id,f.date_key AS date_received,p.product,f.narrative,f.split,f.text_hash FROM fact_complaint f JOIN dim_product p USING(product_key)''')
    assert not sample.complaint_id.duplicated().any() and not sample.text_hash.duplicated().any()
    for split in ['train','validation','test']:
        x=sample[sample.split==split]; audit[split]={'n':len(x),'start':str(x.date_received.min()),'end':str(x.date_received.max())}
        x[['complaint_id','date_received','product','narrative']].to_json(DATA/f'{split}.jsonl',orient='records',lines=True,date_format='iso')
    audit['sampling']='Proportional by product within split with minimum 20; deterministic MD5 ordering, seed suffix 7050; earliest duplicate retained.'
    audit['near_duplicate_limit']='Normalized exact duplicates removed globally; sampled cross-split candidates sharing >=2 bottom-eight five-word-shingle hashes removed at Jaccard >=0.90. Heuristic; paraphrases and some near duplicates can remain. Counts can be below targets.'
    con.execute('''SELECT d.yr,d.qtr,d.mo,p.product,f.split,sum(complaint_count) n,avg(narrative_chars) avg_chars FROM fact_complaint f JOIN dim_date d USING(date_key) JOIN dim_product p USING(product_key) GROUP BY ALL ORDER BY yr,qtr,mo,product''').df().to_csv(RESULTS/'monthly_counts.csv',index=False)
    con.execute('DROP TABLE staging'); con.execute('DROP TABLE cleaned'); con.close(); tmp.replace(db)
    atomic_json(DATA/'labels.json',labels); atomic_json(RESULTS/'audit.json',audit)
    atomic_json(DATA/'manifest.json',{'files':{name:sha256(DATA/name) for name in ['train.jsonl','validation.jsonl','test.jsonl','labels.json']},'audit_sha256':sha256(RESULTS/'audit.json'),'warehouse_sha256':sha256(db),'sources':audit['source_files']})
    print(json.dumps(audit,indent=2))
if __name__=='__main__': main()
