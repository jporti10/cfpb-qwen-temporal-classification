"""Prompting and LoRA experiments; course receipt or explicit local execution."""
import argparse, hashlib, json, os, random, time, re, math
from pathlib import Path
from contextlib import nullcontext
import pandas as pd
from metrics import ROOT, DATA, RESULTS, read, labels, save
from integrity import dataset_id, atomic_json, sha256

MODEL='Qwen/Qwen3-1.7B'
SEED=7050

def subset(frame,n):
    # Fixed, nested ordering: reserve 10 examples/class, then proportionally interleave.
    if n<=0: raise ValueError('Subset size must be positive')
    if n>len(frame): raise ValueError('Requested training subset exceeds training data')
    frame=frame.copy(); frame['h']=frame.complaint_id.map(lambda s:hashlib.sha256(f'{SEED}:{s}'.encode()).hexdigest())
    frame=frame.sort_values(['product','h']); ranks=frame.groupby('product').cumcount(); sizes=frame.groupby('product')['product'].transform('size')
    frame['priority']=(ranks-10)/(sizes.clip(lower=11)-10)
    frame.loc[ranks<10,'priority']=-1 + ranks[ranks<10]/100
    return frame.sort_values(['priority','h']).head(n).drop(columns=['h','priority']).reset_index(drop=True)

def codebook(lab): return {str(i+1).zfill(2):v for i,v in enumerate(lab)}
def prompt(tok,text,book,limit):
    instructions='Classify the consumer complaint into exactly one financial product category. Return only its two-digit code, no explanation. Categories:\n'+'\n'.join(f'{k}: {v}' for k,v in book.items())
    def render(s):
        msgs=[{'role':'system','content':instructions},{'role':'user','content':'Complaint narrative:\n'+s}]
        return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    # Truncate the narrative itself (not the category list or assistant marker).
    text_ids=tok.encode(text,add_special_tokens=False); ids=tok.encode(render(''),add_special_tokens=False)
    allowance=limit-len(ids)-8
    if allowance<32: raise ValueError('Increase --max-length: label definitions do not fit')
    text_ids=text_ids[:allowance]; s=render(tok.decode(text_ids,skip_special_tokens=True)); ids=tok.encode(s,add_special_tokens=False)
    while len(ids)>limit-4:
        text_ids=text_ids[:max(0,len(text_ids)-(len(ids)-limit+8))]; s=render(tok.decode(text_ids,skip_special_tokens=True)); ids=tok.encode(s,add_special_tokens=False)
    return ids

def setup(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    set_seed(SEED); cap=torch.cuda.get_device_capability(); bf16=torch.cuda.is_bf16_supported(including_emulation=False)
    dtype=torch.bfloat16 if bf16 else torch.float16
    print('GPU:',torch.cuda.get_device_name(0),'cap:',cap,'dtype:',dtype,flush=True)
    tok=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,dtype=dtype,device_map={'':'cuda:0'},attn_implementation='eager')
    return model,tok,bf16

def evaluate(args,model,tok,book,frame,name):
    import torch
    model.eval(); model.config.use_cache=True; tok.padding_side='left'; tok.truncation_side='right'
    outpath=RESULTS/f'{name}_partial.jsonl'; config_path=RESULTS/f'{name}_partial_config.json'; RESULTS.mkdir(exist_ok=True)
    config={'dataset_id':args.dataset_id,'codebook':book,'model':args.model,'revision':args.revision,'adapter':args.adapter,'split':args.split,'max_length':args.max_length,'ids_sha256':hashlib.sha256('\n'.join(frame.complaint_id).encode()).hexdigest()}
    if args.adapter:
        h=hashlib.sha256()
        for p in sorted(Path(args.adapter).glob('adapter*')):
            h.update(p.read_bytes())
        config['adapter_sha256']=h.hexdigest()
    old=[]
    if outpath.exists():
        if not config_path.exists() or json.loads(config_path.read_text())!=config: raise RuntimeError('Partial output config mismatch; rename/delete partial files before a new evaluation')
        with outpath.open('rb+') as f:
            while True:
                pos=f.tell(); line=f.readline()
                if not line: break
                try: record=json.loads(line)
                except (json.JSONDecodeError,UnicodeDecodeError):
                    if not line.endswith(b'\n') and not f.read(1):
                        f.seek(pos); f.truncate(); break
                    raise RuntimeError('Damaged prediction journal; preserve for inspection')
                if not line.endswith(b'\n'):
                    f.seek(0,2); f.write(b'\n')
                old.append(record)
        if [x['id'] for x in old]!=frame.complaint_id.iloc[:len(old)].tolist(): raise RuntimeError('Partial IDs do not match split')
    else: atomic_json(config_path,config)
    predictions=[book.get(x['output'].strip(),'__INVALID__') for x in old]; start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with outpath.open('a') as fh, torch.inference_mode():
        for i in range(len(old),len(frame),args.batch_size):
            chunk=frame.iloc[i:i+args.batch_size]; input_ids=[prompt(tok,s,book,args.max_length-8) for s in chunk.narrative]
            enc=tok.pad({'input_ids':input_ids},padding=True,return_tensors='pt').to('cuda')
            gen=model.generate(**enc,max_new_tokens=8,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            raw=tok.batch_decode(gen[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
            for cid,s in zip(chunk.complaint_id,raw):
                fh.write(json.dumps({'id':cid,'output':s})+'\n'); predictions.append(book.get(s.strip(),'__INVALID__'))
            fh.flush(); os.fsync(fh.fileno()); print(f'{name}: {len(predictions)}/{len(frame)}',flush=True)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start; new=len(frame)-len(old)
    return save(name,frame,predictions,{'model':args.model,'revision':args.revision,'adapter':args.adapter,'new_predictions':new,'resumed_predictions':len(old),'inference_seconds_this_session':elapsed,'inference_examples_per_second':new/elapsed if new else None,'peak_gpu_memory_bytes_this_session':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'max_length':args.max_length})

def train(args,model,tok,book,bf16):
    import torch
    from datasets import Dataset
    from peft import LoraConfig,get_peft_model
    from transformers import Trainer,TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from dataclasses import dataclass
    train_data=subset(read('train'),args.train_n); code={v:k for k,v in book.items()}; out=ROOT/'models'/args.name; out.mkdir(parents=True,exist_ok=True)
    cfg={'dataset_id':args.dataset_id,'codebook':book,'model':args.model,'revision':args.revision,'n':args.train_n,'max_length':args.max_length,'epochs':args.epochs,'batch_size':args.batch_size,'grad_accum':args.grad_accum,'lr':args.lr,'rank':args.rank,'bf16':bf16,'ids_sha256':hashlib.sha256('\n'.join(train_data.complaint_id).encode()).hexdigest()}
    cfg_path=out/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text())!=cfg: raise RuntimeError('Training configuration mismatch; use a new --name')
    if (out/'training_summary.json').exists(): raise RuntimeError('Training completed; use the saved adapter or a new name')
    atomic_json(cfg_path,cfg); train_data[['complaint_id']].to_csv(out/'training_ids.csv',index=False)
    model.config.use_cache=False; model=get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=args.rank*2,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj']))
    model.enable_input_require_grads(); model.print_trainable_parameters(); tok.padding_side='right'
    def tokenize(ex):
        prefix=prompt(tok,ex['narrative'],book,args.max_length-8); completion=tok.encode(code[ex['product']],add_special_tokens=False)+[tok.eos_token_id]; ids=prefix+completion
        return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*len(prefix)+completion}
    ds=Dataset.from_pandas(train_data[['narrative','product']],preserve_index=False).map(tokenize,remove_columns=['narrative','product'])
    def collate(rows):
        width=max(len(r['input_ids']) for r in rows); width=((width+7)//8)*8
        return {k:torch.tensor([r[k]+[pad]*(width-len(r[k])) for r in rows],dtype=torch.long) for k,pad in [('input_ids',tok.pad_token_id),('attention_mask',0),('labels',-100)]}
    targs=TrainingArguments(output_dir=str(out),num_train_epochs=args.epochs,per_device_train_batch_size=args.batch_size,gradient_accumulation_steps=args.grad_accum,learning_rate=args.lr,lr_scheduler_type='cosine',warmup_steps=0.03,bf16=bf16,fp16=not bf16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},logging_steps=10,save_strategy='steps',save_steps=10,save_total_limit=2,report_to='none',seed=SEED,data_seed=SEED,optim='adamw_torch')
    trainer=Trainer(model=model,args=targs,train_dataset=ds,data_collator=collate)
    checkpoint=get_last_checkpoint(str(out)); start=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); result=trainer.train(resume_from_checkpoint=checkpoint if checkpoint else None)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start; model.save_pretrained(out/'adapter'); tok.save_pretrained(out/'adapter')
    atomic_json(out/'training_summary.json',{'config':cfg,'training_seconds_this_session':elapsed,'resumed_from':checkpoint,'training_loss':result.training_loss,'peak_gpu_memory_bytes_this_session':torch.cuda.max_memory_allocated(),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'gpu':torch.cuda.get_device_name(0)}); print('Adapter saved:',out/'adapter')

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['train','eval']); p.add_argument('--netid'); p.add_argument('--local',action='store_true',help='Run outside the course receipt system; no NRP credit'); p.add_argument('--model',default=MODEL); p.add_argument('--revision',default='main'); p.add_argument('--name',required=True); p.add_argument('--adapter'); p.add_argument('--split',choices=['validation','test'],default='validation'); p.add_argument('--n',type=int); p.add_argument('--train-n',type=int,default=2000); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--max-length',type=int,default=512); p.add_argument('--epochs',type=float,default=1); p.add_argument('--grad-accum',type=int,default=16); p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--rank',type=int,default=8); a=p.parse_args()
    if a.local and a.netid: p.error('Choose either --local or --netid')
    if not a.local and not a.netid: p.error('--netid is required for course runs; use --local only outside the receipt system')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',a.name): p.error('Invalid experiment name')
    if a.action=='eval' and a.split=='test' and a.n: p.error('Final test must use all test records')
    if min(a.batch_size,a.max_length,a.train_n,a.grad_accum,a.rank)<=0 or a.epochs<=0 or a.lr<=0 or (a.n is not None and a.n<=0): p.error('Numeric options must be positive')
    if a.action=='train' and a.adapter: p.error('--adapter is evaluation only')
    a.dataset_id=dataset_id(DATA)
    if a.adapter:
        summary=json.loads((Path(a.adapter).parent/'training_summary.json').read_text())['config']
        if any(summary[k]!=v for k,v in {'dataset_id':a.dataset_id,'model':a.model,'revision':a.revision,'max_length':a.max_length}.items()): p.error('Adapter configuration does not match evaluation')
    if a.action=='eval' and (RESULTS/f'{a.name}_{a.split}.json').exists(): p.error('Evaluation already complete; use saved results or a new name')
    if a.action=='train' and (ROOT/'models'/a.name/'training_summary.json').exists(): p.error('Training already complete; use saved adapter')
    if a.local:
        print('Local execution: no course receipt or NRP credit is generated.',flush=True)
        context=nullcontext()
    else:
        from cs7050_receipt import record_run
        context=record_run(f'cfpb-{a.action}-{a.name}',netid=a.netid,notes=f'{a.model} n={a.train_n if a.action=="train" else a.n} split={a.split} max_len={a.max_length} rank={a.rank}')
    lab=labels(); book=codebook(lab); (RESULTS).mkdir(exist_ok=True); atomic_json(DATA/'codebook.json',book)
    with context:
        model,tok,bf16=setup(a)
        if a.action=='train': train(a,model,tok,book,bf16)
        else:
            if a.adapter:
                from peft import PeftModel
                model=PeftModel.from_pretrained(model,a.adapter)
            frame=read(a.split)
            if a.n: frame=subset(frame,a.n)
            evaluate(a,model,tok,book,frame,a.name+'_'+a.split)
if __name__=='__main__': main()
