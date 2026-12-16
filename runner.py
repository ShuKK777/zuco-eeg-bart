import os,sys,random,json,time,math,hashlib
from pathlib import Path
import torch,numpy as np,pandas as pd
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer,BartForConditionalGeneration,BartConfig
from prepare import C,P,F,digest,verify,matched,ASSETS,check
check(P/"upstream/model_decoding.py",ASSETS["upstream/model_decoding.py"])
from upstream.model_decoding import BrainTranslator
from datetime import datetime,timezone
torch.backends.mha.set_fastpath_enabled(False)
torch.set_num_interop_threads(1)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
seed=C['seed']
def reset():
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def log(**kw):
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**kw)),flush=True)
def load_bart():
    path=P/'models/bart'
    assert digest(path/'pytorch_model.bin')=='5e92f2a20e7735792c048457f6dd9c2ae03d4159738746bf6aab42389df99205'
    model,info=BartForConditionalGeneration.from_pretrained(path,local_files_only=True,output_loading_info=True,dtype=torch.float32)
    log(weights={k:str(v)[:600] for k,v in info.items()})
    assert not info.get('mismatched_keys') and not info.get('error_msgs')
    assert not [k for k in info.get('missing_keys',[]) if k!='final_logits_bias']
    assert model.lm_head.weight.data_ptr()==model.model.shared.weight.data_ptr()
    model.config.use_cache=False
    return model
class Trials:
    def __init__(self,split):
        self.split=split
        self.m=m=pd.read_csv(F/'manifest.csv',keep_default_na=False)
        self.tok=AutoTokenizer.from_pretrained(P/'models/bart',local_files_only=True)
        self.x=torch.from_numpy(np.load(F/'eeg_GD.npy'))
        self.x.sub_(self.x.mean(1,keepdim=True)).div_(self.x.std(1,keepdim=True).clamp_min(1e-12))
        self.eeg=[self.x[a:b] for a,b in zip(m.start,m.end)]
        self.targets={}
        self.match=matched(m,split)
        self.donors=m[split+'_donor'].values
        self.index={part:m.index[m[split]==part].tolist() for part in ['train','dev','test']}
    def labels(self,idx):
        if not self.targets:
            ii=self.index['train']+self.index['dev']
            toks=self.tok(self.m.text.loc[ii].tolist(),max_length=C['max_target'],truncation=True)['input_ids']
            self.targets={i:torch.tensor(t) for i,t in zip(ii,toks)}
        return pad_sequence([self.targets[i] for i in idx],batch_first=True,padding_value=-100).to(device)
    def inputs(self,idx,condition='real',smoke=False):
        if condition=='matched':
            ids=[int(self.match[i]) if self.match[i]>=0 else i for i in idx]
        elif condition=='shuffled':
            ids=idx[1:]+idx[:1] if smoke else [self.donors[i] for i in idx]
            assert min(ids)>=0
        else:ids=idx
        seq=[self.eeg[i] for i in ids]
        x=pad_sequence(seq,batch_first=True)
        mask=torch.arange(x.size(1))[None,:]<torch.tensor(list(map(len,seq)))[:,None]
        if condition=='zero':x.zero_()
        if condition=='noise':
            g=torch.Generator().manual_seed(seed*100000+idx[0]);x.normal_(generator=g);x[~mask]=0
        return x.to(device),mask.long().to(device),(~mask).to(device)
def batches(ids,n):
    for j in range(0,len(ids),n):yield ids[j:j+n]
@torch.no_grad()
def dev(net,d,idx):
    y=d.labels(idx)
    with torch.autocast(device.type,dtype=torch.bfloat16):
        v=net(*d.inputs(idx),y).logits
    loss=torch.nn.functional.cross_entropy(v.float().transpose(1,2),y,reduction='none')
    return (loss.sum(1)/(y!=-100).sum(1)).tolist()
@torch.no_grad()
def generate(net,inputs):
    x,mask,inv=inputs
    with torch.autocast(device.type,dtype=torch.bfloat16):
        emb=net.addin_forward(x,inv)
        return net.pretrained.generate(inputs_embeds=emb,attention_mask=mask,use_cache=True,**C['generation'])
def makeopt(net):return torch.optim.SGD(net.parameters(),lr=C['lr'],momentum=C['momentum'])

import argparse
from torch.nn import functional as fn
def signature(split,arm,seed):
    return dict(split=split,arm=arm,seed=seed,torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
                hashes={name:digest(P/name) for name in ['runner.py','prepare.py','protocol.json','assets.json','score.py']})
def run_dir(split,arm,seed):return P/'runs'/split/arm/str(seed)
def atomic(obj,path):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def contrast(emb,mask,target,keys,placebo):
    h=(emb.float()*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
    z=fn.normalize(h,dim=1)@fn.normalize(target,dim=1).T/C['tau']
    same=torch.tensor([[a==b for b in keys] for a in keys],device=z.device)
    if placebo:
        # Misalign only the auxiliary targets. Never change CE labels.
        shifts=[k for k in range(1,len(keys)) if all(a!=keys[(i+k)%len(keys)] for i,a in enumerate(keys))]
        if not shifts:return z.sum()*0
        z=z.roll(-shifts[0],dims=1)
        same=same.roll((-shifts[0],-shifts[0]),dims=(0,1))
    labels=torch.arange(z.size(0),device=z.device)
    same.fill_diagonal_(False)
    z=z.masked_fill(same,-torch.inf)
    return .5*(fn.cross_entropy(z,labels)+fn.cross_entropy(z.T,labels))
@torch.no_grad()
def targets(net,d):
    # Capture frozen BART lexical means before any update or resumption.
    out=torch.zeros(len(d.m),1024,device=device)
    for idx in batches(d.index['train'],128):
        y=d.labels(idx)
        mask=y.gt(2)
        v=net.pretrained.get_input_embeddings()(y.clamp_min(0)).float()
        out[idx]=(v*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    return out
def update(net,opt,d,idx,arm,frozen):
    opt.zero_grad(set_to_none=True)
    y=d.labels(idx);x,mask,inv=d.inputs(idx);cfg=C['arms'][arm]
    with torch.autocast(device.type,dtype=torch.bfloat16):
        emb=net.addin_forward(x,inv)
        ce=net.pretrained(inputs_embeds=emb,attention_mask=mask,labels=y,use_cache=False).loss
    aux=contrast(emb,mask,frozen[idx],d.m.key.iloc[idx].tolist(),arm=='placebo') if cfg['align'] else ce.new_zeros(())
    loss=ce+cfg['align']*aux
    if not torch.isfinite(loss):raise FloatingPointError('non-finite training loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'] or math.inf,error_if_nonfinite=True)
    opt.step()
    return ce.item(),aux.item(),norm.item()
def snapshot(net,opt,sch,meta,history):
    return dict(model=net.state_dict(),opt=opt.state_dict(),scheduler=sch.state_dict(),
                meta=meta,history=history,rng=torch.get_rng_state(),py=random.getstate(),
                cuda=torch.cuda.get_rng_state() if device.type=='cuda' else None)
def restore(path,net,opt,sch,meta):
    c=torch.load(path,map_location='cpu',weights_only=True)
    if meta!=c['meta']:raise RuntimeError('resume configuration changed')
    net.load_state_dict(c['model']);opt.load_state_dict(c['opt']);sch.load_state_dict(c['scheduler'])
    torch.set_rng_state(c['rng']);random.setstate(c['py'])
    if c['cuda'] is not None:torch.cuda.set_rng_state(c['cuda'])
    return c['history']
def train(net,d,arm,out,resume):
    meta=signature(d.split,arm,seed)
    out.mkdir(parents=True,exist_ok=resume)
    if (out/'trained.json').exists():raise FileExistsError('already trained')
    opt=makeopt(net);sch=torch.optim.lr_scheduler.StepLR(opt,C['step_size'],gamma=C['gamma'])
    frozen=targets(net,d) if C['arms'][arm]['align'] else None
    if resume:
        history=restore(out/'last.pt',net,opt,sch,meta)
        best=history[-1]['best_epoch']
        check(out/f'best-{best}.pt',history[-1]['best_hash'])
    else:
        (out/'config.json').write_text(json.dumps(dict(meta=meta,protocol=C),indent=2));history=[]
    for ep in range(len(history)+1,C['epochs']+1):
        t=time.monotonic();net.train();ids=d.index['train'].copy();random.shuffle(ids);vals=[]
        for step,idx in enumerate(batches(ids,C['batch']),1):
            vals.append(update(net,opt,d,idx,arm,frozen))
            if step in (1,10) or step%50==0:log(epoch=ep,step=step,ce=vals[-1][0],aux=vals[-1][1],grad=vals[-1][2])
        net.eval();v=[]
        for idx in batches(d.index['dev'],C['batch']):v.extend(dev(net,d,idx))
        ce=float(np.mean(v))
        if not math.isfinite(ce):raise FloatingPointError('non-finite dev loss')
        prev=history[-1] if history else {}
        if ce<prev.get('best_ce',math.inf):
            best=ep;best_ce=ce
            atomic(net.state_dict(),out/f'best-{ep}.pt');best_hash=digest(out/f'best-{ep}.pt')
        else:best,best_ce,best_hash=[prev[k] for k in ('best_epoch','best_ce','best_hash')]
        sch.step()
        row=dict(epoch=ep,train_ce=float(np.mean(vals,0)[0]),max_grad=float(np.max(vals,0)[2]),dev_ce=ce,
                 best_epoch=best,best_ce=best_ce,best_hash=best_hash,seconds=time.monotonic()-t)
        history.append(row);atomic(snapshot(net,opt,sch,meta,history),out/'last.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
        log(**row)
        if ep>1 and history[-2]['best_epoch']!=best:
            # Only rotate the previous transient best of this run after last.pt commits.
            (out/f"best-{history[-2]['best_epoch']}.pt").unlink(missing_ok=True)
    (out/'trained.json').write_text(json.dumps(dict(meta=meta,**history[-1])))
def evaluate(net,d,arm,out):
    run=json.loads((out/'trained.json').read_text())
    assert run['epoch']==C['epochs'] and run['meta']==signature(d.split,arm,seed)
    p=out/f"best-{run['best_epoch']}.pt";check(p,run['best_hash'])
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));net.eval()
    target=out/'predictions.jsonl'
    if target.exists():raise FileExistsError(target)
    folder=out/'shards';folder.mkdir(exist_ok=True)
    ids=d.index['test'];t=time.monotonic();files=[]
    for j,idx in enumerate(batches(ids,C['eval_batch'])):
        path=folder/f'{j:05}.jsonl';files.append(path)
        if path.exists():continue
        tmp=path.with_suffix('.tmp')
        with tmp.open('w') as f:
            for cond in C['controls']+['matched']:
                torch.manual_seed(seed+j)
                y=generate(net,d.inputs(idx,cond))
                for i,h in zip(idx,d.tok.batch_decode(y,skip_special_tokens=True),strict=True):
                    source={'matched':d.match[i],'shuffled':d.donors[i]}.get(cond,i)
                    if source<0:continue
                    r=d.m.iloc[i];q=d.m.iloc[source]
                    f.write(json.dumps(dict(id=int(r.id),subject=r.subject,task=r.task,sid=int(r.sid),
                        reference=r.text,condition=cond,prediction=h,source_id=int(q.id),
                        input_n=int(q.n),target_n=int(r.n),seed=seed+j))+'\n')
        tmp.rename(path)
        if j%10==0:log(batch=j,seconds=time.monotonic()-t)
    tmp=out/'predictions.tmp'
    with tmp.open('wb') as f:
        for part in files:f.write(part.read_bytes())
    tmp.rename(target)
    (out/'generation.json').write_text(json.dumps(dict(hash=digest(target),checkpoint=run['best_hash'],seconds=time.monotonic()-t)))
def smoke(net,d,arm):
    import tempfile
    opt=makeopt(net);sch=torch.optim.lr_scheduler.StepLR(opt,30)
    z=targets(net,d) if C['arms'][arm]['align'] else None
    idx=d.index['train'][:C['batch']]
    net.train();log(ce_aux_grad=update(net,opt,d,idx,arm,z));sch.step()
    with tempfile.TemporaryDirectory(dir=P/'runs') as folder:
        p=Path(folder)/'resume.pt';atomic(snapshot(net,opt,sch,{},[1]),p)
        expected=torch.rand(4,device=device)
        opt.state.clear()
        assert restore(p,net,opt,sch,{})==[1] and opt.state
        assert torch.equal(torch.rand(4,device=device),expected)
    net.eval();assert np.isfinite(dev(net,d,d.index['dev'][:8])).all()
    for c in C['controls']:
        y=generate(net,d.inputs(idx[:C['eval_batch']],c,True))
        assert y.shape[0]==C['eval_batch'] and y.shape[1]<=C['max_target']
    log(status='SMOKE_OK',arm=arm)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['smoke','train','resume','test'])
    ap.add_argument('split',choices=['by_text','by_subject'])
    ap.add_argument('arm',choices=list(C['arms']))
    ap.add_argument('seed',type=int,choices=C['seeds'])
    ap.add_argument('--cpu-smoke',action='store_true')
    a=ap.parse_args()
    if sys.flags.optimize:raise RuntimeError('Python assertions must be enabled')
    if device.type!='cuda' and not (a.cpu_smoke and a.mode=='smoke'):raise RuntimeError('No GPU')
    if device.type=='cuda' and (torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('Expose exactly one BF16-capable GPU per process')
    seed=a.seed;reset();verify();(P/'runs').mkdir(exist_ok=True)
    out=run_dir(a.split,a.arm,seed);log(**signature(a.split,a.arm,seed))
    d=Trials(a.split);net=BrainTranslator(load_bart()).to(device)
    if a.mode=='smoke':smoke(net,d,a.arm)
    elif a.mode=='test':evaluate(net,d,a.arm,out)
    else:train(net,d,a.arm,out,a.mode=='resume')
