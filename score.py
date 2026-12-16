"""Reconstruct subject results from predictions only. No training or model selection."""
from pathlib import Path
from collections import Counter
import json,sys,math,re,os
import pandas as pd,numpy as np,torch
from transformers import AutoModel,AutoTokenizer
from prepare import P,C,F,digest,matched,verify
def words(s):return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]",s.lower())
def lcs_f1(a,b):
    dp=[0]*(len(b)+1)
    for t in a:
        old=dp[:]
        for j,u in enumerate(b,1):
            dp[j]=old[j-1]+1 if t==u else max(old[j],dp[j-1])
    return 2*dp[-1]/max(1,len(a)+len(b))
def bleu(pairs):
    good=np.zeros(4);count=np.zeros(4);r=h=0
    for a,b in pairs:
        r+=len(a);h+=len(b)
        for j in range(4):
            def ng(ts):return Counter(tuple(ts[i:i+j+1]) for i in range(len(ts)-j))
            ref,hyp=ng(a),ng(b)
            good[j]+=sum((ref&hyp).values());count[j]+=sum(hyp.values())
    bp=math.exp(min(0,1-r/max(1,h)))
    prec=good/np.maximum(1,count)
    return {f'BLEU_{j+1}':bp*float(np.prod(prec[:j+1]))**(1/(j+1)) for j in range(4)}
@torch.no_grad()
def semantic(frame):
    path=P/'models/bert'
    assert digest(path/'model.safetensors')=='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=AutoModel.from_pretrained(path,local_files_only=True).to(device).eval()
    def embed(text):
        batch=tok(text,padding=True,return_tensors='pt',return_special_tokens_mask=True)
        batch=batch.to(device)
        mask=batch.pop('special_tokens_mask').bool() | ~batch['attention_mask'].bool()
        hidden=model(**batch,output_hidden_states=True).hidden_states[9]
        return torch.nn.functional.normalize(hidden,dim=-1),mask
    result=[]
    for i in range(0,len(frame),32):
        g=frame.iloc[i:i+32]
        ref,rm=embed(g.reference.tolist());hyp,hm=embed(g.prediction.tolist())
        scores=(ref@hyp.transpose(1,2)).masked_fill(rm[:,:,None]|hm[:,None,:],0)
        p=scores.amax(1).sum(1)/(~hm).sum(1).clamp_min(1)
        r=scores.amax(2).sum(1)/(~rm).sum(1).clamp_min(1)
        result.extend((2*p*r/(p+r).clamp_min(1e-10)).tolist())
    return result
def score(split,arm,seed):
    verify()
    out=P/'runs'/split/arm/str(seed)
    run=json.loads((out/'trained.json').read_text())
    seal=json.loads((out/'generation.json').read_text())
    assert run['best_hash']==seal['checkpoint'] and seal['hash']==digest(out/'predictions.jsonl')
    m=pd.read_csv(F/'manifest.csv',keep_default_na=False)
    match=matched(m,split)
    pairs={m.id.loc[i]:m.id.loc[j] for i,j in enumerate(match) if j>=0}
    donors={m.id.loc[i]:m.id.loc[j] for i,j in enumerate(m[split+'_donor']) if j>=0}
    m=m[m[split]=='test'].set_index('id')
    df=pd.DataFrame([json.loads(l) for l in (out/'predictions.jsonl').read_text().splitlines()])
    assert set(df.condition)==set(C['controls']+['matched'])
    for c,g in df.groupby('condition'):
        assert g.id.is_unique and set(g.id)==(set(pairs) if c=='matched' else set(m.index))
        assert (g.subject.values==m.loc[g.id,'subject'].values).all()
        assert (g.task.values==m.loc[g.id,'task'].values).all()
        assert (g.target_n.values==m.loc[g.id,'n'].values).all()
        assert (g.reference.values==m.loc[g.id,'text'].values).all()
        assert (g.input_n.values==m.loc[g.source_id,'n'].values).all()
        if c in ('shuffled','matched'):
            assert dict(zip(g.id,g.source_id))==(pairs if c=='matched' else donors)
            if c=='matched':assert (g.target_n==g.input_n).all()
            assert sorted(g.id)==sorted(g.source_id)
            assert (m.loc[g.id,'key'].values!=m.loc[g.source_id,'key'].values).all()
            for k in ['subject','task']:assert (m.loc[g.id,k].values==m.loc[g.source_id,k].values).all()
        else:assert (g.id==g.source_id).all()
    df['ROUGE_L_F1']=[lcs_f1(words(a),words(b)) for a,b in zip(df.reference,df.prediction)]
    df['BERTScore_F1']=semantic(df)
    df['prediction_words']=df.prediction.str.split().str.len()
    df['reference_words']=df.reference.str.split().str.len()
    df['exact']=(df.prediction.str.strip()==df.reference.str.strip()).astype(float)
    df['empty']=df.prediction.str.strip().eq('').astype(float)
    fields=['ROUGE_L_F1','BERTScore_F1','prediction_words','reference_words','exact','empty']
    paired_real=df[(df.condition=='real') & df.id.isin(pairs)].copy()
    paired_real['condition']='real_matched_subset'
    df=pd.concat([df,paired_real],ignore_index=True)
    rows=[]
    for (sub,c),g in df.groupby(['subject','condition']):
        v=bleu([(words(a),words(b)) for a,b in zip(g.reference,g.prediction)])
        rows.append(dict(subject=sub,condition=c,n=len(g),**v,**g[fields].mean().to_dict()))
    ans=pd.DataFrame(rows);metrics=[k for k in ans if k not in ['subject','condition','n']]
    assert np.isfinite(ans[metrics].values).all()
    folder=out/'results';folder.mkdir(exist_ok=True)
    if (folder/'COMPLETE').exists():raise FileExistsError(folder)
    df.to_csv(folder/'trials.csv',index=False);ans.to_csv(folder/'subjects.csv',index=False)
    base=ans[ans.condition=='real'].set_index('subject')[metrics]
    diffs=[]
    for c in C['controls'][1:]+['matched']:
        if c=='matched':base=ans[ans.condition=='real_matched_subset'].set_index('subject')[metrics]
        tmp=base-ans[ans.condition==c].set_index('subject')[metrics];tmp['condition']='real-minus-'+c
        diffs.append(tmp.reset_index())
    delta=pd.concat(diffs);delta.to_csv(folder/'paired.csv',index=False)
    rows=[]
    for c,g in pd.concat([ans,delta]).groupby('condition'):
        for k in metrics:rows.append(dict(condition=c,metric=k,subjects=len(g),mean=g[k].mean(),sd=g[k].std(ddof=1)))
    table=pd.DataFrame(rows);table.to_csv(folder/'summary.csv',index=False)
    df[df.id.isin(m.groupby('subject').head(2).index)].to_csv(folder/'examples.csv',index=False)
    print(table.to_string(index=False))
    (folder/'COMPLETE').write_text(digest(out/'predictions.jsonl')+'\n')
if __name__=='__main__':
    if sys.flags.optimize:raise RuntimeError('Enable assertions')
    score(sys.argv[1],sys.argv[2],int(sys.argv[3]))
