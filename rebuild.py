"""Rebuild the exact course input from 36 official ZuCo MATLAB files."""
import json, re, argparse, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from prepare import P,C,F,fetch,check,ASSETS
bands='t1 t2 a1 a2 b1 b2 g1 g2'.split()
def vector(w,kind):
    values=[np.asarray(getattr(w,kind+'_'+b,[]),dtype=np.float32).ravel() for b in bands]
    if any(len(x)!=105 for x in values):return None
    x=np.concatenate(values)
    if np.isfinite(x).all():return x
def rebuild(root,download):
    files=json.loads((P/'osf.json').read_text())
    assert len(files)==36
    rows=[];vectors=[];seen={};skipped=0;pid=0
    for f in sorted(files,key=lambda f:f['name']):
        path=root/f['name']
        if download:fetch(f['url'],path,f['sha256'])
        check(path,f['sha256'])
        sub,task=re.fullmatch(r'results([A-Za-z0-9]+)_(NR|SR|TSR)\.mat',path.name).groups()
        print(path.name,flush=True)
        for sent in np.atleast_1d(loadmat(path,squeeze_me=True,struct_as_record=False)['sentenceData']):
            words=[w for w in np.atleast_1d(getattr(sent,'word',[])) if hasattr(w,'_fieldnames')]
            if not words:continue
            text=' '.join(re.sub(r'\s+','',str(w.content)) or '_' for w in words)
            sid=seen.setdefault(text,len(seen));start=len(vectors);valid=True
            for w in words:
                if vector(w,'TRT') is None:continue
                v=vector(w,'GD')
                if v is None:
                    skipped+=1;valid=False;v=np.zeros(840,dtype=np.float32)
                if v.std()==0:valid=False
                vectors.append(v)
            end=len(vectors)
            if start==end:continue
            pid+=1
            if valid:
                key=re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',text).lower())
                rows.append(dict(id=pid,subject=sub,task=task,sid=sid,key=key,text=text,start=start,end=end,n=end-start))
    assert (pid,len(rows),len(vectors),skipped)==(12854,12762,156255,129)
    m=pd.DataFrame(rows)
    rng=np.random.default_rng(C['seed']);keys=rng.permutation(sorted(m.key.unique()))
    a=int(.8*len(keys));b=a+int(.1*len(keys))
    m['by_text']=m.key.map({k:'train' if i<a else 'dev' if i<b else 'test' for i,k in enumerate(keys)})
    m['by_subject']=np.select([m.subject.isin(C['subject_dev']),m.subject.isin(C['subject_test'])],['dev','test'],'train')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(P/'models/bart',local_files_only=True)
    m['tokens']=m.text.map(dict(zip(seen,map(len,tok(list(seen))['input_ids']))))
    for split in ['by_text','by_subject']:
        m[split+'_donor']=-1
        for _,g in m[m[split]=='test'].groupby(['subject','task']):
            for _ in range(10000):
                ids=rng.permutation(g.index)
                if (m.loc[ids,'key'].values!=g.key.values).all():break
            else:raise ValueError('invalid shuffle')
            m.loc[g.index,split+'_donor']=ids
    F.mkdir(exist_ok=False)
    m.to_csv(F/'manifest.csv',index=False,lineterminator='\n');np.save(F/'eeg_GD.npy',np.stack(vectors))
    for k,v in ASSETS.items():
        if k.startswith('data/'):check(P/k,v)
    print('REBUILD_OK')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,default=P/'scratch/raw')
    ap.add_argument('--download',action='store_true');a=ap.parse_args();rebuild(a.raw,a.download)
