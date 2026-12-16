"""Verified local install. No untrusted tar extraction or unverified Python imports."""
import argparse, hashlib, json, os, shutil, subprocess, tarfile
from pathlib import Path
P=Path(__file__).resolve().parent
C=json.loads((P/'protocol.json').read_text())
ASSETS=json.loads((P/'assets.json').read_text())
PACKS=json.loads((P/'packages.json').read_text())
F=P/'data'
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,expected):
    if digest(p)!=expected: raise ValueError(f'Checksum failed: {p}')
def fetch(url,p,expected):
    if p.exists(): check(p,expected);return
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(str(p)+'.part')
    subprocess.run(['curl','--proto','=https','--proto-redir','=https','--retry','4','-fLSs',url,'-o',str(temp)],check=True)
    check(temp,expected); temp.rename(p)
def install(archive,kind):
    check(archive,PACKS[kind])
    with tarfile.open(archive) as t:
        for f in t:
            key='data/'+f.name if kind.endswith('.gz') else f.name
            if key not in ASSETS: continue
            if not f.isfile(): raise ValueError(key)
            p=P/key
            if p.exists(): check(p,ASSETS[key]);continue
            p.parent.mkdir(parents=True,exist_ok=True)
            temp=Path(str(p)+'.tmp')
            with t.extractfile(f) as src, temp.open('wb') as dst:shutil.copyfileobj(src,dst,1024**2)
            check(temp,ASSETS[key]);temp.rename(p)
def models():
    hf=os.getenv('HF_ENDPOINT','https://huggingface.co').rstrip('/')
    for k,v in ASSETS.items():
        if k.startswith('data/'):continue
        if k.startswith('upstream/'):
            url='https://raw.githubusercontent.com/NeuSpeech/EEG-To-Text/'+C['upstream']+'/model_decoding.py'
        else:
            model=C['bart'] if '/bart/' in k else 'google-bert/bert-base-uncased@'+C['semantic_revision']
            url=hf+'/'+model.replace('@','/resolve/')+'/'+Path(k).name
        fetch(url,P/k,v)
def verify():
    for k,v in ASSETS.items():check(P/k,v)
def matched(m,split):
    """Swap within same subject/task/exact word count. Drop unmatched cases in paired statistic only."""
    import numpy as np
    out=np.full(len(m),-1,dtype=int)
    for _,g in m[m[split]=='test'].groupby(['subject','task','n']):
        groups=[list(x.index) for _,x in g.groupby('key',sort=True)]
        if len(groups)<2:continue
        groups.sort(key=len,reverse=True)
        groups[0]=groups[0][:len(g)-len(groups[0])]
        order=np.array(sum(groups,[]))
        out[order]=np.roll(order,max(map(len,groups)))
    return out
def audit():
    import numpy as np,pandas as pd
    m=pd.read_csv(F/'manifest.csv',keep_default_na=False)
    x=np.load(F/'eeg_GD.npy',mmap_mode='r')
    assert len(m)==12762 and x.shape==(156255,840) and m.id.is_unique
    assert np.isfinite(x).all() and (m.end-m.start==m.n).all()
    assert (m.start.values[1:]>=m.end.values[:-1]).all() and m.start.min()>=0 and m.end.max()<=len(x)
    assert all((x[a:b].std(1)>0).all() for a,b in zip(m.start,m.end))
    for split,unit in [('by_text','key'),('by_subject','subject')]:
        assert m.groupby(unit)[split].nunique().max()==1
        exp=json.loads((P/'expected.json').read_text())[split]
        for part,d in exp.items():assert len(m[m[split]==part])==d['presentations']
        test=m.index[m[split]=='test'].to_numpy(); exact=matched(m,split)
        for donors in (m[split+'_donor'].to_numpy(),exact):
            a=test[donors[test]>=0];b=donors[a]
            assert sorted(a)==sorted(b) and (m.key.values[a]!=m.key.values[b]).all()
            for col in ['subject','task']:assert (m[col].values[a]==m[col].values[b]).all()
        assert (m.n.values[a]==m.n.values[b]).all()
        print(split, 'matched',len(a),'of',len(test),'subjects',m.subject.iloc[a].nunique())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path);ap.add_argument('--models',type=Path)
    ap.add_argument('--fetch-models',action='store_true')
    ap.add_argument('--only-data',action='store_true')
    args=ap.parse_args()
    if args.data:install(args.data,'zuco1-compact-v1.tar.gz')
    if args.models:install(args.models,'zuco-models-v1.tar')
    if args.fetch_models:models()
    if not args.only_data:verify()
    else:
        for k,v in ASSETS.items():
            if k.startswith('data/'):check(P/k,v)
    audit();print('AUDIT_OK')
