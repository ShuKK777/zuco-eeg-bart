"""Aggregate paired subjects, never pool seeds or trials as independent people."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import C,P,digest

METRICS=['ROUGE_L_F1','BERTScore_F1']
def stats(x):
    x=np.asarray(x,dtype=float)
    if len(x)<2 or not np.isfinite(x).all(): raise ValueError('invalid subject vector')
    rng=np.random.default_rng(312)
    lo,hi=np.quantile(rng.choice(x,size=(10000,len(x)),replace=True).mean(1),[.025,.975])
    signs=np.array(list(product([-1,1],repeat=len(x))))
    p=np.mean(np.abs(signs@x)>=abs(x.sum())-1e-12)
    return dict(n=len(x),mean=x.mean(),sd=x.std(ddof=1),positive=int((x>0).sum()),
                ci_low=lo,ci_high=hi,p_signflip=p)
def build(root,dest,seeds):
    frames=[];cost=[];curves=[]
    for split,arm,s in product(['by_text','by_subject'],C['arms'],seeds):
        path=root/split/arm/str(s);r=path/'results'
        if not (r/'COMPLETE').exists():raise RuntimeError(f'Incomplete cell: {path}')
        if (r/'COMPLETE').read_text().strip()!=digest(path/'predictions.jsonl'):raise ValueError(path)
        d=pd.read_csv(r/'subjects.csv')
        assert set(d.condition)==set(C['controls']+['matched','real_matched_subset'])
        assert not d.duplicated(['condition','subject']).any()
        assert (d.groupby('condition').size()==(12 if split=='by_text' else 3)).all()
        frames.append(d.assign(split=split,arm=arm,seed=s))
        history=pd.DataFrame(json.loads((path/'history.json').read_text()))
        assert history.epoch.tolist()==list(range(1,31))
        curves.append(history.assign(split=split,arm=arm,seed=s))
        cost.append(dict(split=split,arm=arm,seed=s,train_dev_hours=history.seconds.sum()/3600,
                         best_epoch=history.iloc[-1].best_epoch,min_dev=history.dev_ce.min(),
                         generation_hours=json.loads((path/'generation.json').read_text())['seconds']/3600))
    dest.mkdir(exist_ok=True,parents=True)
    allrows=pd.concat(frames);allrows.to_csv(dest/'all_subjects.csv',index=False)
    pd.DataFrame(cost).to_csv(dest/'cost.csv',index=False)
    metrics=[k for k in allrows if k not in ['split','subject','arm','condition','seed','n']]
    raw=allrows.groupby(['split','arm','condition','subject'])[metrics].mean()
    raw.groupby(level=[0,1,2]).agg(['mean','std']).to_csv(dest/'course_table.csv')
    diffs=[];seed_summary=[];per_person=[]
    for split in ['by_text','by_subject']:
        for metric in METRICS:
            a=allrows[allrows.split==split].pivot(index=['seed','subject'],columns=['arm','condition'],values=metric)
            def gain(arm):return a[arm,'real_matched_subset']-a[arm,'matched']
            tests={'align_vs_clip_gain':gain('align')-gain('clip'),
                   'align_vs_placebo_gain':gain('align')-gain('placebo'),
                   'align_vs_clip_real':a['align','real']-a['clip','real'],
                   'clip_vs_base_real':a['clip','real']-a['base','real'],
                   'align_vs_base_real':a['align','real']-a['base','real']}
            for arm in C['arms']:
                tests[arm+'_matched_gain']=gain(arm)
                for cond in ('shuffled','noise','zero'):
                    tests[arm+'_minus_'+cond]=a[arm,'real']-a[arm,cond]
            for test,v in tests.items():
                key=dict(split=split,metric=metric,contrast=test)
                assert v.notna().all()
                u=v.groupby('subject').mean()
                diffs.append(dict(**key,**stats(u)))
                for sub,val in u.items():per_person.append(dict(**key,subject=sub,delta=val))
                for k,z in v.groupby('seed'):seed_summary.append(dict(**key,seed=k,mean=z.mean(),sd=z.std()))
    table=pd.DataFrame(diffs)
    primary=(table.split=='by_text')&(table.contrast=='align_vs_clip_gain')
    rank=table.loc[primary].sort_values('p_signflip').index
    assert len(rank)==2
    table.loc[rank,'holm_p']=np.minimum(1,np.maximum.accumulate(table.loc[rank,'p_signflip'].to_numpy()*[2,1]))
    table.to_csv(dest/'paired_tests.csv',index=False)
    pd.DataFrame(seed_summary).to_csv(dest/'by_seed.csv',index=False)
    pd.DataFrame(per_person).to_csv(dest/'individual_changes.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    curves=pd.concat(curves)
    colors=['#455A64','#007A80','#4355BA','#BC6033']
    for col,split in enumerate(['by_text','by_subject']):
        ax=axs[0,col]
        for color,arm in zip(colors,C['arms']):
            sub=curves[(curves.split==split)&(curves.arm==arm)].groupby('epoch').dev_ce
            y=sub.mean();sd=sub.std().fillna(0)
            ax.plot(y.index,y,label=arm,color=color)
            if len(seeds)>1:ax.fill_between(y.index,y-sd,y+sd,color=color,alpha=.14)
        ax.set(title=split.replace('_',' '),xlabel='Epoch',ylabel='Validation cross-entropy (lower)')
        ax.legend(frameon=False,ncol=2,fontsize=8)
        ax=axs[1,col];ax.axhline(0,color='#889198',linewidth=.8)
        for j,metric in enumerate(METRICS):
            vals=table[(table.split==split)&(table.metric==metric)].set_index('contrast').loc[[a+'_matched_gain' for a in C['arms']]]
            ax.errorbar(np.arange(4)+(j-.5)*.14,vals['mean'],yerr=vals.sd,fmt='o',capsize=4,color=colors[j+1],label=metric)
        ax.set_xticks(range(4),list(C['arms']));ax.set_ylabel('Real − length-matched swap (higher)')
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f'Validation by epoch • paired EEG gain ± subject SD • {len(seeds)} seed(s)')
    fig.savefig(dest/'diagnostics.png',dpi=200);plt.close(fig)
    print(table.loc[primary].to_string(index=False))
if __name__=='__main__':
    root=P/'runs'
    seeds=[s for s in C['seeds'] if any(root.glob(f'*/*/{s}/results/COMPLETE'))]
    if not seeds:raise SystemExit('No finished runs')
    build(root,P/'reports'/('-'.join(map(str,seeds))),seeds)
