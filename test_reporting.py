"""Synthetic unit checks for the statistics and semantic model. No test-split generation."""
import json,tempfile
from pathlib import Path
import pandas as pd,numpy as np
from report import build,stats,product,C,digest
from score import semantic
def test():
    scores=semantic(pd.DataFrame({'reference':['a simple example']*3,'prediction':['a simple example','','somebody ran']}))
    assert np.isclose(scores[0],1) and scores[1]==0 and scores[2]<1
    assert stats(np.ones(3))['p_signflip']==.25
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        for split,arm,s in product(['by_text','by_subject'],C['arms'],[312]):
            p=root/split/arm/str(s);r=p/'results';r.mkdir(parents=True)
            (p/'predictions.jsonl').write_text('synthetic\n')
            (r/'COMPLETE').write_text(digest(p/'predictions.jsonl'))
            (p/'history.json').write_text(json.dumps([dict(epoch=e,seconds=1,dev_ce=1/e,best_epoch=e) for e in range(1,31)]))
            (p/'generation.json').write_text('{"seconds":1}')
            rows=[]
            for sub,c in product(range(3 if split=='by_subject' else 12),C['controls']+['matched','real_matched_subset']):
                value=float(arm=='align' and c.startswith('real'))
                rows.append(dict(subject=sub,condition=c,n=10,ROUGE_L_F1=value,BERTScore_F1=value))
            pd.DataFrame(rows).to_csv(r/'subjects.csv',index=False)
        build(root,root/'test-report',[312])
        a=pd.read_csv(root/'test-report/paired_tests.csv')
        assert (a[a.contrast=='align_vs_clip_gain']['mean']==1).all()
    print('SYNTHETIC_REPORT_OK')
if __name__=='__main__':test()
