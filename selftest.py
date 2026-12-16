"""Fast offline tests without touching held-out predictions."""
import ast, sys
from pathlib import Path
import numpy as np
import torch
from prepare import P, audit
from runner import contrast, snapshot, restore, atomic,device
from score import words,bleu,lcs_f1
import tempfile
def main():
    assert sys.flags.optimize==0
    tree=ast.parse((P/'runner.py').read_text())
    gen=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='generate')
    assert [a.arg for a in gen.args.args]==['net','inputs']
    assert not any(isinstance(x,ast.keyword) and x.arg in ('labels','decoder_input_ids','input_ids') for x in ast.walk(gen))
    from prepare import C
    assert not set(C['generation']).intersection(['labels','input_ids','decoder_input_ids'])
    v=torch.eye(4)
    good=contrast(v[:,None],torch.ones(4,1),v,list('abcd'),False)
    bad=contrast(v[:,None],torch.ones(4,1),v,list('abcd'),True)
    assert good<bad and torch.isfinite(bad)
    x=words('A short English sentence.')
    assert lcs_f1(x,x)==1 and lcs_f1(x,[])==0
    assert bleu([(x,x)])['BLEU_4']==1 and bleu([(x,[])])['BLEU_4']==0
    with tempfile.TemporaryDirectory() as tmp:
        net=torch.nn.Linear(2,1).to(device)
        opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
        sch=torch.optim.lr_scheduler.StepLR(opt,1)
        def step():
            opt.zero_grad()
            net(torch.randn(8,2,device=device)).square().mean().backward()
            opt.step();sch.step()
        step();p=Path(tmp)/'last.pt';atomic(snapshot(net,opt,sch,{},[1]),p)
        step();goal=net.weight.detach().clone()
        restore(p,net,opt,sch,{});step()
        assert torch.equal(goal,net.weight)
    print('SELFTEST_OK')
if __name__=='__main__': main()
