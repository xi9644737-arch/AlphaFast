"""Finite directional and real first-divergence algebra; not a model benchmark."""
import math,torch
from action_coordinate_correction import finite_descent_scale
from batched_native_feedback import first_actual_divergence,batched_decision_cost
from actual_decision import actual_decision_margins
from evidence_relation import EvidenceRelationAlpha

def main():
    q=lambda s:10-4*s+.5*s*s
    a,v,n,r=finite_descent_scale(10,4.,8.,q)
    assert a==4 and v==2 and n==2 and r==.5
    a,v,n,r=finite_descent_scale(10,4.,2.,q)
    assert a==2 and v==4
    a,v,n,r=finite_descent_scale(10,4.,8.,lambda s:float('nan'))
    assert a==0 and v==10 and n<=5
    assert first_actual_divergence([1,2],True,[1,2,0]) is None
    assert first_actual_divergence([1],True,[1,2,0])==(1,1)
    assert first_actual_divergence([1,3],False,[1,2,0])==(1,0)
    assert first_actual_divergence([1,2,3],False,[1,2,0])==(2,1)
    assert first_actual_divergence([1],False,[1,2,0]) is None
    m=EvidenceRelationAlpha();tt=[m.encode('ab')+[0],m.encode('a')+[0]]
    z=torch.randn(2,3,m.vocab_size,dtype=torch.float64,requires_grad=True)
    base=batched_decision_cost(m,z,tt);plus=batched_decision_cost(m,z,tt,[(1,0),(1,1)],1.)
    refs=[]
    for i,t in enumerate(tt):
        ms,labels=actual_decision_margins(m,z[i,:len(t)],torch.tensor(t));idx=labels.index((1,'content' if i==0 else 'stop'));refs.append(torch.nn.functional.softplus(.3-ms[idx]))
    ref=torch.stack(refs);assert torch.allclose(plus-base,ref,atol=1e-12,rtol=0)
    assert torch.allclose(torch.autograd.grad((plus-base).sum(),z,retain_graph=True)[0],torch.autograd.grad(ref.sum(),z)[0],atol=1e-12,rtol=0)
    print('finite quadratic and rejection, causal first observed decision and gradient passed')
if __name__=='__main__':main()
