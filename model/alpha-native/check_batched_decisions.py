"""Exact ragged legality and gradient check; not a model capability test."""
import torch
import torch.nn.functional as F
from evidence_relation import EvidenceRelationAlpha
from actual_decision import actual_decision_margins
from batched_native_feedback import batched_decision_cost,answer_context_reference,reusable_feedback_objective

def main():
    torch.manual_seed(41)
    m=EvidenceRelationAlpha(['中'])
    targets=[m.encode(a)+[0] for a in ('hello','中文','😀','', 'a梨b')]
    z=torch.randn(len(targets),max(map(len,targets)),m.vocab_size,dtype=torch.float64,requires_grad=True)
    ref=[]
    for i,t in enumerate(targets):
        d,_=actual_decision_margins(m,z[i,:len(t)],torch.tensor(t))
        g=F.softplus(.3-d);ref.append(.5*(g.mean()+g.max()))
    ref=torch.stack(ref);got=batched_decision_cost(m,z,targets)
    gr=torch.autograd.grad(ref.sum(),z,retain_graph=True)[0]
    gg=torch.autograd.grad(got.sum(),z)[0]
    assert (ref-got).abs().max()<1e-12
    assert (gr-gg).abs().max()<1e-12 and torch.isfinite(gg).all()
    print('cost error',float((ref-got).abs().max().detach()),'gradient error',float((gr-gg).abs().max()))
    m=m.double().eval()
    with torch.no_grad():m.code.normal_(std=.01)
    h=torch.zeros(1,m.d,dtype=torch.float64)
    examples=[(h,'a','x'),(h,'ab','中文')]
    reference=answer_context_reference(m,examples)
    assert not reference.requires_grad
    base=reusable_feedback_objective(m,examples,observation_weight=0.)
    extra=reusable_feedback_objective(m,examples,observation_weight=0.,reference_nll=reference,conditional_weight=1.)
    err=(extra-base-.1).abs().detach();assert err<1e-12
    print('fixed reference identity error',float(err))
if __name__=='__main__':main()
