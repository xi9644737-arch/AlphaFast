"""Paired conditional consequence algebra: identical states cost the margin."""
import torch
from evidence_relation import EvidenceRelationAlpha
from batched_native_feedback import reusable_feedback_objective,outcome_nll_from_state,trajectory_consequence_objective

def main():
    torch.manual_seed(123);m=EvidenceRelationAlpha().double()
    with torch.no_grad():m.code.normal_(std=.01)
    h=torch.zeros(1,m.d,dtype=torch.float64)
    ex=[(h,'a','x'),(h,'a','yz')]
    loss=reusable_feedback_objective(m,ex,observation_weight=0.)
    pair=reusable_feedback_objective(m,ex,observation_weight=0.,paired_outcomes=[(0,1),(1,0)],paired_weight=1.)
    assert (pair-loss-.15).abs()<1e-12
    g=torch.autograd.grad(loss,m.rec.weight,retain_graph=True)[0]
    gp=torch.autograd.grad(pair,m.rec.weight)[0]
    assert (g-gp).abs().max()<1e-10
    print('same-context paired margin and cancellation',float((pair-loss-.15).abs().detach()),float((g-gp).abs().max()))
    ex=[(h,'aq','x'),(h,'ar','y'),(h,'bq','z'),(h,'br','w')]
    full=reusable_feedback_objective(m,ex,observation_weight=0.,checkpoint_groups=[(0,1),(2,3)],paired_outcomes=[(0,2)],paired_weight=1.)
    branch=trajectory_consequence_objective(m,[(h,[('a',[('q','x'),('r','y')])]),(h,[('b',[('q','z'),('r','w')])])],compare_repeated_queries=False,paired_outcomes=[(0,2)],paired_weight=1.)
    gf=torch.autograd.grad(full,m.rec.weight,retain_graph=True)[0]
    gb=torch.autograd.grad(branch,m.rec.weight)[0]
    assert (full-branch).abs()<1e-12 and (gf-gb).abs().max()<1e-10
    print('shared source prefix exact conditional loss/gradient',float((full-branch).abs().detach()),float((gf-gb).abs().max()))
if __name__=='__main__':main()
