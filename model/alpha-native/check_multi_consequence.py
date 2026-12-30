"""Check shared observed checkpoint and duplicate evidence semantics, not model ability."""
import torch
from evidence_relation import EvidenceRelationAlpha
from batched_native_feedback import trajectory_consequence_objective

def main():
    torch.set_num_threads(1);torch.manual_seed(9)
    m=EvidenceRelationAlpha().double().eval()
    with torch.no_grad():m.code.normal_(std=.01)
    h=torch.zeros(1,m.d,dtype=torch.float64)
    a=trajectory_consequence_objective(m,[(h,[('a','q','x')])])
    b=trajectory_consequence_objective(m,[(h,[('a',[('q','x'),('q','x')])])])
    c=trajectory_consequence_objective(m,[(h,[('a','r','y')])])
    d=trajectory_consequence_objective(m,[(h,[('a',[('q','x'),('r','y')])])])
    eq=(a-b).abs();mean=(d-(a+c)/2).abs()
    assert eq<1e-10 and mean<1e-9
    ga=torch.autograd.grad((a+c)/2,m.rec.weight,retain_graph=True)[0]
    gd=torch.autograd.grad(d,m.rec.weight)[0]
    err=(ga-gd).abs().max();assert err<1e-8 and torch.isfinite(gd).all()
    print('duplicate error',float(eq.detach()),'checkpoint mean error',float(mean.detach()),'gradient error',float(err.detach()))
if __name__=='__main__':main()