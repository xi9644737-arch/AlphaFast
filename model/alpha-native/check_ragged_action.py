import torch
from evidence_relation import EvidenceRelationAlpha
torch.manual_seed(18);m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.1);m.evidence_step.fill_(.2)
ids=torch.tensor([[65,66,67],[68,0,0]]);length=torch.tensor([3,1]);h=torch.randn(2,m.d,dtype=torch.float64)*.02
for generated in (False,True):
 z,end,trace=m.advance_batch(ids,length,h,generated)
 for i,n in enumerate(length.tolist()):
    a,b,c=m.generated(ids[i:i+1,:n],h[i:i+1]) if generated else m(ids[i:i+1,:n],h[i:i+1],True)
    assert torch.allclose(a,z[i:i+1,:n],atol=1e-10) and torch.allclose(b,end[i:i+1],atol=1e-10)
 assert torch.equal(trace[1,0],trace[1,-1])
print("Padded native actions preserve individual trajectories and inactive states.")
