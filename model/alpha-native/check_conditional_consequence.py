import torch
from evidence_relation import EvidenceRelationAlpha
torch.manual_seed(7)
m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.1)
h=torch.zeros(1,m.d,dtype=torch.float64)
q=[torch.tensor([[65,66]]),torch.tensor([[66,65]])]
y=[torch.tensor([[67,0]]),torch.tensor([[68,0]])]
M,states=m.conditional_consequences(h,q,y)
for i,s in enumerate(states):
 for j,t in enumerate(y):
    p0=m.read(s).log_softmax(-1)[0,t[0,0]]
    z,s1,_=m.generated(t[:,:1],s)
    p1=z[0,0].log_softmax(-1)[t[0,1]]
    assert torch.allclose(M[0,i,j],p0+p1,atol=1e-12)
assert torch.isfinite(torch.autograd.grad(M.sum(),m.evidence_step)[0])
print("Native conditional action probability and continuation agree.")
mass,complete,_=m.consequence(h,torch.tensor([[65,66]]))
_,direct,_=m.generated(torch.tensor([[65,66]]),h)
assert torch.allclose(complete,direct,atol=1e-12)
