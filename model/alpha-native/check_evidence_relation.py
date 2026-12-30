import torch
from shared_relation import SharedRelationAlpha
from evidence_relation import EvidenceRelationAlpha
torch.manual_seed(23)
a=SharedRelationAlpha().double();b=EvidenceRelationAlpha().double()
b.load_state_dict(a.state_dict(),strict=False)
# Generic numerical identity only, no language task.
with torch.no_grad():a.code.normal_(std=.1);b.load_state_dict(a.state_dict(),strict=False)
x=torch.tensor([[65,66,67]]);h=torch.linspace(-.02,.02,a.d,dtype=torch.float64).reshape(1,-1)
old=a(x,h,True);new=b(x,h,True)
assert max(float((u-v).abs().max()) for u,v in zip(old,new))<1e-10
g=torch.autograd.grad(new[1].square().sum(),b.evidence_step)[0]
assert torch.isfinite(g)
# At a positive infinitesimal step, tangent PSD preconditioning is descent for local squared residual.
X=torch.tensor([[.2,.1],[.1,.3]],dtype=torch.float64);v=torch.tensor([.6,.8],dtype=X.dtype);t=torch.tensor([.22,.1],dtype=X.dtype)
d=t-X@v;g=X.T@d;g=g-v*(v@g);D=torch.eye(2,dtype=X.dtype)-X.T@X;u=D@g;u-=v*(v@u)
assert float(-2*g@u)<=1e-14
print("Evidence-conditioned native direction: zero-step migration and tangent descent identity passed.")
