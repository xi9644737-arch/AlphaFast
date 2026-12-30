import torch
from alpha import unit,open_residual_flow
from evidence_relation import EvidenceRelationAlpha
from frozen_action_composition import frozen_open_matrix,apply_matrix,recorded_program
torch.manual_seed(1)
X=torch.randn(2,2,20,8,dtype=torch.double)*.03
r=torch.randn(2,2,20,dtype=torch.double)*.2;b=unit(torch.randn(2,2,8,dtype=torch.double))
rate=torch.full((2,2,1),.3,dtype=torch.double)
M=frozen_open_matrix(r,b,rate)
assert torch.allclose(apply_matrix(M,X),open_residual_flow(X,r,b,rate),atol=1e-12,rtol=0)
N=frozen_open_matrix(r*2,b,rate*.5)
assert torch.allclose(apply_matrix(N@M,X),apply_matrix(N,apply_matrix(M,X)),atol=1e-12,rtol=0)
m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.03)
h=X.flatten(1);ids=torch.tensor([65,66,67])
p=m.direction(ids)
end,T=recorded_program(m,h,p)
assert torch.allclose(apply_matrix(T,X).flatten(1),end,atol=1e-12,rtol=0)
assert torch.allclose(m(ids[None].expand(2,-1),h,True)[1],end,atol=1e-12,rtol=0)
print('Frozen rank-one graph action composition and actual sequential path verified.')
