import torch
from partial_evidence import conditional,observe,interval,advance
# Algebraic fixture, not a capability task.
Y=torch.tensor([[[.2,.35,.1],[.4,.1,-.2],[0.,.3,.15]]],dtype=torch.float64)
R=Y.transpose(-1,-2)@Y
v=torch.tensor([[1.,0.,0.]],dtype=Y.dtype);w=torch.tensor([[0.,1.,0.]],dtype=Y.dtype)
n=torch.tensor([0.,0.,1.],dtype=Y.dtype)
t=(n@Y[0]@v[0]).reshape(1);t1=(n@Y[0]@w[0]).reshape(1)
base=conditional(R,torch.zeros(1,3,0,dtype=Y.dtype),torch.zeros(1,0,dtype=Y.dtype))
one=observe(*base,v,t)
assert float(interval(*one,v)[1])<1e-7 and float(interval(*base,v)[1])>0
assert torch.equal(one[0],base[0]) # zero deviation, real evidence
a=observe(*one,w,t1);b=observe(*observe(*base,w,t1),v,t)
c=conditional(R,torch.stack((v,w),-1),torch.stack((t,t1),-1))
assert all(torch.allclose(x,z,atol=1e-12) for x,z in zip(a,b))
assert all(torch.allclose(x,z,atol=1e-12) for x,z in zip(a,c))
L=torch.tensor([[[1.,.2,0],[.1,1.,.3],[0,.1,1.]]],dtype=Y.dtype)
p=advance(*a,L);truth=n@(Y@L)[0]
radius=(p[1].diagonal(dim1=-2,dim2=-1)*p[2].unsqueeze(-1)).clamp_min(0).sqrt()
assert ((truth-p[0]).abs()<=radius+1e-10).all()
try: observe(*base,v,torch.tensor([1.],dtype=Y.dtype))
except ValueError: pass
else: raise AssertionError("impossible observation accepted")
print("Partial evidence: zero deviation still informs, order and re-derivation agree, transport bounded.")
