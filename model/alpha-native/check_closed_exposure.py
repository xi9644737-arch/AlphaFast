"""Check finite exposure of the same closed action (mathematical only)."""
import torch
from alpha import local_reorganize

def main():
    g=torch.Generator().manual_seed(92)
    X=torch.randn(32,2,20,8,generator=g,dtype=torch.float64)
    X=X/torch.linalg.matrix_norm(X,ord=2)[...,None,None]*.9
    X.requires_grad_()
    z=torch.zeros(32,2,1,dtype=X.dtype);o=torch.ones_like(z)
    Y=local_reorganize(X,exposure=z)
    B=local_reorganize(X,exposure=o)
    C=local_reorganize(X)
    t=torch.rand(32,2,1,generator=g,dtype=X.dtype,requires_grad=True)
    Z,R,*_=local_reorganize(X,details=True,exposure=t)
    identity=(Y-X).abs().max();old=(B-C).abs().max()
    err=(R.transpose(-1,-2)@R-torch.eye(8,dtype=X.dtype)).abs().max()
    assert max(identity,old,err)<1e-10
    assert torch.isfinite(torch.autograd.grad(Z.square().sum(),(X,t))[0]).all()
    print('zero exposure error',float(identity.detach()),'full exposure difference',float(old.detach()),'orthogonality error',float(err.detach()))
if __name__=='__main__':main()