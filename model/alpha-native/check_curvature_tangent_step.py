"""Finite spherical local fit guarantee; no language benchmark."""
import torch
from alpha import curvature_tangent_step,mv
def main():
    g=torch.Generator().manual_seed(61)
    X=torch.randn(256,20,8,generator=g,dtype=torch.float64)
    X=X/torch.linalg.matrix_norm(X,ord=2)[:,None,None]*.999
    b=torch.randn(256,8,generator=g,dtype=torch.float64);b=b/b.norm(dim=-1,keepdim=True)
    p=torch.randn(256,20,generator=g,dtype=torch.float64);p=p/p.norm(dim=-1,keepdim=True)*.8
    old=(p-mv(X,b)).square().sum(-1)
    bb=curvature_tangent_step(X,b,p,torch.tensor(-.5,dtype=p.dtype))
    new=(p-mv(X,bb)).square().sum(-1)
    assert (new<=old+1e-12).all()
    assert (bb.norm(dim=-1)-1).abs().max()<1e-12
    v=curvature_tangent_step(X,b,mv(X,b),torch.tensor(.5,dtype=p.dtype))
    assert (v-b).abs().max()<1e-12
    S=X.transpose(-1,-2)@X;C=torch.eye(8,dtype=X.dtype)-S+S.square().sum((-1,-2)).sqrt()[:,None,None]*torch.eye(8,dtype=X.dtype)
    assert torch.linalg.eigvalsh(C).min()>=1-1e-12
    print('finite fit decrease',float((old-new).min()),'unit error',float((bb.norm(dim=-1)-1).abs().max()),'curvature floor',float(torch.linalg.eigvalsh(C).min()))
if __name__=='__main__':main()
