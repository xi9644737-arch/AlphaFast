"""Mathematical checks for the native evidence generator, not capability tests."""
import torch
from alpha import innovation_residual

def main():
    g=torch.Generator().manual_seed(19)
    q=torch.randn(128,20,generator=g,dtype=torch.float64)
    r=torch.randn(128,20,generator=g,dtype=torch.float64)
    for strength in (0.,.2,1.):
        p=innovation_residual(q,r,strength)
        assert (p.square().sum(-1)<=r.square().sum(-1)+1e-12).all()
        assert ((p*r).sum(-1)>=-1e-12).all()
        assert torch.equal(innovation_residual(q,torch.zeros_like(q),strength),torch.zeros_like(q))
    assert torch.equal(innovation_residual(q,r,0.),r)
    assert torch.equal(innovation_residual(torch.zeros_like(q),r),r)
    print('innovation residual: nonexpansive, positive semidefinite, zero and legacy limits')
if __name__=='__main__':main()
