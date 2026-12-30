"""Exact native finite endpoint math; not a capability benchmark."""
import torch
from alpha import endpoint_open_generator,open_residual_flow,mv
def main():
    rng=torch.Generator().manual_seed(29)
    X=torch.randn(128,20,8,generator=rng,dtype=torch.float64)
    X=X/torch.linalg.matrix_norm(X,ord=2)[:,None,None]*.95
    b=torch.randn(128,8,generator=rng,dtype=torch.float64);b=b/b.norm(dim=-1,keepdim=True)
    q=mv(X,b)
    target=torch.randn(128,20,generator=rng,dtype=torch.float64)
    target=target/target.norm(dim=-1,keepdim=True)*.9
    desired=q+.6*(target-q)
    gen=endpoint_open_generator(q,desired)
    Y=open_residual_flow(X,gen,b,torch.ones_like(q[:,:1]))
    err=(mv(Y,b)-desired).abs().max()
    assert err<1e-9,err
    assert torch.linalg.matrix_norm(Y,ord=2).max()<1
    fixed=q.detach().requires_grad_(True)
    gen=endpoint_open_generator(q,fixed)
    assert gen.abs().max()==0
    gen.sum().backward()
    assert torch.isfinite(fixed.grad).all()
    print('finite endpoint maximum error',float(err),'coincident gradient finite, spectral ball preserved')
if __name__=='__main__':main()
