"""Algebraic equivalence of the original matrix flow and half-rapidity form."""
import torch
from alpha import endpoint_boost_coordinate,endpoint_open_generator,generator_boost_coordinate,open_residual_flow,rational_open_flow,mv
def main():
    rng=torch.Generator().manual_seed(71)
    X=torch.randn(128,20,8,generator=rng,dtype=torch.float64);X=X/torch.linalg.matrix_norm(X,ord=2)[:,None,None]*.95
    b=torch.randn(128,8,generator=rng,dtype=torch.float64);b=b/b.norm(dim=-1,keepdim=True)
    q=mv(X,b);target=torch.randn(128,20,generator=rng,dtype=torch.float64);target=target/target.norm(dim=-1,keepdim=True)*.9
    target=(q+.7*(target-q)).requires_grad_(True)
    Y=open_residual_flow(X,endpoint_open_generator(q,target),b,torch.ones_like(q[:,:1]))
    Z=rational_open_flow(X,endpoint_boost_coordinate(q,target),b)
    err=(Y-Z).abs().max()
    ga,=torch.autograd.grad(Y.square().sum(),target,retain_graph=True)
    gb,=torch.autograd.grad(Z.square().sum(),target)
    assert err<1e-9 and (ga-gb).abs().max()<1e-8
    r=torch.randn_like(q)*.2
    E=open_residual_flow(X,r,b,torch.ones_like(q[:,:1]));D=rational_open_flow(X,generator_boost_coordinate(r),b)
    assert (E-D).abs().max()<1e-9
    print('full matrix equivalent',float(err),'grad max difference',float((ga-gb).abs().max()))
if __name__=='__main__':main()
