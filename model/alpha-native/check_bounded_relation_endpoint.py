"""Mathematical finite ray cap and actual endpoint innovation (no ability test)."""
import torch
from alpha import bounded_relation_endpoint,innovation_residual,endpoint_boost_coordinate,rational_open_flow,mv

def main():
    q=torch.tensor([[.99,0.],[.2,.1],[.99,0.]],dtype=torch.float64)
    d=torch.tensor([[.0,.2],[.1,-.2],[0.,0.]],dtype=q.dtype,requires_grad=True)
    y=bounded_relation_endpoint(q,d)
    assert y.square().sum(-1).max()<=1-2e-5+1e-12
    assert torch.allclose(y[1:],q[1:]+d[1:],atol=1e-14,rtol=0)
    assert torch.isfinite(torch.autograd.grad(y.square().sum(),d)[0]).all()
    X=torch.tensor([[[.65,0.],[0.,.2]]],dtype=q.dtype)
    b=torch.tensor([[1.,0.]],dtype=q.dtype); u=mv(X,b)
    r=torch.tensor([[.2,.05]],dtype=q.dtype)
    v=innovation_residual(u,r,.5)
    t=bounded_relation_endpoint(u,.4*v)
    Y=rational_open_flow(X,endpoint_boost_coordinate(u,t),b)
    assert torch.allclose(mv(Y,b),t,atol=1e-12,rtol=0)
    assert (t-(u+.4*r)).norm()>1e-4
    print('ray cap norm2',float(y[0].square().sum()),'endpoint error',float((mv(Y,b)-t).abs().max()),'innovation change',float((t-u-.4*r).norm()))
if __name__=='__main__':main()