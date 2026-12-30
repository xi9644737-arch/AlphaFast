"""Finite ordered composition for frozen native rank-one open and right actions.

The action arguments are state-dependent in the actual model. These matrices describe
a path after its arguments have been computed; they are not automatically reusable
at another state or cheaper than the state-dependent recurrence.
"""
import torch
from alpha import outer,open_residual_flow,local_reorganize

def frozen_open_matrix(r,b,rate):
    x=rate.square()*r.square().sum(-1,keepdim=True)
    u=x.clamp_min(1e-6).sqrt()
    S=torch.where(x<1e-6,1+x/6+x.square()/120,torch.sinh(u)/u)
    C=torch.where(x<1e-6,.5+x/24+x.square()/720,2*(torch.sinh(u/2)/u).square())
    A=torch.eye(r.shape[-1],device=r.device,dtype=r.dtype)+(rate.square()*C).unsqueeze(-1)*outer(r,r)
    B=(rate*S).unsqueeze(-1)*outer(r,b)
    D=torch.eye(b.shape[-1],device=b.device,dtype=b.dtype)+(x*C).unsqueeze(-1)*outer(b,b)
    return torch.cat((torch.cat((A,B),-1),torch.cat((B.transpose(-1,-2),D),-1)),-2)

def apply_matrix(M,X):
    m,k=X.shape[-2:]
    top=M[...,:m,:m]@X+M[...,:m,m:]
    den=M[...,m:,:m]@X+M[...,m:,m:]
    return torch.linalg.solve(den.transpose(-1,-2),top.transpose(-1,-2)).transpose(-1,-2)

def recorded_step(model,h,o):
    X,r,b,rate=model.open_arguments(h,o)
    Y=open_residual_flow(X,r,b,rate)
    out,R,*_=local_reorganize(Y,details=True)
    B=frozen_open_matrix(r,b,rate)
    m=X.shape[-2]
    # Right multiplication by the actual R is graph-transform denominator R^{-1};
    # use solve rather than assuming perfect finite-precision orthogonality.
    M=torch.cat((B[...,:m,:],torch.linalg.solve(R,B[...,m:,:])),-2)
    return out.flatten(1),M

def recorded_program(model,h,directions):
    """Sequentially record a single actual path, then compose its frozen steps."""
    X=h.reshape(-1,model.n_relations,model.rel_m,model.k)
    n=model.rel_m+model.k
    M=torch.eye(n,device=h.device,dtype=h.dtype).expand(*X.shape[:-2],n,n).clone()
    s=h
    for o in directions:
        s,T=recorded_step(model,s,o.expand(h.shape[0],-1))
        M=T@M
    return s,M
