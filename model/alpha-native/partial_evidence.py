"""Partial evidence in one fixed residual field: exact measurements, no learned policy. Assume feasible unit target in the anchor complement; ambient-dimension feasibility must be checked externally. Numerical rank thresholds are absolute for these reference checks, not general noisy-evidence guarantees."""
import torch

def conditional(R,V,t):
    # Store independent measurement directions and measured scalars; expand only on demand.
    if V.shape[-1]==0:
        return torch.zeros_like(R[...,0,:]),R,torch.ones_like(R[...,0,0])
    N=V.transpose(-1,-2)@R@V
    if torch.linalg.eigvalsh(N).min()<=1e-12:
        raise ValueError("unresolved independent evidence")
    H=torch.linalg.solve(N,V.transpose(-1,-2)@R)
    m=(t.unsqueeze(-2)@H).squeeze(-2)
    D=R-R@V@H
    q=1-(t.unsqueeze(-2)@torch.linalg.solve(N,t.unsqueeze(-1))).squeeze(-1).squeeze(-1)
    if q.min() < -1e-10: raise ValueError("inconsistent measurement")
    return m,(D+D.transpose(-1,-2))/2,q.clamp_min(0)

def observe(m,D,q,v,t):
    dv=(D@v.unsqueeze(-1)).squeeze(-1);s=(v*dv).sum(-1);delta=t-(m*v).sum(-1)
    if (s<=1e-12).any(): raise ValueError("direction not reliably independent")
    if (delta.square()>q*s+1e-12).any():raise ValueError("inconsistent measurement")
    return m+(delta/s).unsqueeze(-1)*dv,D-dv.unsqueeze(-1)*dv.unsqueeze(-2)/s[...,None,None],(q-delta.square()/s).clamp_min(0)

def interval(m,D,q,b):
    return (m*b).sum(-1),(q*(b*(D@b.unsqueeze(-1)).squeeze(-1)).sum(-1)).clamp_min(0).sqrt()

def advance(m,D,q,L):
    return (m.unsqueeze(-2)@L).squeeze(-2),L.transpose(-1,-2)@D@L,q
