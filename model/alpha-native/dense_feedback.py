"""Shared persistent correction from genuinely revealed output-action consequences."""
import torch

def joint_margin_step(margins_fn,params,target=1.,damping=.01,trust=.6):
    """Damped dual-space local correction, finite acceptance on the same evidence.
    Margins must come from independently verified target actions through the actual model.
    No labels or probabilities are inferred from Gram geometry.
    """
    params=[p for p in params if p.requires_grad]
    m=margins_fn();need=(target-m.detach()).clamp_min(0)
    if need.numel()==0 or float(need.max())<1e-4:return dict(accepted=False,reason="target margin reached")
    rows=[]
    for i in range(m.numel()):
        gs=torch.autograd.grad(m[i],params,retain_graph=i+1<m.numel(),allow_unused=True)
        rows.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for p,g in zip(params,gs)]))
    J=torch.stack(rows);G=J@J.T
    lam=G.diagonal().mean().clamp_min(1e-8)*damping
    d=J.T@torch.linalg.solve(G+lam*torch.eye(len(need),device=G.device,dtype=G.dtype),need)
    d*=min(1.,trust/max(float(d.norm()),1e-12))
    snap=[p.detach().clone() for p in params]
    old=float(need.square().sum())
    @torch.no_grad()
    def write(scale):
        off=0
        for p,b in zip(params,snap):
            n=p.numel();p.copy_(b+d[off:off+n].view_as(p)*scale);off+=n
    try:
        for k in (1.,.5,.25,.125,.0625):
            write(k)
            with torch.no_grad():new=float((target-margins_fn()).clamp_min(0).square().sum())
            if new<old:return dict(accepted=True,old=old,new=new,step=float(d.norm())*k,evidence=len(need))
        write(0.)
        return dict(accepted=False,old=old,new=old)
    except BaseException:
        write(0.)
        raise
