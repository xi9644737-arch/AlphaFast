"""Finite correction in effective input/readout coordinates, not a new inference path."""
import torch

class ActionCoordinates:
    """Represent a shared row as (W,O), O=W A^T+R, using exact compensation.
    A is the same recurrent matrix. No new persistent parameters.
    The Euclidean metric in these coordinates is a candidate, not canonical.
    """
    def __init__(self,model):
        self.model=model
        self.params=[p for p in model.parameters() if p.requires_grad]
        self.c=next(i for i,p in enumerate(self.params) if p is model.code)
        self.a=next(i for i,p in enumerate(self.params) if p is model.rec.weight)
        self.d=model.d
        self.base=[p.detach().clone() for p in self.params]
        self.W,self.R=self.base[self.c].split((self.d,model.m+model.k),-1)
        self.A=self.base[self.a]
        self.O=self.W@self.A.T+self.R

    def row(self,value,retain_graph=True):
        gs=torch.autograd.grad(value,self.params,retain_graph=retain_graph,allow_unused=True)
        gs=[torch.zeros_like(p) if g is None else g for p,g in zip(self.params,gs)]
        gw,go=gs[self.c].split((self.d,self.model.m+self.model.k),-1)
        gs[self.c]=torch.cat((gw-go@self.A,go),-1)
        gs[self.a]=gs[self.a]-go.T@self.W
        return torch.cat([g.reshape(-1) for g in gs])

    @torch.no_grad()
    def write(self,delta,scale=1.):
        pieces=[];offset=0
        for p in self.params:
            n=p.numel();pieces.append(delta[offset:offset+n].view_as(p)*scale);offset+=n
        for p,b,v in zip(self.params,self.base,pieces):
            p.copy_(b+v)
        dw,do=pieces[self.c].split((self.d,self.model.m+self.model.k),-1)
        W=self.W+dw;O=self.O+do;A=self.model.rec.weight
        self.model.code.copy_(torch.cat((W,O-W@A.T),-1))

def minimum_inequality_step(J,need,sweeps=120):
    """Hildreth dual coordinate ascent for min ||delta|| subject to J delta >= need.
    Feasibility is not presumed; return actual linear residual and step.
    """
    G=(J@J.T).detach().double().cpu()
    b=need.detach().double().cpu()
    x=torch.zeros_like(b)
    for _ in range(sweeps):
        for i in range(len(b)):
            if G[i,i]>1e-20:
                x[i]=(x[i]+(b[i]-G[i]@x)/G[i,i]).clamp_min(0.)
    delta=J.T@x.to(J)
    residual=need-J@delta
    return delta,residual
def correct_decisions(model,margins_fn,target=.2,active_window=.65,trust=1.5,sweeps=180):
    """Use only the near-boundary constraints to propose a step; verify every
    supplied constraint on actual recomputation. Existing positive decisions
    may move, but cannot cross zero. No inference-time correction or label input.
    """
    if active_window < target or trust<=0:raise ValueError('invalid correction bounds')
    coordinates=ActionCoordinates(model)
    mm=margins_fn()
    if mm.ndim!=1 or not mm.numel():raise ValueError('expected nonempty actual margins')
    v=mm.detach()
    if not torch.isfinite(v).all():raise ValueError('nonfinite actual margin')
    active=torch.where(v<active_window)[0].tolist()
    if not active or bool((v>=target).all()):return dict(accepted=False,reason='target margins reached')
    J=torch.stack([coordinates.row(mm[i],j+1<len(active)) for j,i in enumerate(active)])
    delta,residual=minimum_inequality_step(J,(target-v)[active],sweeps)
    norm=float(delta.norm());scale=min(1.,trust/max(norm,1e-12))
    old=float((target-v).clamp_min(0).square().sum());worst=float(v.min())
    trials=[]
    try:
        for k in (scale,.5*scale,.25*scale,.125*scale):
            coordinates.write(delta,k)
            with torch.no_grad():new=margins_fn()
            cost=float((target-new).clamp_min(0).square().sum())
            preserved=bool((new[v>0]>0).all())
            trials.append(dict(scale=k,new=cost,worst=float(new.min()),preserved=preserved))
            if preserved and cost<old and float(new.min())>worst:
                return dict(accepted=True,active=len(active),norm=norm,linear_residual=float(residual.max()),old=old,trials=trials)
        coordinates.write(delta,0.)
        return dict(accepted=False,active=len(active),norm=norm,linear_residual=float(residual.max()),old=old,trials=trials)
    except BaseException:
        coordinates.write(delta,0.)
        raise