"""Finite correction in effective input/readout coordinates, not a new inference path."""
import torch,copy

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
        self.s=next(i for i,p in enumerate(self.params) if p is model.sensor.weight)
        self.v=next(i for i,p in enumerate(self.params) if p is model.visual_residual)
        self.d=model.d
        self.base=[p.detach().clone() for p in self.params]
        self.W,self.R=self.base[self.c].split((self.d,model.m+model.k),-1)
        self.A=self.base[self.a]
        self.O=self.W@self.A.T+self.R
        self.S=self.base[self.s];self.V=self.S.T@self.A.T+self.base[self.v]

    def row(self,value,retain_graph=True):
        gs=torch.autograd.grad(value,self.params,retain_graph=retain_graph,allow_unused=True)
        gs=[torch.zeros_like(p) if g is None else g for p,g in zip(self.params,gs)]
        gw,go=gs[self.c].split((self.d,self.model.m+self.model.k),-1)
        gs[self.c]=torch.cat((gw-go@self.A,go),-1)
        gv=gs[self.v]
        gs[self.s]=gs[self.s]-self.A.T@gv.T
        gs[self.a]=gs[self.a]-go.T@self.W-gv.T@self.S.T
        return torch.cat([g.reshape(-1) for g in gs])

    @torch.no_grad()
    def proposal_delta(self,protect_visual=False):
        pieces=[p.detach()-b for p,b in zip(self.params,self.base)]
        W,R=self.model.code.detach().split((self.d,self.model.m+self.model.k),-1)
        A=self.model.rec.weight.detach();S=self.model.sensor.weight.detach()
        pieces[self.c]=torch.cat((W-self.W,W@A.T+R-self.O),-1)
        pieces[self.v]=S.T@A.T+self.model.visual_residual.detach()-self.V
        if protect_visual:pieces[self.v].zero_();pieces[self.s].zero_()
        return torch.cat([p.reshape(-1) for p in pieces])

    @torch.no_grad()
    def write(self,delta,scale=1.):
        if scale==0:
            for p,b in zip(self.params,self.base):p.copy_(b)
            return
        pieces=[];offset=0
        for p in self.params:
            n=p.numel();pieces.append(delta[offset:offset+n].view_as(p)*scale);offset+=n
        for p,b,v in zip(self.params,self.base,pieces):
            p.copy_(b+v)
        dw,do=pieces[self.c].split((self.d,self.model.m+self.model.k),-1)
        W=self.W+dw;O=self.O+do;A=self.model.rec.weight
        self.model.code.copy_(torch.cat((W,O-W@A.T),-1))
        self.model.visual_residual.copy_(self.V+pieces[self.v]-self.model.sensor.weight.T@A.T)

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
def correct_decisions(model,margins_fn,target=.2,active_window=.65,trust=1.5,sweeps=180,
                      optimizer=None,objective=None,protect_visual=False):
    """One physical-coordinate update: ordinary proposal plus minimum correction.
    A zero proposal recovers finite correction. A feasible actual ordinary
    proposal needs no Gram solve. Roll back parameters and optimizer on rejection.
    """
    if active_window<target or trust<=0:raise ValueError('invalid correction bounds')
    if (optimizer is None)!=(objective is None):raise ValueError('supply both optimizer and objective')
    coordinates=ActionCoordinates(model)
    backup=copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
    with torch.no_grad():v=margins_fn().detach()
    if v.ndim!=1 or not v.numel() or not torch.isfinite(v).all():
        raise ValueError('invalid actual margins')
    old=float((target-v).clamp_min(0).square().sum());worst=float(v.min())
    proposal=torch.zeros(sum(p.numel() for p in coordinates.params),device=v.device,dtype=v.dtype)
    trials=[]
    def restore():
        coordinates.write(proposal,0.)
        if optimizer is not None:optimizer.load_state_dict(backup)
    def evaluate(delta,k):
        coordinates.write(delta,k)
        with torch.no_grad():new=margins_fn()
        cost=float((target-new).clamp_min(0).square().sum())
        preserved=bool((new[v>0]>0).all())
        trials.append(dict(scale=k,new=cost,worst=float(new.min()),preserved=preserved))
        return new,cost,preserved
    try:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True);loss=objective()
            loss.backward();g=torch.nn.utils.clip_grad_norm_(coordinates.params,5.)
            if not torch.isfinite(g):raise ValueError('nonfinite proposal gradient')
            optimizer.step()
            proposal=coordinates.proposal_delta(protect_visual)
            pnorm=float(proposal.norm())
            proposal=proposal*min(1.,trust/max(pnorm,1e-12))
            new,cost,preserved=evaluate(proposal,1.)
            if preserved and bool((new>=target).all()):
                return dict(accepted=True,proposal_only=True,active=0,proposal_norm=float(proposal.norm()),correction_norm=0.,old=old,trials=trials)
            coordinates.write(proposal,0.)
        else:
            new=v
            if bool((v>=target).all()):return dict(accepted=False,reason='target margins reached')
        actual=margins_fn()
        active=torch.where((v<active_window)|(new<target))[0].tolist()
        J=torch.stack([coordinates.row(actual[i],j+1<len(active)) for j,i in enumerate(active)])
        if protect_visual:
            for ix in (coordinates.s,coordinates.v):
                lo=sum(p.numel() for p in coordinates.params[:ix]);J[:,lo:lo+coordinates.params[ix].numel()]=0.
        comp,residual=minimum_inequality_step(J,(target-v)[active]-J@proposal,sweeps)
        delta=proposal+comp;norm=float(delta.norm());scale=min(1.,trust/max(norm,1e-12))
        for k in (scale,.5*scale,.25*scale,.125*scale):
            nv,cost,preserved=evaluate(delta,k)
            if preserved and cost<old and float(nv.min())>worst:
                return dict(accepted=True,proposal_only=False,active=len(active),norm=norm,proposal_norm=float(proposal.norm()),correction_norm=float(comp.norm()),linear_residual=float(residual.max()),old=old,trials=trials)
        restore()
        return dict(accepted=False,active=len(active),norm=norm,proposal_norm=float(proposal.norm()),correction_norm=float(comp.norm()),old=old,trials=trials)
    except BaseException:
        restore()
        raise

def readout_score_proposal(coordinates,features,raw_increments):
    """Diagnostic/minimum readout coordinate change for specified raw score changes.
    Normalized logit decisions still require actual finite verification after the shift.
    Returns a compensated coordinate proposal, raw residual and rank; no mutation.
    """
    if features.ndim!=2 or features.shape[1]!=coordinates.d:
        raise ValueError('expected actual normalized state rows')
    if raw_increments.shape!=(features.shape[0],coordinates.model.vocab_size):
        raise ValueError('incorrect raw score constraint shape')
    D=torch.linalg.pinv(features)@raw_increments
    delta=features.new_zeros(sum(p.numel() for p in coordinates.params))
    offset=sum(p.numel() for p in coordinates.params[:coordinates.c])
    code=delta[offset:offset+coordinates.model.code.numel()].view_as(coordinates.model.code)
    code[:,:coordinates.d]=D.T
    return delta,features@D-raw_increments,int(torch.linalg.matrix_rank(features))
