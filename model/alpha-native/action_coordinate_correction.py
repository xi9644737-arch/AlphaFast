"""Finite correction in effective input/readout coordinates, not a new inference path."""
import torch,copy,math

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

class ProtectedAction:
    """Finite trajectory protection for text/generated-symbol action paths.
    Only A and compensated effective inputs change; all other parameters stay fixed.
    x are actual scaled pre-action states and ids are their actual symbol IDs.
    The basis lives only in the teaching calculation, never in inference.
    """
    def __init__(self,model,x,ids,centered=False):
        self.model=model
        self.A=model.rec.weight.detach().clone()
        self.code=model.code.detach().clone()
        self.VR=model.visual_residual.detach().clone()
        self.W,self.R=self.code.split((model.d,model.m+model.k),-1)
        self.S=model.sensor.weight.detach()
        xd=x.detach().double()
        counts=torch.bincount(ids,minlength=model.vocab_size).clamp_min(1)
        means=xd.new_zeros((model.vocab_size,model.d))
        if centered:
            means.index_add_(0,ids,xd);means=means/counts[:,None]
        self.mean=means
        H=xd-means[ids]
        _,sv,Vh=torch.linalg.svd(H,full_matrices=False)
        tol=max(H.shape)*torch.finfo(H.dtype).eps*sv.max().clamp_min(1e-30)
        self.rank=int((sv>tol).sum())
        self.Q=Vh[:self.rank].T.contiguous()
        self.H=H

    def project(self,g):
        d=g.double()
        return d-(d@self.Q)@self.Q.T

    def gradient(self,value,retain_graph=False):
        m=self.model
        ga,gc,gv=torch.autograd.grad(value,(m.rec.weight,m.code,m.visual_residual),retain_graph=retain_graph,allow_unused=True)
        if ga is None:ga=torch.zeros_like(self.A)
        if gc is not None:
            go=gc[:,m.d:].double()
            ga=ga.double()-go.T@(self.W.double()+self.mean)
        if gv is not None:ga=ga.double()-gv.double().T@self.S.T.double()
        return ga.double()

    @torch.no_grad()
    def write(self,d,scale=1.):
        m=self.model
        if scale==0:
            m.rec.weight.copy_(self.A);m.code.copy_(self.code);m.visual_residual.copy_(self.VR)
            return
        # Project before finite compensation; no mutation of W/S or normalization.
        d=self.project(d)*scale
        Anew=(self.A.double()+d).to(self.A.dtype)
        actual=Anew.double()-self.A.double()
        m.rec.weight.copy_(Anew)
        m.code.copy_(torch.cat((self.W,(self.R.double()-(self.W.double()+self.mean)@actual.T).to(self.R.dtype)),-1))
        m.visual_residual.copy_((self.VR.double()-self.S.T.double()@actual.T).to(self.VR.dtype))

def common_two_direction(g1,g2):
    """Closest point to zero on the segment of two first-order directions."""
    d=g1-g2;den=d.square().sum()
    if float(den)==0:return g1
    w=(-(g2*d).sum()/den).clamp(0,1)
    return w*g1+(1-w)*g2

def normalized_readout_proposal(coordinates,features,target_logits,rtol=1e-9):
    """Exact relative-logit realization at the current native normalization.
    Only W changes (with O compensation); return no proposal if specified
    relative scores are infeasible. Finite actual forwards remain necessary.
    """
    W=coordinates.W.double();F=features.double();Zstar=target_logits.double()
    if F.ndim!=2 or F.shape[1]!=coordinates.d or Zstar.shape!=(len(F),len(W)):
        raise ValueError('invalid feature/target shapes')
    sigma=W[:256].norm()/16
    if float(sigma)<=coordinates.d**.5*1e-6:
        return None,dict(reason='readout scale floor')
    U=W/sigma;Z=F@U.T
    def center(q):return q-q[:,:256].mean(1,keepdim=True)
    pinv=torch.linalg.pinv(F)
    D0=(pinv@center(Z)).T;D=(pinv@center(Zstar)).T
    error=float((F@D.T-center(Zstar)).abs().max())
    norm2=float(D[:256].square().sum())
    info=dict(rank=int(torch.linalg.matrix_rank(F)),relative_residual=error,required_byte_energy=norm2)
    if error>rtol*max(1.,float(Zstar.abs().max())) or norm2>256+1e-8:
        return None,info
    N=U-D0;P=pinv@F
    n2=float(N[:256].square().sum());rest=max(0.,256-norm2)
    if n2>1e-20:
        beta=(rest/n2)**.5
        a=P@N[:256].mean(0)
        V=D.clone()
        V[:256]+=beta*N[:256]
        V[256:]+=U[256:]@(torch.eye(F.shape[1],device=F.device,dtype=F.dtype)-P)+beta*a
    else:
        a=torch.zeros(F.shape[1],device=F.device,dtype=F.dtype);a[0]=(rest/256)**.5
        V=D+a
        beta=0.
    dW=(sigma*V-W).to(coordinates.W.dtype)
    delta=coordinates.W.new_zeros(sum(p.numel() for p in coordinates.params))
    off=sum(p.numel() for p in coordinates.params[:coordinates.c])
    delta[off:off+coordinates.model.code.numel()].view_as(coordinates.model.code)[:,:coordinates.d]=dW
    info.update(beta=beta,norm=float(dW.norm()),normalization_error=abs(float(V[:256].norm())-16))
    return delta,info

def compact_inverse_root(samples,ridge=.1):
    """Return a compact application of the measured trace-scaled metric.
    C=ridge*I+U.T@U; U has at most the number of sampled real events.
    The only eigensolve is the event Gram, not the full parameter matrix.
    """
    n,d=samples.shape
    sq=samples.square().sum()
    if n==0 or float(sq)<=1e-25:return lambda x:x
    U=samples*((1-ridge)*d/sq).sqrt()
    e,Q=torch.linalg.eigh(U@U.T)
    e=e.clamp_min(0)
    a=ridge**.5;b=(ridge+e).sqrt()
    # ((ridge+e)^(-1/2)-ridge^(-1/2))/e, evaluated without cancellation.
    f=-1/(a*b*(a+b))
    H=(Q*f)@Q.T
    def apply(x):return x/a+((x@U.T)@H)@U
    return apply

class RealRecurrenceMetric:
    """Paired actual recurrence inputs and output adjoints, no extra inference state."""
    def __init__(self,model,limit=48):
        self.model=model;self.limit=limit;self.rows=[];self.handle=None
    def __enter__(self):
        def hook(module,args,out):
            if out.requires_grad:
                x=args[0].detach().reshape(-1,args[0].shape[-1])
                def capture(g):
                    self.rows.append((x,g.detach().reshape(-1,g.shape[-1])))
                out.register_hook(capture)
        self.handle=self.model.rec.register_forward_hook(hook)
        return self
    def __exit__(self,*args):
        self.handle.remove()
    def operators(self,step):
        if not self.rows:return None
        x=torch.cat([a for a,b in self.rows]);y=torch.cat([b for a,b in self.rows])
        ix=torch.where(y.square().sum(-1)>0)[0]
        if not ix.numel():return None
        # Draw evenly across observed active events; rotate the offset by step.
        k=min(self.limit,ix.numel())
        base=torch.arange(k,device=x.device)*ix.numel()//k
        ix=ix[(base+step)%ix.numel()]
        return compact_inverse_root(x[ix]),compact_inverse_root(y[ix])

class EffectiveRelationOptimizer:
    """Momentum lives in explicit physical relation coordinates, never raw R.

    For each coordinate block, use a scalar second moment of the gradient
    Frobenius norm per entry. This commutes with orthogonal basis changes
    within that block, unlike coordinatewise second moments. It is not a
    claim of invariance under arbitrary nonlinear reparameterizations.
    Historical raw Adam moments lack the cross terms required to reconstruct
    these moments and are intentionally not imported. Learned model weights
    and the continuing state are left intact.
    """
    coordinate_system="effective_relation_block_v1"
    def __init__(self,lr=.0015,beta1=.9,beta2=.98,trust=.6,protect_visual=True,relation_geometry=False):
        self.lr,self.beta1,self.beta2,self.trust=lr,beta1,beta2,trust
        self.protect_visual=protect_visual;self.relation_geometry=relation_geometry;self.moments={};self.steps=0;self.adaptive_finite=False;self.max_trust=8.;self.min_trust=.15
    def state_dict(self):
        return dict(coordinate_system=self.coordinate_system,lr=self.lr,beta1=self.beta1,
                    beta2=self.beta2,trust=self.trust,protect_visual=self.protect_visual,
                    steps=self.steps,moments=copy.deepcopy(self.moments),relation_geometry=self.relation_geometry,adaptive_finite=self.adaptive_finite,max_trust=self.max_trust,min_trust=self.min_trust)
    def load_state_dict(self,state):
        if state['coordinate_system']!=self.coordinate_system:
            raise ValueError('incompatible moment coordinates; do not silently reinterpret')
        for k in ('lr','beta1','beta2','trust','protect_visual','steps','moments'):
            setattr(self,k,copy.deepcopy(state[k]))
        self.relation_geometry=state.get('relation_geometry',False)
        self.adaptive_finite=state.get('adaptive_finite',False);self.max_trust=state.get('max_trust',8.);self.min_trust=state.get('min_trust',.15)
    def step(self, model, objective, behavior_guard=None):
        c=ActionCoordinates(model)
        with torch.no_grad():initial_behavior=behavior_guard() if behavior_guard is not None else None
        if self.relation_geometry:
            with RealRecurrenceMetric(model) as metric:
                loss=objective();old=float(loss.detach());g=c.row(loss,retain_graph=False).detach()
            operators=metric.operators(self.steps)
        else:
            loss=objective();old=float(loss.detach());g=c.row(loss,retain_graph=False).detach()
            operators=None
        if not torch.isfinite(g).all() or not torch.isfinite(loss):
            raise ValueError('nonfinite physical gradient')
        pieces=[];offset=0
        for p in c.params:
            n=p.numel();pieces.append(g[offset:offset+n].view_as(p));offset+=n
        if self.protect_visual:
            pieces[c.s]=torch.zeros_like(pieces[c.s]);pieces[c.v]=torch.zeros_like(pieces[c.v])
        names={id(p):n for n,p in model.named_parameters()}
        directions=[];proposal={};instant=[];t=self.steps+1
        def direction(name,grad):
            prev=self.moments.get(name)
            if prev is None: m0=torch.zeros_like(grad);v0=grad.new_zeros(())
            else:
                m0=prev['m'].to(grad);v0=prev['v'].to(grad)
                if m0.shape!=grad.shape:raise ValueError('physical moment shape mismatch')
            m=self.beta1*m0+(1-self.beta1)*grad
            v=self.beta2*v0+(1-self.beta2)*grad.square().mean()
            proposal[name]=dict(m=m,v=v)
            scale=(v/(1-self.beta2**t)).sqrt().clamp_min(1e-8)
            return -self.lr*(m/(1-self.beta1**t))/scale,-self.lr*grad/scale
        for i,(p,gi) in enumerate(zip(c.params,pieces)):
            name=names[id(p)]
            if self.protect_visual and i in (c.s,c.v):
                directions.append(torch.zeros_like(gi));instant.append(torch.zeros_like(gi));continue
            if i==c.c:
                dw,do=gi.split((c.d,model.m+model.k),-1)
                w,w0=direction('readout_W',dw);o,o0=direction('input_O',do)
                directions.append(torch.cat((w,o),-1));instant.append(torch.cat((w0,o0),-1))
            else:
                d,d0=direction(name,gi)
                if i==c.a and operators is not None:
                    right,left=operators
                    def shape(v):
                        z=left(right(v).T).T
                        return z*(v.norm()/z.norm().clamp_min(1e-20))
                    d,d0=shape(d),shape(d0)
                directions.append(d);instant.append(d0)
        d=torch.cat([x.flatten() for x in directions])
        # Momentum may point uphill after novel feedback. Use the current
        # physically preconditioned gradient in that case.
        if float(g@d)>=0:d=torch.cat([x.flatten() for x in instant])
        d=d*min(1.,self.trust/max(float(d.norm()),1e-12))
        if self.adaptive_finite:
            radius=self.trust
            length=float(d.norm());slope=-float(g@d)
            cap=min(16.,radius/max(length,1e-20))
            def trial(scale):
                c.write(d,scale)
                with torch.no_grad():value=float(objective())
                if behavior_guard is not None and math.isfinite(value):
                    with torch.no_grad():now=behavior_guard()
                    if not bool((now[initial_behavior>0]>0).all()):return float('inf')
                return value
            try:
                scale,new,calls,ratio=finite_descent_scale(old,slope,cap,trial)
                if scale>0:
                    c.write(d,scale);self.moments=proposal;self.steps=t
                    if ratio>.75 and scale>=.8*cap:self.trust=min(self.max_trust,1.6*radius)
                    elif ratio<.2:self.trust=max(self.min_trust,.7*radius)
                else:
                    c.write(d,0.);self.trust=max(self.min_trust,.5*radius)
            except BaseException:
                c.write(d,0.);raise
            return dict(accepted=scale>0,old=old,new=new,norm=length*scale,scale=scale,trial_count=calls,ratio=ratio,trust=self.trust)
        accepted=False;new=old
        for scale in (1.,.5,.25):
            c.write(d,scale)
            with torch.no_grad():new=float(objective())
            safe=True
            if behavior_guard is not None and new<=old+1e-7:
                with torch.no_grad():now=behavior_guard()
                protected=initial_behavior>0
                safe=bool((now[protected]>0).all())
            if new<=old+1e-7 and safe:
                self.moments=proposal;self.steps=t;accepted=True;break
        if not accepted:c.write(d,0.)
        return dict(accepted=accepted,old=old,new=new if accepted else old,norm=float(d.norm())*scale if accepted else 0.)


def finite_descent_scale(old,slope,cap,trial):
    """Bounded directional finite correction, no Hessian or old-answer constraint.

    One unit trial estimates curvature along the actual effective direction.
    A second bounded trial may jump farther toward the predicted minimum.
    Acceptance uses actual objective and sufficient decrease, never the
    quadratic estimate alone. At most four fallback trials.
    """
    if not (math.isfinite(old) and math.isfinite(slope) and math.isfinite(cap)) or slope<=0 or cap<=0:
        return 0.,old,0,0.
    first=min(1.,cap);val=trial(first);calls=1
    best=0.;score=old
    def consider(s,v):
        nonlocal best,score
        if math.isfinite(v) and v<=old-1e-4*s*slope and v<score:
            best,score=s,v
    consider(first,val)
    curvature=2*(val-old+slope*first)/(first*first)
    if math.isfinite(val):
        optimum=min(cap,slope/curvature) if curvature>0 else cap
        optimum=max(min(first*.125,cap),optimum)
        if abs(optimum-first)>.1*first:
            consider(optimum,trial(optimum));calls+=1
    if not best:
        s=first*.5
        for _ in range(4):
            consider(s,trial(s));calls+=1
            if best:break
            s*=.5
    return best,score,calls,(old-score)/(best*slope) if best else 0.

class CoupledPhysicalCoordinates(ActionCoordinates):
    """Astra effective input/readout chart plus a joint low-rank coupling map.

    Coupling factor gauge is not a physical degree of freedom. Reconstruct its
    tangent gradient in M=L R, learn M directly, and retract to rank r. Tensor
    state fibers use the same parameters, so autograd already accumulates their
    actual common response; never fabricate separate per-fiber weights.
    """
    def __init__(self,model):
        super().__init__(model)
        self.num=sum(p.numel() for p in self.params)
        self.rank=getattr(model,'coupling_rank',0)
        self.offsets=[];off=0
        for p in self.params:self.offsets.append(off);off+=p.numel()
        if self.rank:
            outputs=[model.feedback_eye.weight,model.feedback_gate.weight,model.gaze_center.weight]
            self.li=[next(i for i,p in enumerate(self.params) if p is x) for x in outputs]
            self.ri=next(i for i,p in enumerate(self.params) if p is model.feedback_in.weight)
            self.L=torch.cat([self.base[i] for i in self.li]).double();self.Rmap=self.base[self.ri].double()
            self.M=self.L@self.Rmap
            self.Lpinv=torch.linalg.pinv(self.L.T);self.Rpinv=torch.linalg.pinv(self.Rmap.T)
            self.PL=self.Lpinv@self.L.T

    def row(self,value,retain_graph=True):
        raw=super().row(value,retain_graph)
        if not self.rank:return raw
        def block(i):return raw[self.offsets[i]:self.offsets[i]+self.params[i].numel()].view_as(self.params[i]).double()
        gl=torch.cat([block(i) for i in self.li]);gr=block(self.ri)
        left=self.Lpinv@gr;right=gl@self.Rpinv
        physical=left+right-self.PL@right
        # These factor gradients are already represented in the tangent map.
        # Counting them again would depend on the arbitrary chosen factor basis.
        raw=raw.clone()
        for i in self.li+[self.ri]:raw[self.offsets[i]:self.offsets[i]+self.params[i].numel()]=0
        return torch.cat((raw,physical.flatten().to(raw)))

    @torch.no_grad()
    def write(self,delta,scale=1.):
        super().write(delta[:self.num],scale)
        if not self.rank or scale==0:return
        dM=delta[self.num:].reshape_as(self.M).double()
        if not bool(dM.abs().any()):return
        U,S,V=torch.linalg.svd(self.M+scale*dM,full_matrices=False)
        root=S[:self.rank].clamp_min(0).sqrt()
        L=U[:,:self.rank]*root[None,:]
        R=root[:,None]*V[:self.rank]
        start=0
        for i in self.li:
            n=self.params[i].shape[0];self.params[i].copy_(L[start:start+n].to(self.params[i]));start+=n
        self.params[self.ri].copy_(R.to(self.params[self.ri]))


class NativeDecisionOptimizer:
    """Astra 14–16: true decision gaps, shared physical directions, and finite
    acceptance. No hard protection of old answers or hidden geometry.
    """
    def __init__(self,trust=2.,target=.2):
        self.trust=trust;self.target=target;self.steps=0

    def state_dict(self):
        return dict(coordinate_system='native_coupling_tangent_decisions_v1',trust=self.trust,target=self.target,steps=self.steps)

    def step(self,model,evaluate):
        c=CoupledPhysicalCoordinates(model)
        objective,margins=evaluate()
        # Actual weakest necessary decisions are included in the merit, not
        # merely average language likelihood or projected internal error.
        deficit=torch.relu(self.target-margins)
        merit=objective+deficit.mean()
        old=float(merit.detach());m0=margins.detach();g=c.row(merit,retain_graph=True).detach()
        if not torch.isfinite(g).all():raise FloatingPointError('nonfinite action gradient')
        p=-g*(.5*self.trust/g.norm().clamp_min(1e-12))
        active=torch.where(m0<self.target)[0];j=[]
        for i in active:j.append(c.row(margins[i],retain_graph=True).detach())
        if j:
            J=torch.stack(j);need=(self.target-m0[active])-J@p
            correction,residual=minimum_inequality_step(J,need,sweeps=70);d=p+correction
            predicted_unrepaired=float(residual.clamp_min(0).norm())
        else:d=p;predicted_unrepaired=0.
        if float(g@d)>=0:d=p
        length=float(d.norm());d=d*min(1.,self.trust/max(length,1e-12));length=float(d.norm())
        slope=-float(g@d)
        def actual(s):
            c.write(d,s)
            with torch.no_grad():o,m=evaluate();v=o+torch.relu(self.target-m).mean()
            return float(v)
        try:
            scale,new,calls,ratio=finite_descent_scale(old,slope,1.,actual)
            c.write(d,scale)
            if scale>0:
                self.steps+=1
                if ratio>.75 and scale>.8:self.trust=min(12.,self.trust*1.5)
                elif ratio<.2:self.trust=max(.25,self.trust*.7)
            else:self.trust=max(.25,self.trust*.5)
            with torch.no_grad():newobjective,newmargin=evaluate()
        except BaseException:
            c.write(d,0.);raise
        return dict(accepted=bool(scale),old=old,new=new,objective_before=float(objective.detach()),objective_after=float(newobjective),initial_worst=float(m0.min()),final_worst=float(newmargin.min()),complete_before=int((m0>0).sum()),complete_after=int((newmargin>0).sum()),active=len(j),predicted_residual=predicted_unrepaired,actual_norm=length*scale,trust=self.trust,trials=calls)


class MultimodeGradientOptimizer:
    """Conventional gradient optimization in effective coordinates, with
    covariance factors on the actual internal tensor modes (not eight
    scalar optimizers). Physical input/readout compensation is preserved.
    Mode matrices are only 2x2 and all tensor axes share the same rule.
    """
    tensor_axes={'tensor_feedback':3,'tensor_eye_input':3,'tensor_eye_feedback':3,
                 'tensor_eye_output':3,'tensor_target':1,'tensor_phase':2,
                 'tensor_brain_read':3,'tensor_expression_effect':3,'tensor_world_intent':3,'brain_motor':3,'brain_risk':3}
    def __init__(self,lr=.0003,beta1=.9,beta2=.98):
        self.lr=lr;self.beta1=beta1;self.beta2=beta2;self.steps=0;self.moments={}

    def state_dict(self):return dict(coordinate_system='multimode_effective_gradient_v1',native_geometry_version=6,lr=self.lr,beta1=self.beta1,beta2=self.beta2,steps=self.steps,moments=copy.deepcopy(self.moments))

    @torch.no_grad()
    def _direction(self,name,g,axes):
        if not bool(g.abs().max()>0):return torch.zeros_like(g)
        old=self.moments.get(name)
        t=(old.get('t',self.steps) if old is not None else 0)+1
        m0=torch.zeros_like(g) if old is None else old['m']
        m=self.beta1*m0+(1-self.beta1)*g
        if not axes:
            v0=torch.zeros_like(g) if old is None else old['v']
            v=self.beta2*v0+(1-self.beta2)*g.square()
            self.moments[name]=dict(m=m,v=v,t=t)
            return -(m/(1-self.beta1**t))/((v/(1-self.beta2**t)).sqrt()+1e-8)
        v0=g.new_zeros(()) if old is None else old['v']
        v=self.beta2*v0+(1-self.beta2)*g.square().mean()
        direction=(m/(1-self.beta1**t))/((v/(1-self.beta2**t)).sqrt()+1e-8)
        original_norm=direction.norm();covariances=[]
        for k,axis in enumerate(range(g.ndim-axes,g.ndim)):
            # Contract every other tensor coordinate. Off-diagonal covariance
            # retains joint update information across the internal axis.
            G=g.movedim(axis,-1).reshape(-1,g.shape[axis]);C=G.T@G/max(len(G),1)
            prev=torch.zeros_like(C) if old is None else old['C'][k]
            C=self.beta2*prev+(1-self.beta2)*C;covariances.append(C)
            scale=C.diagonal().mean().clamp_min(1e-20)
            A=C/scale+torch.eye(C.shape[0],device=C.device,dtype=C.dtype)*.1
            eig,Q=torch.linalg.eigh(A);P=(Q*eig.clamp_min(.1).pow(-.5/axes))@Q.T
            direction=(direction.movedim(axis,-1)@P).movedim(-1,axis)
        self.moments[name]=dict(m=m,v=v,C=covariances,t=t)
        direction=direction*(original_norm/direction.norm().clamp_min(1e-20))
        if float((direction*g).sum())<0:direction=g/(g.square().mean().sqrt()+1e-8)
        return -direction

    @staticmethod
    @torch.no_grad()
    def _finite_verified_write(coordinates,change,verify):
        # A fixed, real acquired-evidence replay. Callback may not generate
        # new random observations or use any held-out exam answer.
        if verify is None:
            coordinates.write(change)
            return dict(accepted=True,actual_scale=1.)
        base=verify();base=torch.as_tensor(base).detach().flatten()
        if not base.numel() or not bool(base.isfinite().all()):
            coordinates.write(change,0.);return dict(accepted=False,actual_scale=0.,reason='no valid actual replay')
        for f in (1.,.5,.25,.125,.0625,.03125,.015625):
            coordinates.write(change,f)
            try:y=torch.as_tensor(verify()).detach().flatten()
            except FloatingPointError:
                coordinates.write(change,0.);continue
            if y.shape==base.shape and bool(y.isfinite().all()) and bool((y<=base+1e-8).all()) and bool((y<base-1e-8).any()):
                return dict(accepted=True,actual_scale=f,verified_before=base.tolist(),verified_after=y.tolist())
        coordinates.write(change,0.)
        return dict(accepted=False,actual_scale=0.,reason='finite actual replay did not improve',verified_before=base.tolist())

    @staticmethod
    def common_direction(rows):
        """Min-norm convex combination of unit objective covectors.
        Scale-invariant across independently verified outcome channels.
        Work only in actual effective parameter chart, NEVER freeze states.
        """
        norms=rows.norm(dim=1)
        if not norms.numel() or not bool((norms>0).any()):return rows.sum(0)*0.,norms
        active=norms>1e-12;U=rows[active]/norms[active,None]
        G=(U@U.T).double();k=len(G);best=None
        # Exact small active-set simplex minimization, including boundary
        # faces. Singular faces have an arbitrarily tiny ridge for solve;
        # true (unregularized) norm and slopes are always checked below.
        if k>8:raise ValueError('combine related losses into at most eight external outcome groups')
        for bits in range(1,1<<k):
            idx=[i for i in range(k) if bits&(1<<i)]
            K=G[idx][:,idx]
            one=torch.ones(len(idx),device=G.device,dtype=G.dtype)
            w=torch.linalg.solve(K+1e-12*torch.eye(len(idx),device=G.device,dtype=G.dtype),one)
            w=w/w.sum()
            if bool((w< -1e-8).any()):continue
            w=w.clamp_min(0);w=w/w.sum()
            v=w@K@w
            if best is None or float(v)<best[0]:
                full=G.new_zeros(k);full[idx]=w;best=(float(v),full)
        if best is None:return None,norms
        out=best[1].to(U)@U
        if not bool((U@out>=-1e-7).all()):return None,norms
        return -out,norms

    def step(self,model,objective,*,verify=None):
        codec=getattr(model,'physical_codec',None)
        phase_before=(codec.eta_c.detach().clone(),codec.eta_amplitude.detach().clone()) if codec is not None else None
        def version_commit():
            if codec is not None and (not torch.equal(codec.eta_c.detach(),phase_before[0]) or not torch.equal(codec.eta_amplitude.detach(),phase_before[1])):
                with torch.no_grad():codec.version_counter.add_(1)
            return int(codec.version_counter) if codec is not None else None
        c=ActionCoordinates(model);loss=objective();groups=None
        if isinstance(loss,dict):
            if not loss or any(v.ndim!=0 for v in loss.values()):raise ValueError('named scalar verified outcome losses')
            groups=list(loss)
            rows=torch.stack([c.row(v,retain_graph=i+1<len(groups)).detach() for i,v in enumerate(loss.values())])
            if not rows.isfinite().all():raise FloatingPointError('nonfinite joint gradient')
            direction,norms=self.common_direction(rows)
            reported={k:float(v.detach()) for k,v in loss.items()}
            if direction is None or float(direction.norm())<1e-8:
                return dict(loss=sum(reported.values()),groups=reported,gradient_norms=norms.tolist(),norm=0.,
                            accepted=False,reason='no resolvable common first-order descent')
            # Gradient with sign convention compatible with block optimizer.
            raw=-direction
        else:
            raw=c.row(loss,retain_graph=False)
            if not torch.isfinite(raw).all():raise FloatingPointError('nonfinite tensor gradient')
        backup=copy.deepcopy(self.moments)
        names={id(p):n for n,p in model.named_parameters()};pieces=[];off=0
        for i,p in enumerate(c.params):
            g=raw[off:off+p.numel()].view_as(p);off+=p.numel();name=names[id(p)]
            if i==c.c:
                dw,do=g.split((c.d,model.m+model.k),-1)
                step=torch.cat((self._direction('readout_W',dw,0),self._direction('input_O',do,0)),-1)
            else:step=self._direction(name,g,self.tensor_axes.get(name,0))
            pieces.append(step.flatten())
        change=torch.cat(pieces)*self.lr
        if float(raw@change)>=0 and bool(raw.norm()>0):
            change=-raw/raw.norm()*change.norm()
        if groups is not None:
            # The tensor-axis preconditioner/momentum is a proposal, not
            # entitled to turn any actual outcome channel uphill.
            active=norms>1e-12
            slopes=rows@change
            if bool((slopes[active]>1e-10).any()):
                change=direction/direction.norm()*change.norm()
                slopes=rows@change
            if bool((slopes[active]>1e-10).any()):
                self.moments=backup
                return dict(loss=sum(reported.values()),groups=reported,gradient_norms=norms.tolist(),norm=0.,
                            accepted=False,reason='numeric conflict in common descent',slopes=slopes.tolist())
            try:check=self._finite_verified_write(c,change,verify)
            except Exception:
                c.write(change,0.);self.moments=backup;raise
            if not check['accepted']:
                if backup is not None:self.moments=backup
                return dict(loss=sum(reported.values()),groups=reported,gradient_norms=norms.tolist(),norm=0.,slopes=slopes.tolist(),**check)
            change=change*check['actual_scale'];slopes=rows@change;self.steps+=1
            return dict(loss=sum(reported.values()),groups=reported,gradient_norms=norms.tolist(),
                        norm=float(change.norm()),**check,slopes=slopes.tolist(),codec_version=version_commit(),tensor_blocks=len([n for n in self.moments if n in self.tensor_axes]))
        try:check=self._finite_verified_write(c,change,verify)
        except Exception:
            c.write(change,0.);self.moments=backup;raise
        if not check['accepted']:
            if backup is not None:self.moments=backup
            return dict(loss=float(loss.detach()),norm=0.,**check)
        change=change*check['actual_scale'];self.steps+=1
        return dict(loss=float(loss.detach()),norm=float(change.norm()),directional_derivative=float(raw@change),**check,codec_version=version_commit(),tensor_blocks=len([n for n in self.moments if n in self.tensor_axes]))

    @torch.no_grad()
    def step_representation(self,model,measure,*,sigma=.75,seed=214827):
        """Actual paired perturbation estimator for integer lifting. The
        callable executes actual fresh physical paths, not cached predictions.
        It returns real multiobjective costs and actual evidence source count.
        This estimates the smoothed objective; no fictitious round derivative.
        """
        codec=model.physical_codec;base=torch.cat((codec.eta_d.flatten(),codec.eta_cross.flatten())).clone();version=codec.version_counter.clone()
        def assign(v):
            n=codec.eta_d.numel();codec.eta_d.copy_(v[:n].reshape_as(codec.eta_d));codec.eta_cross.copy_(v[n:].reshape_as(codec.eta_cross))
        gen=torch.Generator(device='cpu').manual_seed(int(seed))
        eps=torch.randn(base.shape,generator=gen,dtype=torch.float64).to(base)
        def run(candidate):
            assign(candidate)
            codec.version_counter.copy_(version+1)
            losses,support=measure()
            vals=torch.as_tensor(losses,device=base.device,dtype=base.dtype).flatten()
            if not bool(vals.isfinite().all()):raise FloatingPointError('invalid actual representation score')
            return vals,int(support)
        try:
            plus,np=run(base+sigma*eps);minus,nm=run(base-sigma*eps)
            codec.version_counter.copy_(version)
            orig,no=run(base)
            delta=(plus-minus)/(2*sigma)
            slopes=delta[:,None]*eps.flatten()[None,:]
            direction,norms=self.common_direction(slopes)
            if min(np,nm,no)<1 or direction is None or float(direction.norm())<1e-9:
                return dict(accepted=False,reason='no independent actual support or no common smoothed direction',plus=plus.tolist(),minus=minus.tolist(),actual_support=[np,nm,no],baseline=orig.tolist())
            candidate=base+sigma*direction.reshape_as(base)/direction.norm()
            new,nn=run(candidate)
            accepted=nn>=1 and bool((new<=orig+1e-8).all()) and bool((new<orig-1e-8).any())
            result=dict(accepted=accepted,plus=plus.tolist(),minus=minus.tolist(),baseline=orig.tolist(),candidate=new.tolist(),actual_support=[np,nm,no,nn],seed=seed,sigma=sigma,gradient_norms=norms.tolist())
            if accepted:
                final=candidate.clone();assign(base);assign(final);codec.version_counter.copy_(version+1)
                # Physical-coordinate-dependent optimizer moments have changed
                # version; don't silently reuse them as if data encoding stable.
                for key in list(self.moments):
                    if key.startswith(('physical_codec.','tensor_eye_input','tensor_eye_feedback','tensor_eye_output','brain_motor','observation_action.','future_readout.')):self.moments.pop(key)
                result['version']=int(codec.version_counter);return result
            return result
        finally:
            if 'accepted' not in locals() or not accepted:
                assign(base);codec.version_counter.copy_(version)

    @torch.no_grad()
    def step_geometry(self,model,measure,proposals):
        """Joint actual finite-source comparison for physical m/N. The
        proposals are hardware configurations, not semantic partitions.
        measure must present the same independent raw sources and execute
        the real policy under each geometry, at matched resource ceilings.
        """
        c=model.physical_codec;original=c.geometry.clone();v=c.version_counter.clone()
        def run(g):
            m,N=map(int,g)
            if not 1<=m<=4 or not 2<=N<=65536:raise ValueError('outside finite device configuration')
            c.geometry.copy_(c.geometry.new_tensor([m,N]));c.version_counter.copy_(v+1)
            result,support=measure()
            x=torch.as_tensor(result,device=c.eta_c.device,dtype=c.eta_c.dtype).flatten()
            if not bool(x.isfinite().all()):raise FloatingPointError('invalid actual geometry score')
            return x,int(support)
        committed=False
        try:
            baseline,support=run(original);trials=[];best=None
            for proposal in proposals:
                if tuple(map(int,proposal))==tuple(map(int,original)):continue
                x,n=run(proposal);trials.append(dict(geometry=list(map(int,proposal)),score=x.tolist(),support=n))
                if support and n and bool((x<=baseline+1e-8).all()) and bool((x<baseline-1e-8).any()):
                    if best is None or (bool((x<=best[1]+1e-8).all()) and bool((x<best[1]-1e-8).any())):best=(proposal,x,n)
            if best is None:return dict(accepted=False,baseline=baseline.tolist(),support=support,trials=trials)
            # Re-run chosen physical geometry with its real external sources.
            winner,n=run(best[0])
            if not n or not bool((winner<=baseline+1e-8).all()) or not bool((winner<baseline-1e-8).any()):
                return dict(accepted=False,reason='fresh actual confirmation failed',baseline=baseline.tolist(),trials=trials)
            affected=('physical_codec.','tensor_eye_input','tensor_eye_feedback','tensor_eye_output',
                      'position_effect.','observation_','gaze_','brain_motor','motor_return.',
                      'motor_logscale','brain_risk','future_readout.')
            for k in list(self.moments):
                if k.startswith(affected):self.moments.pop(k)
            committed=True
            return dict(accepted=True,baseline=baseline.tolist(),geometry=list(map(int,best[0])),score=winner.tolist(),support=n,trials=trials,version=int(c.version_counter))
        finally:
            if not committed:c.geometry.copy_(original);c.version_counter.copy_(v)

def cross_experience_loss(model,teach_loss,attempt_without_answer,score_after_attempt,virtual_update):
    """Teaching-only Eq.35d. One set of weights; no deployed auxiliary model.
    T is revealed to teach_loss; U is attempted BEFORE obtaining U feedback.
    U then becomes teaching material. Never pass the final blind V here.
    Caller supplies a differentiable, functional virtual update in the
    intended metric. It must not mutate parameters or bypass the actual
    update rule if this is to estimate a particular optimizer's reuse.
    For discrete sampling use a valid score estimator in the callbacks.
    """
    class Call(torch.nn.Module):
        def __init__(self,brain):
            super().__init__();self.brain=brain
        def forward(self,operation):
            return operation(self.brain)
    adapter=Call(model)
    params=dict(model.named_parameters());train={k:v for k,v in params.items() if v.requires_grad}
    loss_t=teach_loss(model)
    gradients=torch.autograd.grad(loss_t,tuple(train.values()),create_graph=True,allow_unused=True)
    updated=virtual_update(train,dict(zip(train,gradients)))
    if set(updated)!=set(train):raise ValueError('virtual update must cover all trainable native coordinates')
    virtual={'brain.'+n:updated.get(n,p) for n,p in params.items()}
    virtual.update({'brain.'+n:b.detach().clone() for n,b in model.named_buffers()})
    attempt=torch.func.functional_call(adapter,virtual,(attempt_without_answer,),strict=True)
    # score_after_attempt accepts an already completed attempt, not live
    # prospective trajectories or a chance to pick an answer retrospectively.
    return score_after_attempt(attempt)
