"""Actual-feedback correction geometry for Alpha native research.
No labels, private histories, fixed evaluation set or extra model state are supplied here.
"""
import torch


def relation_pushforward(X, B):
    """Open relation tangent B - X B^T X. Coercive on the open spectral ball."""
    if X.shape != B.shape or X.ndim < 2:
        raise ValueError('field and correction must have identical matrix shape')
    return B - X @ B.transpose(-1, -2) @ X


def projected_correction(g, J, e, old_changes=None, rtol=1e-10, atol=1e-9):
    """Minimum Euclidean-norm first-order correction on actual shared parameters.

    g is the gradient of a new verified scalar outcome loss, J stacks gradients
    of earlier verified outcome losses, e is the required new first-order change.
    If old_changes is omitted, J delta = 0. Otherwise restore specified existing
    discrepancies while imposing g delta = e. This is a local T=I construction;
    applying an open-field metric to unrelated parameters is not justified.

    The caller must evaluate finite-step consequences and reduce or reject an
    update that harms actual protected outcomes. This function does not prove
    retention of unobserved capabilities.
    """
    g=g.reshape(-1).double();J=J.double()
    if J.ndim!=2 or J.shape[1]!=g.numel():raise ValueError('J must have shape (old outcomes, parameters)')
    b=g.new_zeros(J.shape[0]) if old_changes is None else old_changes.to(g).reshape(-1)
    if b.numel()!=J.shape[0]:raise ValueError('old changes dimension mismatch')
    if not (torch.isfinite(g).all() and torch.isfinite(J).all() and torch.isfinite(b).all()):raise ValueError('nonfinite correction evidence')
    if J.shape[0]:
        inv=torch.linalg.pinv(J@J.T,rtol=rtol)
        d0=J.T@(inv@b);pg=g-J.T@(inv@(J@g))
    else:
        d0=torch.zeros_like(g);pg=g
    need=e-torch.dot(g,d0);free=torch.dot(pg,pg)
    old_error=(J@d0-b).norm()
    if old_error>atol*(1+b.norm()):
        return None,dict(feasible=False,reason='incompatible old local constraints',free_direction_squared=float(free))
    if free<=atol**2:
        if abs(need)>atol:return None,dict(feasible=False,reason='new outcome unavailable in protected local directions',free_direction_squared=float(free))
        delta=d0
    else:
        delta=d0+need/free*pg
    return delta,dict(feasible=True,free_direction_squared=float(free),old_residual=float((J@delta-b).norm()),new_residual=float((g@delta-e).abs()))


def guarded_feedback_step(parameters, new_loss, protected_losses, anchors=None,
                          trust_radius=0.12, tolerance=0.001, max_backtracks=5):
    """Finite, rollback-capable shared-parameter step from actual verified feedback.

    `new_loss` and every `protected_losses` entry must be real training feedback
    closures evaluated on the appropriate observed starting states. No private
    data or task structure is embedded in this routine. Anchors can describe
    earlier measured losses; positive drift is included in the local correction.
    The step does not claim to preserve unobserved outcomes or global semantics.
    """
    parameters=[p for p in parameters if p.requires_grad]
    protected_losses=list(protected_losses)
    if not parameters:raise ValueError('no persistent variables')
    if not (trust_radius>0 and tolerance>=0 and max_backtracks>=1):raise ValueError('invalid finite-step guard')
    def flatten(loss):
        gs=torch.autograd.grad(loss,parameters,allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g,p in zip(gs,parameters)]).double()
    L=new_loss();base=float(L.detach());g=flatten(L);rows=[];old=[]
    for f in protected_losses:
        l=f();old.append(float(l.detach()));rows.append(flatten(l))
    J=torch.stack(rows) if rows else g.new_empty((0,g.numel()))
    anchors=list(old if anchors is None else anchors)
    if len(anchors)!=len(old):raise ValueError('anchor length mismatch')
    e_old=g.new_tensor([min(0.,a-b) for a,b in zip(anchors,old)])
    if J.shape[0]:
        inv=torch.linalg.pinv(J@J.T,rtol=1e-10);pg=g-J.T@(inv@(J@g));d0=J.T@(inv@e_old)
    else:pg=g;d0=torch.zeros_like(g)
    free=float(pg.dot(pg));e=-trust_radius*free**.5
    delta,info=projected_correction(g,J,e,e_old)
    if delta is None:return dict(accepted=False,new_before=base,protected_before=old,**info)
    delta=delta*min(1.,trust_radius/max(float(delta.norm()),1e-12));snap=[p.detach().clone() for p in parameters]
    def apply(scale):
        with torch.no_grad():
            i=0
            for p,original in zip(parameters,snap):
                n=p.numel();p.copy_(original+scale*delta[i:i+n].reshape_as(p).to(p));i+=n
    for i in range(max_backtracks):
        scale=.5**i;apply(scale)
        with torch.no_grad():
            n=float(new_loss());olds=[float(f()) for f in protected_losses]
        if n<base and all(v<=max(a+tolerance,b-.15*scale*max(0.,b-a)) for v,a,b in zip(olds,anchors,old)):
            return dict(accepted=True,scale=scale,new_before=base,new_after=n,protected_before=old,protected_after=olds,anchors=anchors,**info)
    apply(0.)
    return dict(accepted=False,new_before=base,new_after=base,protected_before=old,protected_after=old,anchors=anchors,**info)
