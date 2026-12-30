"""Check effective-coordinate derivative, finite descent and resumed moments."""
import copy, torch
from evidence_relation import EvidenceRelationAlpha
from action_coordinate_correction import ActionCoordinates,EffectiveRelationOptimizer
from alpha import innovation_residual
def fixture():
    torch.manual_seed(23)
    m=EvidenceRelationAlpha(('一','二')).double()
    with torch.no_grad():m.code.normal_(0,.02);m.visual_residual.normal_(0,.01)
    return m
def objective(m):
    w,r=m.code.split((m.d,m.m+m.k),-1)
    o=w@m.rec.weight.T+r
    v=m.sensor.weight.T@m.rec.weight.T+m.visual_residual
    return (w.square().mean()+o.square().mean()+m.rec.weight.square().mean()+v.square().mean())
def main():
    m=fixture();opt=EffectiveRelationOptimizer();c=ActionCoordinates(m)
    d=c.row(objective(m))
    assert torch.isfinite(d).all()
    v_before=c.V.clone()
    assert opt.step(m,lambda:objective(m))['accepted']
    assert (ActionCoordinates(m).V-v_before).abs().max()<1e-12
    n=fixture();n.load_state_dict(m.state_dict())
    opt2=EffectiveRelationOptimizer();opt2.load_state_dict(opt.state_dict())
    assert opt.step(m,lambda:objective(m))['accepted']
    assert opt2.step(n,lambda:objective(n))['accepted']
    for a,b in zip(m.parameters(),n.parameters()):assert torch.equal(a,b)
    q=torch.randn(64,20,dtype=torch.float64);r=torch.randn_like(q)*1e-5
    p=innovation_residual(q,r,.5)
    assert (p.norm(dim=-1)+1e-12>=.5*r.norm(dim=-1)).all()
    opt.adaptive_finite=True
    v0=ActionCoordinates(m).V.clone();res=opt.step(m,lambda:objective(m))
    assert res['accepted'] and res['new']<res['old'] and res['norm']<=.6+1e-10
    assert (ActionCoordinates(m).V-v0).abs().max()<1e-12
    n.load_state_dict(m.state_dict());opt2.load_state_dict(opt.state_dict())
    assert opt.step(m,lambda:objective(m))==opt2.step(n,lambda:objective(n))
    for a,b in zip(m.parameters(),n.parameters()):assert torch.equal(a,b)
    parent=[x.detach().clone() for x in m.parameters()];steps=opt.steps
    bad=opt.step(m,lambda:objective(m) if torch.is_grad_enabled() else objective(m)*float('nan'))
    assert not bad['accepted'] and opt.steps==steps
    for a,b in zip(m.parameters(),parent):assert torch.equal(a,b)
    print('physical coordinate finite descent, visual invariance, exact history resume, weak innovation floor, adaptive finite resume and rollback')
if __name__=='__main__':main()
