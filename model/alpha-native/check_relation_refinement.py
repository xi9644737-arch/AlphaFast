"""Homogeneous row-refinement identities and newly reachable directions."""
import torch,math
from evidence_relation import EvidenceRelationAlpha
from relation_refinement import refine_relation_rows,refine_effective_history
from action_coordinate_correction import ActionCoordinates,EffectiveRelationOptimizer

def main():
    torch.set_num_threads(1);torch.manual_seed(29)
    old=EvidenceRelationAlpha(['中']).double().eval()
    with torch.no_grad():old.code.normal_(0,.1);old.visual_residual.normal_(0,.01);old.action_delta.normal_(0,.1)
    old.residual_transport_strength=.5;old.endpoint_transport_mix=1.;old.endpoint_innovation_mix=1.
    new,E,P,Dinv,ratio=refine_relation_rows(old)
    h=torch.randn(2,old.d,dtype=torch.float64)*.03;x=torch.tensor([[65,66,256],[103,101,32]])
    z,a,_=old(x,h,True);zz,b,_=new(x,h@E.T,True)
    assert (E.T@E-torch.eye(old.d,dtype=E.dtype)).abs().max()<1e-12
    err=(a@E.T-b).abs().max();read=(z-zz).abs().max();assert err<1e-10 and read<1e-9
    ga,ha,_=old.generated(x,a);gb,hb,_=new.generated(x,b)
    assert (ha@E.T-hb).abs().max()<1e-10 and (ga-gb).abs().max()<1e-9
    pix=torch.randn(2,192,dtype=torch.float64);v=old.observe(a,pix);w=new.observe(b,pix)
    assert (v@E.T-w).abs().max()<1e-10
    hh=(h@E.T).detach().requires_grad_();loss=new.read(new.advance(hh,new.direction(x[:,0])))[:,65].sum()
    g=torch.autograd.grad(loss,hh)[0];comp=g-(g@E)@E.T
    assert comp.norm()>1e-8
    print('state/readout/visual',float(err),float(read),float((v@E.T-w).abs().max()),'complement gradient',float(comp.norm()))
    c=ActionCoordinates(old);opt=EffectiveRelationOptimizer();opt.step(old,lambda:old(x,h).square().mean())
    new,E,P,Dinv,ratio=refine_relation_rows(old);nopt=EffectiveRelationOptimizer();nopt.load_state_dict(refine_effective_history(opt.state_dict(),E,P,Dinv,ratio))
    assert nopt.steps==opt.steps
    for k,v in nopt.moments.items():assert torch.isfinite(v['m']).all() and torch.isfinite(v['v'])
    r=nopt.step(new,lambda:new(x,h@E.T).square().mean());assert r['accepted']
    print('moment lift and finite update accepted',r)
if __name__=='__main__':main()
