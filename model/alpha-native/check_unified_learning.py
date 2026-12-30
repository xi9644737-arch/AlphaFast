import torch
from alpha import unit,open_flow,open_residual_flow,outer,mv
from evidence_relation import EvidenceRelationAlpha
from action_coordinate_correction import ActionCoordinates,correct_decisions
torch.manual_seed(123)
X=torch.randn(2,20,8,dtype=torch.double)*.05
r=torch.randn(2,20,dtype=torch.double)*.1
b=unit(torch.randn(2,8,dtype=torch.double));rate=torch.tensor([[.2],[-.3]],dtype=torch.double)
# open_flow takes both directions
a=open_flow(X,unit(r),b,rate*r.norm(dim=-1,keepdim=True))
c=open_residual_flow(X,r,b,rate)
assert torch.allclose(a,c,atol=1e-13,rtol=1e-13)
zero=torch.zeros_like(r);e=torch.randn_like(r)
out,jvp=torch.autograd.functional.jvp(lambda v:open_residual_flow(X,v,b,rate),zero,e)
oracle=rate.unsqueeze(-1)*(outer(e,b)-outer(mv(X,b),mv(X.transpose(-1,-2),e)))
assert torch.equal(out,X) and torch.allclose(jvp,oracle,atol=1e-13,rtol=1e-13)
m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.03);m.visual_residual.normal_(std=.03)
ac=ActionCoordinates(m)
delta=torch.zeros(sum(p.numel() for p in ac.params),dtype=torch.double)
off=sum(p.numel() for p in ac.params[:ac.a])
delta[off:off+m.rec.weight.numel()].normal_(std=.002)
before=m.sensor.weight.T@m.rec.weight.T+m.visual_residual
ac.write(delta)
assert torch.allclose(before,m.sensor.weight.T@m.rec.weight.T+m.visual_residual,atol=1e-12,rtol=0)
ac.write(delta,0.)
assert all(torch.equal(p,b) for p,b in zip(ac.params,ac.base))
# Ordinary feasible proposal: no dual solve.
opt=torch.optim.SGD(m.parameters(),lr=.5,momentum=.9)
fn=lambda:torch.stack([m.code[1,0]+.5])
obj=lambda:-m.code[1,0]
res=correct_decisions(m,fn,optimizer=opt,objective=obj,protect_visual=True)
assert res['accepted'] and res['proposal_only'] and res['correction_norm']==0
# A genuinely failed nonlinear update restores parameters and moments.
ac=ActionCoordinates(m)
import copy
opt_state=copy.deepcopy(opt.state_dict())
res=correct_decisions(m,lambda:torch.stack([m.code[1,0]*0-1]),optimizer=opt,objective=obj,protect_visual=True)
assert not res['accepted'] and all(torch.equal(p,b) for p,b in zip(ac.params,ac.base))
assert torch.equal(opt.state_dict()['state'][ac.c]['momentum_buffer'],opt_state['state'][ac.c]['momentum_buffer'])
print('Residual flow equivalence and zero derivative, visual action compensation, proposal-only and rollback verified.')
from action_coordinate_correction import readout_score_proposal
ac=ActionCoordinates(m)
phi=torch.randn(4,m.d,dtype=torch.double)
E=torch.zeros(4,m.vocab_size,dtype=torch.double);E[0,1]=.2;E[1,2]=-.3
d,err,rank=readout_score_proposal(ac,phi,E)
old=phi@m.code[:,:m.d].T
oldO=m.direction(torch.arange(m.vocab_size)).detach()
ac.write(d)
assert rank==4 and err.abs().max()<1e-12
assert torch.allclose(phi@m.code[:,:m.d].T-old,E,atol=1e-12,rtol=0)
assert torch.allclose(m.direction(torch.arange(m.vocab_size)),oldO,atol=1e-12,rtol=0)
ac.write(d,0.)
print('Readout minimum raw-score proposal checked.')
