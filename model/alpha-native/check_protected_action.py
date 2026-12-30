import torch
from evidence_relation import EvidenceRelationAlpha
from action_coordinate_correction import ProtectedAction,common_two_direction
torch.manual_seed(1)
m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.04)
x=torch.randn(11,m.d,dtype=torch.double)*.1
ids=torch.tensor([1,1,1,2,2,2,3,3,4,4,5])
def pre():return m.rec(x)+m.direction(ids)
for centered in (False,True):
 p=ProtectedAction(m,x,ids,centered)
 before=pre().detach()
 V=m.sensor.weight.T@m.rec.weight.T+m.visual_residual
 g=torch.randn_like(m.rec.weight)
 d=p.project(g)
 p.write(d,0.05)
 assert torch.allclose(pre(),before,atol=1e-12,rtol=0)
 assert torch.allclose(m.sensor.weight.T@m.rec.weight.T+m.visual_residual,V,atol=1e-12,rtol=0)
 p.write(d,0.)
 # finite gradient along allowed coordinates at an unseen input.
 q=torch.randn(1,m.d,dtype=torch.double)*.1
 fn=lambda:(m.rec(q)+m.direction(torch.tensor([1]))).square().sum()
 g=p.project(p.gradient(fn()))
 p.write(d,1e-5);hi=fn().detach()
 p.write(d,-1e-5);lo=fn().detach()
 p.write(d,0.)
 assert torch.allclose((hi-lo)/2e-5,(g*d).sum(),rtol=1e-6,atol=1e-8)
assert torch.equal(common_two_direction(torch.tensor([2.,0.]),torch.tensor([-2.,0.])),torch.zeros(2))
x=common_two_direction(torch.tensor([1.,0.]),torch.tensor([0.,1.]))
assert torch.allclose(x,torch.tensor([.5,.5]))
print('Strict and centered finite pre-action protection, visual compensation, gradient and common-direction solve verified.')
from action_coordinate_correction import ActionCoordinates,normalized_readout_proposal
ac=ActionCoordinates(m)
F=torch.randn(5,m.d,dtype=torch.double)
W=m.code[:,:m.d].detach().clone()
sig=W[:256].norm()/16
z=F@W.T/sig
goal=z.clone();goal[0,133]+=.02;goal[1,0]-=.02
d,info=normalized_readout_proposal(ac,F,goal)
assert d is not None
ac.write(d)
U=m.code[:,:m.d];z2=F@U.T/(U[:256].norm()/16)
assert torch.allclose(z2-z2[:,:256].mean(1,keepdim=True),goal-goal[:,:256].mean(1,keepdim=True),atol=1e-10,rtol=0)
ac.write(d,0.)
print('Scale-preserving relative logits, including byte and STOP, verified.')

