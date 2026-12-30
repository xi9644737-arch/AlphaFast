import torch
from evidence_relation import EvidenceRelationAlpha
from action_coordinate_correction import ActionCoordinates, minimum_inequality_step
torch.manual_seed(42)
m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.03)
ac=ActionCoordinates(m)
delta=torch.zeros(sum(p.numel() for p in ac.params),dtype=torch.double)
off=sum(p.numel() for p in ac.params[:ac.c])
view=delta[off:off+m.code.numel()].view_as(m.code)
view[:,:m.d].normal_(std=.01)
old=m.direction(torch.arange(m.vocab_size)).detach().clone()
ac.write(delta)
assert torch.allclose(old,m.direction(torch.arange(m.vocab_size)),atol=1e-12,rtol=0)
ac.write(delta,0.)
# A change with zero dO must also preserve the effective observation.
off=sum(p.numel() for p in ac.params[:ac.a])
delta[off:off+m.rec.weight.numel()].normal_(std=.002)
ac.write(delta)
assert torch.allclose(old,m.direction(torch.arange(m.vocab_size)),atol=1e-12,rtol=0)
ac.write(delta,0.)
# Test the exact chain-rule on a deterministic differentiable scalar with no detached normalizer.
ids=torch.tensor([1,2,3]);v=m.direction(ids).square().sum()+.1*m.code[:,:m.d].square().sum()+.2*m.rec.weight.square().sum()
g=ac.row(v)
eps=1e-5
def val():return m.direction(ids).square().sum()+.1*m.code[:,:m.d].square().sum()+.2*m.rec.weight.square().sum()
ac.write(delta,eps);hi=val()
ac.write(delta,-eps);lo=val()
ac.write(delta,0.)
assert torch.allclose((hi-lo)/(2*eps),g@delta,rtol=1e-6,atol=1e-9)
J=torch.tensor([[1.,0.],[1.,1.],[0.,1.]],dtype=torch.double)
b=torch.tensor([1.,1.,1.],dtype=torch.double)
d,r=minimum_inequality_step(J,b)
assert torch.allclose(d,torch.ones_like(d),atol=1e-10) and r.max()<1e-10
print("Effective coordinate preservation, chain rule and feasible minimum correction verified.")