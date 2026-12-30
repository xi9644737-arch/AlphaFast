import torch
from evidence_relation import EvidenceRelationAlpha
from actual_decision import prefix_legal,actual_decision_margins
from action_coordinate_correction import ActionCoordinates
m=EvidenceRelationAlpha(('五',)).double()
with torch.no_grad():m.code.normal_(std=.05)
for s in ['六','苹果','五','α','A','🙂','€']:
 ids=m.encode(s)
 for j in range(len(ids)+1):
  p=ids[:j]
  legal,complete=prefix_legal(m,p)
  expected=[]
  for i in range(1,m.vocab_size):
   try:m.decode_bytes(p+[i]).decode('utf8');expected.append(i)
   except UnicodeDecodeError as e:
    if e.reason=='unexpected end of data':expected.append(i)
  assert legal==expected
 target=torch.tensor(ids+[0])
 logits=torch.randn(len(target),m.vocab_size,dtype=torch.double,requires_grad=True)
 a,l=actual_decision_margins(m,logits,target)
 assert all(kind!='continue' for j,kind in l if not prefix_legal(m,ids[:j])[1])
 assert torch.isfinite(a).all()
# Exact derivative of the actual readout scale now participates in learning.
ac=ActionCoordinates(m)
h=torch.randn(1,m.d,dtype=torch.double)*.1
d=torch.randn(sum(p.numel() for p in ac.params),dtype=torch.double)*.001
def value():return m.read(h)[0,1]
g=ac.row(value())
ac.write(d,1e-5);hi=value().detach()
ac.write(d,-1e-5);lo=value().detach()
ac.write(d,0.)
assert torch.allclose((hi-lo)/2e-5,g@d,rtol=1e-5,atol=1e-8)
print('Legal prefix decisions match the decoder; actual readout scale derivative agrees with finite differences.')
from action_coordinate_correction import correct_decisions
from actual_decision import observed_consequence_margins
# Use a simple valid differentiable scalar purely to verify finite acceptance and the no-op boundary.
goal=lambda: torch.stack([m.code[1,0]-.4,m.code[2,0]+.4])
r=correct_decisions(m,goal)
assert r['accepted'] and torch.isfinite(goal()).all()
r=correct_decisions(m,lambda: torch.stack([m.code[1,0]+20]))
assert not r['accepted']
state=torch.zeros(1,m.d,dtype=torch.double)
a,l=observed_consequence_margins(m,[(state,'A','六')])
assert len(a)==len(l) and ('content' in [kind for _,_,kind in l])
print('Finite correction and native consequence margin entry point checked.')