import torch
from evidence_relation import EvidenceRelationAlpha
from action_program import encode_utf8_fragments,compile_action,apply_action
m=EvidenceRelationAlpha(('六','苹果'[0])).double()
with torch.no_grad():m.code.normal_(std=.03)
text='six六苹果🙂。';raw=text.encode()
for i in range(len(raw)+1):
 assert encode_utf8_fragments(m,[raw[:i],raw[i:]])==m.encode(text)
assert encode_utf8_fragments(m,[bytes([b]) for b in raw])==m.encode(text)
h=torch.randn(3,m.d,dtype=torch.double)*.03
p=compile_action(m,m.encode(text))
direct=apply_action(m,p,h)
part=apply_action(m,p[2:],apply_action(m,p[:2],h))
assert torch.equal(direct,part)
assert torch.equal(apply_action(m,p[:0],h),h)
t=torch.tensor([m.encode(text)]).expand(3,-1)
_,s,_=m(t,h,True)
assert torch.allclose(direct,s,atol=1e-12,rtol=0)
print('Arbitrary UTF-8 transport cuts, ordered native program reuse and empty action verified.')
