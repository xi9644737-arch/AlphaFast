import random,torch
from raw_action_codec import pack_raw,unpack_raw,walsh48,pack_batch,bit_variation
from evidence_relation import EvidenceRelationAlpha
r=random.Random(1)
for bits in (96,128):
 for n in range(70):
  for data in (bytes(n),bytes(r.randrange(256) for _ in range(n))):
   v=pack_raw(data,bits)
   assert unpack_raw(v,bits)==data
   if v:
    h=torch.tensor(v,dtype=torch.float32)
    assert torch.allclose(walsh48(walsh48(h)),h,atol=2e-7)
    assert unpack_raw(walsh48(walsh48(h)).tolist(),bits)==data
    assert torch.allclose((walsh48(h).square().sum(-1)),h.square().sum(-1),atol=1e-5)
 assert pack_raw(bytes([0]),bits)!=pack_raw(bytes([0,0]),bits)
a,M=bit_variation([0b10110010,0b10110011,0b10110010]);assert a==0b10110010 and M==1
m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.02)
ids=torch.tensor([[65,66,67],[65,0,0]]);lengths=torch.tensor([3,1]);h=torch.zeros(2,m.d,dtype=torch.double)
l,s,t=m.advance_batch(ids,lengths,h)
ll,ss,tt=m.advance_directions(m.direction(ids),lengths,h)
assert torch.equal(s,ss) and torch.equal(l,ll) and torch.equal(t,tt)
none,ss,tt=m.advance_directions(m.direction(ids),lengths,h,read=False)
assert none is None and torch.equal(s,ss)
print('Raw blocks reversible and distinguish padding, Walsh orthogonal, native direction path and readout omission verified.')
from raw_action_codec import variable_plane_encode,variable_plane_decode
for width in (96,128):
 for blocks in ([0]*8,[42]*8,[r.randrange(1<<width) for _ in range(8)]):
  mask,fixed,var=variable_plane_encode(blocks,width)
  assert variable_plane_decode(width,mask,fixed,var)==blocks
print('Variable bit-plane body reconstruction checked; no recurrent skipping implied.')
from raw_action_codec import category_directions96
p,l=pack_batch([b'abcd',b''],h.device,96,dtype=torch.double,mix=False)
o=category_directions96(m,p)
v=m.sensor.weight.T@m.rec.weight.T+m.visual_residual
onehot=torch.zeros(192,dtype=torch.double)
for j,s in enumerate(p[0,0]):
 if s!=0:onehot[j*4+int(round(float((s*3+3)/2)))]=1
assert torch.allclose(o[0,0],onehot@v/(48**.5),atol=1e-12)
assert torch.equal(o[1,0],torch.zeros_like(o[1,0]))
gr=torch.autograd.grad(o.square().sum(),m.visual_residual)[0]
assert torch.isfinite(gr).all() and gr.norm()>0
print('Existing effective visual relation equals category gather, padding inactive and gradient verified.')
