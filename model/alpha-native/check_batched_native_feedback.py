import torch
import torch.nn.functional as F
from evidence_relation import EvidenceRelationAlpha
from batched_native_feedback import batch_objective
torch.manual_seed(31);m=EvidenceRelationAlpha().double()
with torch.no_grad():m.code.normal_(std=.1)
h=torch.randn(1,m.d,dtype=torch.float64)*.02
examples=[(h,'AB','CD'),(h,'B','A')]
def separate(s,q,a):
 ids=torch.tensor([m.encode(a)+[0]])
 _,h,_=m(torch.tensor([m.encode(q)]),s,True)
 logmass,_,logits=m.consequence(h,ids);l=logits[0];t=ids[0]
 total=-logmass.sum();n=t.numel()
 if n>2:
  z,_,_=m(ids[:,:-2],h,True);total+=F.cross_entropy(z[0],t[1:-1],reduction='sum');n+=t[1:-1].numel()
 stop=l[:,0]-torch.logsumexp(l[:,1:],-1);right=l.gather(1,t[:,None]).squeeze(1)
 wrong=l.masked_fill(F.one_hot(t,m.vocab_size).bool(),float('-inf')).amax(1)
 return total/n+F.binary_cross_entropy_with_logits(stop,(t==0).double())+F.softplus(.5+wrong-right).mean()
a=torch.stack([separate(*x) for x in examples]).mean();b=batch_objective(m,examples)
# Float32 stop labels promote in the batch objective; use a small tolerance.
assert torch.allclose(a,b,atol=1e-7)
ga=torch.autograd.grad(a,m.rec.weight)[0];gb=torch.autograd.grad(b,m.rec.weight)[0]
assert torch.allclose(ga,gb,atol=1e-7)
print("Masked batched teacher feedback agrees with individual loss and gradients.")
