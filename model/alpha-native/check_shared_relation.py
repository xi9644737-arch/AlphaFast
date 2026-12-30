import torch
from alpha import UnicodeRelationAlpha
from shared_relation import SharedRelationAlpha
torch.manual_seed(17)
old=UnicodeRelationAlpha().double()
new=SharedRelationAlpha().double().migrate(old)
h=torch.linspace(-.05,.05,old.d,dtype=torch.float64).reshape(1,-1)
x=torch.tensor([[65,66,67]]);pixels=torch.linspace(0.,1.,old.sensor.in_features,dtype=torch.float64).reshape(1,-1)
def check(a,b): assert max(float((u-v).abs().max()) for u,v in zip(a,b))<1e-10
with torch.no_grad():
    a=old(x,h,True);b=new(x,h,True);check(a,b)
    pa=old.observe(a[1],pixels);pb=new.observe(b[1],pixels)
    assert (pa-pb).abs().max()<1e-10
    check(old.generated(x,pa),new.generated(x,pb))
g=torch.autograd.grad(new.direction(x).square().sum(),(new.code,new.rec.weight))
assert g[0][65,:old.d].norm()>0 and g[1].norm()>0
print("Shared action migration and cross-use derivatives passed.")
