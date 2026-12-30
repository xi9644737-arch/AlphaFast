import math,torch
from alpha import UnicodeRelationAlpha,relation_action,local_reorganize

def check():
    # Algebraic example only, not a model task or benchmark.
    D=torch.diag(torch.tensor([.75,.25],dtype=torch.float64));phi=math.pi/4
    U=torch.tensor([[math.cos(phi),-math.sin(phi)],[math.sin(phi),math.cos(phi)]],dtype=torch.float64)
    X=torch.stack((D,U@D))[None]
    Y,_,_,R=relation_action(X,details=True)
    Z,_,_,R2=relation_action(Y,details=True)
    I=torch.eye(2,dtype=torch.float64)
    assert (R.transpose(-1,-2)@R-I).abs().max()<1e-10
    assert (torch.linalg.svdvals(X)-torch.linalg.svdvals(Y)).abs().max()<1e-10
    assert (R-R2).norm()>0
    _,R,beta,K,W,S,M=local_reorganize(X,True);D=R-I
    G=((R.transpose(-1,-2)@S@R-S)*M).sum((-1,-2));P=((D.transpose(-1,-2)@D)*W).sum((-1,-2));lower=(K*D).sum((-1,-2))-.5*beta.squeeze(-1).squeeze(-1)*D.square().sum((-1,-2))-.5*P
    assert (G-.5*P>=lower-1e-10).all()
    assert (lower>=-1e-10).all()
    model=UnicodeRelationAlpha(('中','文','语','义'))
    text='Chinese 中文, unseen: 🦊';ids=model.encode(text)
    assert model.decode(ids)==text
    h=torch.zeros(1,model.d);x=torch.tensor([ids]);logits,h,trace=model(x,h,details=True)
    assert logits.shape==(1,len(ids),model.vocab_size) and torch.isfinite(logits).all()
    assert torch.linalg.svdvals(h.reshape(-1,model.rel_m,model.k)).max()<1.00001
    print('Algebraic and reversible interface checks passed. No capability benchmark was run.')
if __name__=='__main__':check()
