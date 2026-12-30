import torch
from feedback import relation_pushforward, projected_correction

def check():
    X=torch.tensor([[.3,.2],[.1,.4]],dtype=torch.float64);B=torch.tensor([[.5,-.3],[.9,.1]],dtype=torch.float64)
    lhs=(B*relation_pushforward(X,B)).sum();bound=(1-torch.linalg.svdvals(X).max()**2)*B.square().sum();assert lhs>=bound-1e-12
    # Algebraic illustration only, no model capability score.
    J=torch.tensor([[1.,0.]],dtype=torch.float64);g=torch.tensor([1.,1.],dtype=torch.float64)
    d,r=projected_correction(g,J,-.2);assert r['feasible'] and torch.allclose(d,torch.tensor([0.,-.2],dtype=torch.float64),atol=1e-12)
    d,r=projected_correction(g,J,-.2,torch.tensor([-.1],dtype=torch.float64));assert r['feasible'] and torch.allclose(d,torch.tensor([-.1,-.1],dtype=torch.float64),atol=1e-12)
    d,r=projected_correction(torch.tensor([1.,0.]),J,-.2);assert d is None and not r['feasible']
    print('Actual-feedback correction algebra checks passed; no model benchmark.')
if __name__=='__main__':check()
