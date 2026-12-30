"""Check Eq.23 and native closed action Eq.37 on numerical identities."""
import torch
from causal_action import causal_coordinate,CausalActionAlpha

def main():
 torch.manual_seed(7);Z=torch.randn(9,2,dtype=torch.float64);K=torch.randn(9,4,dtype=torch.float64);Y=torch.randn(9,3,dtype=torch.float64)
 C,u,v,g=causal_coordinate(Z,K,Y);E=Y-Z@(torch.linalg.pinv(Z)@Y)
 err=(Y-Z@C-(K@u)[:,None]*v).square().sum();assert abs(float(err+g-E.square().sum()))<1e-10
 m=CausalActionAlpha(['中'],3).eval();z=torch.tensor([[1.,.3,.4]],dtype=torch.float64);B=torch.eye(3,dtype=torch.float64);B[0,1]=.2;B[1,2]=.3
 R=torch.randn(3,m.vocab_size,dtype=torch.float64);m.set_linear_readout(R)
 h=m.state(z);h2=m.advance(h,B[None]);h3=m.advance(h2,B[None]);assert (m.coords(h3)-z@B@B).abs().max()<1e-9
 assert (m.read(h3)-z@B@B@R).abs().max()<1e-9
 print('residual rank-one and native composition errors',float(abs(err+g-E.square().sum())),float((m.coords(h3)-z@B@B).abs().max()),float((m.read(h3)-z@B@B@R).abs().max()))
if __name__=='__main__':main()
