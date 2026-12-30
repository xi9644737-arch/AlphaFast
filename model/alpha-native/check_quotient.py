import torch
from alpha import open_flow,local_reorganize
from anchored_quotient import init_quotient,quotient_open,quotient_closed

# Mathematical check only: selected anchor directions from the current relation, no ability benchmark.
X=torch.tensor([[[[.2,.1],[0.,.35],[.15,-.2]],[[.4,-.1],[.1,.2],[0.,.15]]]],dtype=torch.float64)
U=torch.linalg.qr(torch.stack((X[0,0,:,0],X[0,1,:,1]),-1),mode='reduced')[0]
c=torch.tensor([[.6,.8]],dtype=X.dtype);b=torch.tensor([[.8,.6]],dtype=X.dtype);t=torch.tensor([[.15]],dtype=X.dtype);G,P=init_quotient(X,U);G,P=quotient_open(G,P,c,b,t,0);Y=X.clone();Y[:,0]=open_flow(X[:,0],c@U.T,b,t)
for _ in range(4): G,P=quotient_closed(G,P,2);Y=local_reorganize(Y)
G0,P0=init_quotient(Y,U);assert (G-G0).abs().max()<1e-12;assert (P-P0).abs().max()<1e-12
print('Anchored open/closed quotient identities passed; no model benchmark.')
