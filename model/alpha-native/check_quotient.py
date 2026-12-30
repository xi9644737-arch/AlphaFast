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

# A deliberately removed direction may be genuinely undecidable until it is measured.
from anchored_quotient import consequence_uncertainty,refine_projection,drop_projection
Z=torch.cat((X[:,0],X[:,1]),-1);G0,P0=init_quotient(X,U);res=Z[0]-U@(U.T@Z[0]);idx=int(res.norm(dim=0).argmax());ap=res[:,idx];n=ap.norm();assert n>1e-6;u=ap/n;v=torch.zeros(1,4,dtype=X.dtype);v[0,idx]=1.;before=consequence_uncertainty(G0,P0,v,n);observed=(u@Z[0]).unsqueeze(0);refined,_=refine_projection(G0,P0,observed);after=consequence_uncertainty(G0,refined,v,n);restored=consequence_uncertainty(G0,drop_projection(G0,refined,2),v,n);assert float(after)<1e-8;assert torch.allclose(before,restored,atol=1e-12);print('Observed refinement eliminates the selected residual uncertainty; forgetting restores it.')
