"""Closed relation evolution in its packed Gram coordinate; no private source state."""
import torch
from alpha import polar_stable

def blocks(X):
 # G_ij = X_i^T X_j. Relative closed evolution depends only on this block Gram field.
 return torch.stack([torch.stack([X[:,i].transpose(-1,-2)@X[:,j] for j in range(2)],dim=1) for i in range(2)],dim=1)
def packed(G):
 B,N,_,k,_=G.shape;A=G.transpose(2,3).reshape(B,N*k,N*k);i,j=torch.triu_indices(N*k,N*k,device=G.device);return A[:,i,j]
def unpack(P,k):
 B=P.shape[0];n=2*k;i,j=torch.triu_indices(n,n,device=P.device);A=P.new_zeros(B,n,n);A[:,i,j]=P;A[:,j,i]=P;return A.reshape(B,2,k,2,k).transpose(2,3)
def gram_rotations(G):
 S=torch.stack((G[:,0,0],G[:,1,1]),1);Sj=S.flip(1);Q=torch.stack((G[:,1,0],G[:,0,1]),1);M=Q.transpose(-1,-2)@Q;K=S@M-M@S;K=.5*(K-K.transpose(-1,-2));W=S@Sj@S;W=.5*(W+W.transpose(-1,-2));I=torch.eye(S.shape[-1],device=S.device,dtype=S.dtype)
 fn=lambda A:A.square().sum((-1,-2),keepdim=True).clamp_min(1e-30).sqrt();beta=torch.maximum(fn(S)*fn(M),fn(W)).clamp_min(1e-12);return polar_stable(I+(W+K)/beta)
def closed_compact(X,steps):
 if steps<0:raise ValueError('negative steps')
 k=X.shape[-1];G=packed(blocks(X));P=torch.eye(k,device=X.device,dtype=X.dtype).expand(X.shape[0],2,k,k).clone()
 for _ in range(steps):
  B=unpack(G,k);R=gram_rotations(B);P=P@R
  G=packed(torch.stack([torch.stack([R[:,i].transpose(-1,-2)@B[:,i,j]@R[:,j] for j in range(2)],dim=1) for i in range(2)],dim=1))
 return X@P,G,P