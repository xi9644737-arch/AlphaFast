"""Exact algebraic quotient for closed and anchor-supported open relations.
Temporary research geometry, not a fixed semantic representation.
"""
import torch
from alpha import mv, outer, polar_stable

def init_quotient(X,U):
 # X=(batch,2,m,k), U=(m,r) common orthonormal anchors. Relative structure + only selected observable projections.
 Z=torch.cat((X[:,0],X[:,1]),-1);return Z.transpose(-1,-2)@Z,U.transpose(-1,-2)@Z

def quotient_open(G,P,c,b,t,index):
 # a=U c is frozen current condition, b unit; c,b:(batch,r/k), t:(batch,1).
 k=b.shape[-1];sl=slice(index*k,(index+1)*k);r=mv(P[:,:,sl].transpose(-1,-2),c);sh=torch.sinh(t);cm=2*torch.sinh(t/2).square();d=cm*r+sh*b;w=sh*r+cm*b;den=1+(w*b).sum(-1,keepdim=True)
 # Z'= (Z+a d_emb^T) L, L has changed kxk diagonal block only.
 D=torch.zeros_like(G[...,0,:]);D[:,sl]=d;R=mv(P.transpose(-1,-2),c)
 GY=G+outer(R,D)+outer(D,R)+outer(D,D)*c.square().sum(-1,keepdim=True).unsqueeze(-1);PY=P+outer(c,D)
 I=torch.eye(G.shape[-1],device=G.device,dtype=G.dtype).expand_as(G).clone();I[:,sl,sl]=I[:,sl,sl]-outer(b,w)/den.unsqueeze(-1)
 return I.transpose(-1,-2)@GY@I,PY@I

def quotient_closed(G,P,k):
 # Same local curvature core as model, no full X reconstruction.
 S=torch.stack((G[:,:k,:k],G[:,k:,k:]),1);Sj=S.flip(1);Q=torch.stack((G[:,k:,:k],G[:,:k,k:]),1);M=Q.transpose(-1,-2)@Q;K=S@M-M@S;K=.5*(K-K.transpose(-1,-2));W=S@Sj@S;W=.5*(W+W.transpose(-1,-2));fn=lambda A:A.square().sum((-1,-2),keepdim=True).clamp_min(1e-30).sqrt();beta=torch.maximum(fn(S)*fn(M),fn(W)).clamp_min(1e-12);R=polar_stable(torch.eye(k,dtype=G.dtype,device=G.device)+(K+W)/beta);L=torch.zeros_like(G);L[:,:k,:k]=R[:,0];L[:,k:,k:]=R[:,1];return L.transpose(-1,-2)@G@L,P@L
def residual_gram(G,P):
 R=G-P.transpose(-1,-2)@P;return .5*(R+R.transpose(-1,-2))
def consequence_uncertainty(G,P,v,orthogonal_direction_norm):
 R=residual_gram(G,P);return orthogonal_direction_norm*(v*mv(R,v)).sum(-1).clamp_min(0).sqrt()
def refine_projection(G,P,measured_row):
 # A genuinely measured unit-anchor projection row, not a guessed value from a discarded state.
 Q=torch.cat((P,measured_row.unsqueeze(-2)),dim=-2);R=residual_gram(G,Q);eig=torch.linalg.eigvalsh(R).amin(-1)
 if (eig < -1e-9).any():raise ValueError('new projection inconsistent with existing Gram evidence')
 return Q,R
def drop_projection(G,P,index):
 # Intentionally discard only this observable row; possible future uncertainty is represented by residual Gram.
 return torch.cat((P[:,:index],P[:,index+1:]),dim=1)