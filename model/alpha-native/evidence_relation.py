"""Native relation action refined by residual-field tangent, not an extra reasoning module."""
import math,torch
import torch.nn as nn
from shared_relation import SharedRelationAlpha
from alpha import unit,mv,open_flow,local_reorganize

class EvidenceRelationAlpha(SharedRelationAlpha):
    def __init__(self,symbols=()):
        super().__init__(symbols)
        self.evidence_step=nn.Parameter(torch.zeros(()))

    def advance(self,h,o,e=None):
        X=h.reshape(-1,self.n_relations,self.rel_m,self.k)
        z=self.rec(h*self.state_scale)+o
        z=z/(1+z.square().mean(-1,keepdim=True)).sqrt()
        ar,br=torch.tanh(z).split((self.m,self.k),-1)
        ar=ar.reshape(-1,2,self.rel_m);br=br[:,None,:].expand(-1,2,-1)
        b=unit(br);target=ar/math.sqrt(self.rel_m)
        residual=target-mv(X,b)
        # Steepest tangent correction preconditioned by remaining open-ball geometry.
        # This is geometric freedom, not calibrated statistical uncertainty.
        grad=mv(X.transpose(-1,-2),residual)
        g=grad-(b*grad).sum(-1,keepdim=True)*b
        S=X.transpose(-1,-2)@X
        v=g-mv(S,g);v=v-(b*v).sum(-1,keepdim=True)*b
        b=unit(b+self.evidence_step.tanh()*v)
        residual=target-mv(X,b);a=unit(residual)
        t=self.duration.tanh()*residual.norm(dim=-1,keepdim=True)*br.norm(dim=-1,keepdim=True)/math.sqrt(self.k)
        return local_reorganize(open_flow(X,a,b,t)).flatten(1)
