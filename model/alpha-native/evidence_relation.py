"""Native relation action refined by residual-field tangent, not an extra reasoning module."""
import math,torch
import torch.nn as nn
from shared_relation import SharedRelationAlpha
from alpha import unit,mv,open_residual_flow,local_reorganize,innovation_residual,endpoint_open_generator,curvature_tangent_step,endpoint_boost_coordinate,generator_boost_coordinate,rational_open_flow,bounded_relation_endpoint

class EvidenceRelationAlpha(SharedRelationAlpha):
    def __init__(self,symbols=(),rel_m=20,normalization_reference_m=40):
        super().__init__(symbols)
        if rel_m<1 or normalization_reference_m<=0:raise ValueError('invalid relation dimensions')
        self.normalization_reference_m=normalization_reference_m
        if rel_m!=self.rel_m:
            self.rel_m=rel_m;self.m=self.n_relations*rel_m;self.d=self.m*self.k
            self.state_scale.fill_(math.sqrt(self.d))
            self.sensor=nn.Linear(8*24,self.d,bias=False)
            self.read_norm=nn.LayerNorm(self.d);self.rec=nn.Linear(self.d,self.m+self.k)
            self.code=nn.Parameter(torch.zeros(self.vocab_size,self.d+self.m+self.k))
            self.visual_residual=nn.Parameter(torch.zeros(self.sensor.in_features,self.m+self.k))
            self.action_delta=nn.Parameter(torch.zeros(self.m+self.k))
        self.evidence_step=nn.Parameter(torch.zeros(()))
        # Research homotopy from the deployed field to innovation-preserving flow.
        # No new learned parameter and no separate inference path.
        self.residual_transport_strength=0.
        self.endpoint_transport_mix=0.
        self.curvature_transport_mix=0.
        self.endpoint_innovation_mix=0.
        self.closed_exposure_mix=0.

    def open_arguments(self,h,o,direct_endpoint=False):
        X=h.reshape(-1,self.n_relations,self.rel_m,self.k)
        z=self.rec(h*self.state_scale)+o
        # Preserve the radial normalization when an isometric row refinement
        # replicates the row coordinates but not the column direction.
        if self.m==self.normalization_reference_m:
            power=z.square().mean(-1,keepdim=True)
        else:
            ar0,br0=z.split((self.m,self.k),-1)
            power=(ar0.square().sum(-1,keepdim=True)*(self.normalization_reference_m/self.m)+br0.square().sum(-1,keepdim=True))/(self.normalization_reference_m+self.k)
        z=z/(1+power).sqrt()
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
        legacy=unit(b+self.evidence_step.tanh()*v)
        if self.curvature_transport_mix:
            safe=curvature_tangent_step(X,b,target,self.evidence_step.tanh())
            b=unit(legacy+self.curvature_transport_mix*(safe-legacy))
        else:b=legacy
        q=mv(X,b)
        residual=target-q
        if self.residual_transport_strength:
            residual=innovation_residual(q,residual,self.residual_transport_strength)
        rate=self.duration.tanh()*br.norm(dim=-1,keepdim=True)/math.sqrt(self.k)
        if self.endpoint_transport_mix:
            # One scalar relation-change budget, not independent radial/tangent gains.
            # Current duration magnitude supplies a smooth bounded fraction away from zero.
            fraction=-torch.expm1(-rate.abs())
            # Keep the very same effective innovation in the finite endpoint
            # path. The legacy endpoint used target-q even after transforming
            # the residual, silently bypassing that transform at mix=1.
            displacement=fraction*((target-q)+self.endpoint_innovation_mix*(residual-(target-q)))
            endpoint=bounded_relation_endpoint(q,displacement) if self.endpoint_innovation_mix else q+displacement
            valid=(q.square().sum(-1,keepdim=True)<1-1e-5)&(endpoint.square().sum(-1,keepdim=True)<1-1e-5)
            old=rate*residual
            if direct_endpoint and self.endpoint_transport_mix==1.:
                return X,torch.where(valid,endpoint_boost_coordinate(q,endpoint),generator_boost_coordinate(old)),b,torch.ones_like(rate)
            gen=torch.where(valid,endpoint_open_generator(q,endpoint),old)
            residual=old+self.endpoint_transport_mix*(gen-old)
            rate=torch.ones_like(rate)
        return X,residual,b,rate

    def advance(self,h,o,e=None):
        direct=self.endpoint_transport_mix==1.
        X,r,b,rate=self.open_arguments(h,o,direct_endpoint=direct)
        y=rational_open_flow(X,r,b) if direct else open_residual_flow(X,r,b,rate)
        if self.closed_exposure_mix:
            # Half-rapidity d supplies the actual finite action exposure:
            # tanh(t)=2||d||/(1+||d||²). Couple closed reorganization to
            # this event rather than an unconditional unit exposure.
            d=r if direct else generator_boost_coordinate(rate*r)
            mag=d.norm(dim=-1,keepdim=True)
            exposure=1+self.closed_exposure_mix*(2*mag/(1+mag.square())-1)
            return local_reorganize(y,exposure=exposure).flatten(1)
        return local_reorganize(y).flatten(1)

    def consequence(self,h,ids):
        """Joint log probability of a supplied actual outcome and its native continuation.
        ids includes the terminal event if the outcome is complete. Only actual
        nonterminal actions advance the relation field. This is the model's
        conditional output law, not a calibrated posterior over latent hypotheses.
        """
        if ids.ndim!=2 or ids.shape[1]<1:raise ValueError("expected batch and outcome sequence")
        if ids.shape[1]>1 and (ids[:,:-1]==0).any():raise ValueError("terminal must be last")
        if ids.shape[1]==1:
            logits=self.read(h)[:,None,:];hnext=h
        else:
            z,hnext,_=self.generated(ids[:,:-1],h)
            logits=torch.cat((self.read(h)[:,None,:],z),1)
        logmass=logits.log_softmax(-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1)
        if (ids[:,-1]!=0).any():
            _,advanced,_=self.generated(ids[:,-1:],hnext)
            hnext=torch.where((ids[:,-1]!=0).unsqueeze(-1),advanced,hnext)
        return logmass.sum(-1),hnext,logits

    def conditional_consequences(self,h,observations,outcomes):
        """Compare actual alternative consequences under current conditions.
        Temporary differentiable branches use the same field; no persistent
        hypothesis, fixed semantic label, or separately learned relation table.
        """
        states=[self(q,h,True)[1] for q in observations]
        matrix=torch.stack([torch.stack([self.consequence(s,y)[0] for y in outcomes],-1) for s in states],-2)
        return matrix,states

    def advance_batch(self,ids,lengths,h,generated=False):
        """Padded execution of the SAME action law. Padding is not an event.
        Each row retains its terminal state; valid positions have ordinary derivatives.
        """
        if ids.ndim!=2 or lengths.ndim!=1 or ids.shape[0]!=lengths.numel():raise ValueError("invalid ragged batch")
        if bool((lengths<0).any()) or bool((lengths>ids.shape[1]).any()):raise ValueError("invalid lengths")
        o=self.direction(ids)+(self.action_delta if generated else 0)
        return self.advance_directions(o,lengths,h)

    def advance_directions(self,o,lengths,h,read=True):
        """One native recurrence for any effective observation direction.
        Ragged masks never introduce padding events. Skip unused readouts.
        """
        if o.ndim!=3 or o.shape[-1]!=self.m+self.k or lengths.ndim!=1 or lengths.numel()!=o.shape[0]:
            raise ValueError("invalid direction batch")
        if bool((lengths<0).any()) or bool((lengths>o.shape[1]).any()):raise ValueError("invalid lengths")
        states=[]
        for j in range(o.shape[1]):
            nxt=self.advance(h,o[:,j])
            h=torch.where((lengths>j).unsqueeze(-1),nxt,h)
            states.append(h)
        trace=torch.stack(states,1) if states else h.new_empty((h.shape[0],0,self.d))
        logits=self.read(trace) if read else None
        return logits,h,trace

