"""A candidate operational quotient of input/output maps with shared relation action.
The same row participates in encoding and reading; the same rec map transforms
both observed evidence and the current field. Exact at migration, not training-equivalent.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from alpha import UnicodeRelationAlpha

class SharedRelationAlpha(UnicodeRelationAlpha):
    def __init__(self,symbols=()):
        super().__init__(symbols)
        a=self.m+self.k
        del self.emb,self.content_readout,self.stop_readout,self.inp,self.emission_delta
        self.code=nn.Parameter(torch.zeros(self.vocab_size,self.d+a))
        self.visual_residual=nn.Parameter(torch.zeros(self.sensor.in_features,a))
        self.action_delta=nn.Parameter(torch.zeros(a))

    @torch.no_grad()
    def migrate(self,old):
        W=torch.cat((old.stop_readout,old.content_readout),0)
        effective=old.emb.weight@old.inp.weight.T
        self.rec.load_state_dict(old.rec.state_dict())
        self.sensor.load_state_dict(old.sensor.state_dict())
        self.read_norm.load_state_dict(old.read_norm.state_dict())
        self.duration.copy_(old.duration)
        self.state_scale.copy_(old.state_scale)
        self.eye_mix=old.eye_mix
        self.code.copy_(torch.cat((W,effective-W@self.rec.weight.T),-1))
        self.visual_residual.copy_(old.sensor.weight.T@(old.inp.weight-self.rec.weight).T)
        self.action_delta.copy_(old.emission_delta@old.inp.weight.T)
        return self

    def read(self,h):
        W=self.code[:,:self.d]
        scale=self.d**.5*W[:256].square().mean().sqrt().clamp_min(1e-6)
        return F.linear(self.read_norm(h*self.state_scale),W)/scale

    def direction(self,x):
        row=F.embedding(x,self.code);w,r=row.split((self.d,self.m+self.k),-1)
        return F.linear(w,self.rec.weight)+r

    def forward(self,x,h=None,details=False):
        o=self.direction(x);h=o.new_zeros(len(x),self.d) if h is None else h;states=[]
        for j in range(x.shape[1]):
            h=self.advance(h,o[:,j]);states.append(h)
        trace=torch.stack(states,1);logits=self.read(trace)
        return (logits,h,trace) if details else logits

    def generated(self,x,h):
        o=self.direction(x)+self.action_delta;states=[]
        for j in range(x.shape[1]):
            h=self.advance(h,o[:,j]);states.append(h)
        trace=torch.stack(states,1)
        return self.read(trace),h,trace

    def observe(self,h,pixels):
        gain=1+self.eye_mix*(2*torch.sigmoid((h*self.state_scale@self.sensor.weight)/self.d**.5)-1)
        sensed=gain*pixels
        return self.advance(h,F.linear(self.sensor(sensed),self.rec.weight)+sensed@self.visual_residual)

@torch.no_grad()
def migrate_promoted_symbols(old,new,initial_effective=None,initial_readout=None):
    """Expand the reversible symbol alphabet without changing old row IDs or weights.
    Newly promoted characters use one action; their old byte path is still decodable.
    No claim of exact dynamical equivalence across that changed action sequence.
    """
    if tuple(new.symbols[:len(old.symbols)])!=tuple(old.symbols):
        raise ValueError('promotion must preserve existing IDs')
    n=new.vocab_size-old.vocab_size
    if n<=0:raise ValueError('no additional symbols')
    src=old.state_dict();dst=new.state_dict()
    for k,v in src.items():
        if k=='code':continue
        if dst[k].shape!=v.shape:raise ValueError('unexpected migration shape')
        dst[k].copy_(v)
    new.load_state_dict(dst)
    new.eye_mix=old.eye_mix
    new.code[:old.vocab_size].copy_(old.code)
    W=new.code.new_zeros((n,new.d)) if initial_readout is None else initial_readout.to(new.code)
    if initial_effective is None:
        O=torch.stack([old.direction(torch.tensor(old.encode(c),device=old.code.device)).mean(0) for c in new.symbols[len(old.symbols):]])
    else:O=initial_effective.to(new.code)
    new.code[old.vocab_size:].copy_(torch.cat((W,O-W@new.rec.weight.T),-1))
    return new

def migrate_optimizer_rows(optimizer,old_state,new_model,old_rows):
    """Retain existing Adam-style moments, zero-init only the new symbol rows."""
    import copy
    state=copy.deepcopy(old_state)
    target=[p for group in optimizer.param_groups for p in group['params']]
    ids=[i for group in state['param_groups'] for i in group['params']]
    if len(target)!=len(ids):raise ValueError('optimizer parameter layout changed')
    for pid,p in zip(ids,target):
        for k,v in state['state'].get(pid,{}).items():
            if torch.is_tensor(v) and v.ndim>0 and v.shape!=p.shape:
                if p is not new_model.code or v.shape[0]!=old_rows or v.shape[1:]!=p.shape[1:]:
                    raise ValueError('unexpected optimizer state shape')
                z=v.new_zeros(p.shape);z[:old_rows]=v;state['state'][pid][k]=z
    optimizer.load_state_dict(state)
