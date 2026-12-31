"""Unified finite-source interface and learnable reversible physical geometry.
No alphabet, semantic labels, token vectors, independent inference state, or
learnable decoder. Shared discrete integer lifting uses real candidate scores;
continuous carrier phase is differentiable before physical quantization."""
import math, json, hashlib
import torch
from torch import nn
Q=4
HARDWARE=48
GAMMA=1/math.sqrt(2)
VERSION='alpha-relation-lattice-v1'
def source_pack(source,device=None):
    if isinstance(source,str):raw=source.encode('utf-8',errors='strict');meta={'format':'utf8'}
    elif isinstance(source,(bytes,bytearray)):raw=bytes(source);meta={'format':'bytes'}
    elif torch.is_tensor(source):
        t=source.detach().to('cpu').contiguous()
        if t.is_floating_point() and not torch.isfinite(t).all():raise ValueError('finite physical source required')
        # Numeric, pixel, audio and code byte tensors use one raw finite interface.
        if t.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64,torch.float16,torch.float32,torch.float64,torch.bool):raise ValueError('unsupported finite source dtype')
        raw=t.numpy().tobytes();meta={'format':'tensor','dtype':str(t.numpy().dtype),'shape':list(t.shape)}
    else:raise TypeError('supply a real text, bytes or finite sample tensor')
    data=torch.tensor(list(raw),device=device,dtype=torch.long)
    shifts=torch.tensor([6,4,2,0],device=device)
    z=((data[:,None]>>shifts)&3).reshape(-1)
    return z,meta
def source_unpack(z,meta):
    if z.ndim!=1 or z.numel()%4 or bool(((z<0)|(z>=Q)).any()):raise ValueError('incomplete/invalid q4 source boundary')
    data=(z.reshape(-1,4).to(torch.long)<<torch.tensor([6,4,2,0],device=z.device)).sum(-1)
    raw=bytes(data.cpu().tolist())
    fmt=meta['format']
    if fmt=='utf8':return raw.decode('utf-8',errors='strict')
    if fmt=='bytes':return raw
    if fmt=='tensor':
        import numpy as np
        arr=np.frombuffer(raw,dtype=np.dtype(meta['dtype']))
        if arr.size!=math.prod(meta['shape']):raise ValueError('incorrect physical sample count')
        return torch.from_numpy(arr.copy().reshape(meta['shape']))
    raise ValueError('unknown physical format')
class PhysicalRelationCodec(nn.Module):
    def __init__(self):
        super().__init__()
        # Two identical shared local lifting laws on alternating physical
        # lattice colours. No per-symbol, per-task or per-position learnt ID.
        self.eta_d=nn.Parameter(torch.zeros(2,6),requires_grad=False)
        self.eta_c=nn.Parameter(torch.zeros(4))
        self.register_buffer('version_counter',torch.zeros((),dtype=torch.long))
    def _condition(self,z,indices,layer):
        n=z.numel()
        if not len(indices):return z.new_zeros((0,))
        # Frozen public order; only unchanged parity supplies the conditioner.
        def neighbor(offset):
            ix=indices+offset;ok=(ix>=0)&(ix<n)
            return torch.where(ok,z[ix.clamp(0,max(n-1,0))].to(self.eta_d)/1.5-1.,torch.zeros(len(ix),device=z.device,dtype=self.eta_d.dtype))
        l,r=neighbor(-1),neighbor(1);l3,r3=neighbor(-3),neighbor(3)
        phi=torch.stack((torch.ones_like(l),l,r,l*r,(l+r).tanh(),(l3+r3)*.5),-1)
        return torch.round(phi@self.eta_d[layer]).long()
    def lift(self,z,inverse=False):
        z=z.long().clone()
        if not len(z):return z
        layers=(1,0) if inverse else (0,1)
        for layer in layers:
            target=torch.arange(1-layer,len(z),2,device=z.device)
            shift=self._condition(z,target,layer)
            z[target]=(z[target]-shift if inverse else z[target]+shift).remainder(Q)
        return z
    def angles(self,n,like):
        j=torch.arange(n,device=like.device,dtype=like.dtype);t=torch.log1p(j)
        p=torch.stack((torch.ones_like(j),t.sin(),t.cos(),(t*.37).sin()),-1)
        return p@self.eta_c.to(like)
    def carrier(self,z):
        if len(z)%2:raise ValueError('physical pair needs both components')
        v=(2*z.to(self.eta_c)/(Q-1)-1).reshape(-1,2)
        angle=self.angles(len(v),v);c,s=angle.cos(),angle.sin()
        return GAMMA*torch.stack((c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]),-1)
    def encode(self,source):
        z,meta=source_pack(source,self.eta_c.device)
        return self.carrier(self.lift(z)),meta
    def decode(self,physical,length,meta):
        if length==0:return source_unpack(torch.empty(0,device=physical.device,dtype=torch.long),meta)
        if length%2 or length>physical.numel():raise ValueError('incomplete physical pair')
        x=physical.flatten()[:length].reshape(-1,2)
        if not torch.isfinite(x).all() or bool((x.abs()>1+1e-6).any()):raise ValueError('invalid physical amplitude')
        angle=self.angles(len(x),x);c,s=angle.cos(),angle.sin()
        v=torch.stack((c*x[:,0]+s*x[:,1],-s*x[:,0]+c*x[:,1]),-1)/GAMMA
        raw=(v+1)*(Q-1)/2;z=raw.round().long()
        if bool(((z<0)|(z>=Q)).any()):raise ValueError('physical grid out of range')
        nearest=2*z.to(v)/(Q-1)-1
        if bool(((v-nearest).norm(dim=-1)>=1/(Q-1)).any()):raise ValueError('physical grid recovery margin exceeded')
        return source_unpack(self.lift(z.flatten(),inverse=True),meta)
    def field(self,sources,like):
        rows=[self.encode(s)[0].to(like) for s in sources]
        lengths=torch.tensor([len(x) for x in rows],device=like.device,dtype=torch.long)
        # Positions are actual physical pairs, not windows, characters or
        # semantic units. 24 pairs are simultaneous device lanes; arbitrary
        # adjacent or overlapping ranges can be selected.
        N=max(1,int(lengths.max()));values=like.new_zeros(len(rows),N,HARDWARE)
        valid=torch.zeros_like(values,dtype=torch.bool)
        for k,values_k in enumerate(rows):
            j=torch.arange(len(values_k),device=like.device);lane=(j%24)*2
            values[k,j,lane]=values_k[:,0];values[k,j,lane+1]=values_k[:,1]
            valid[k,j,lane]=True;valid[k,j,lane+1]=True
        return values,lengths,valid
    def packet(self,source):
        values,meta=self.encode(source)
        return {'values':values.flatten(),'length':values.numel(),'ended':True,'meta':meta,'version':int(self.version_counter)}
    def transduce(self,wave):
        length=int(wave['length']);ended=bool(wave['ended'])
        if wave['version']!=int(self.version_counter):raise ValueError('physical version mismatch; use original version')
        if not ended:return '',False,False,wave
        try:
            data=self.decode(wave['values'],length,wave['meta'])
        except (ValueError,UnicodeError):
            return '\ufffd',ended,False,wave
        return data,ended,True,wave
