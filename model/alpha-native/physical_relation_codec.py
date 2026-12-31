"""Unified finite-source interface and learnable reversible physical geometry.
No alphabet, semantic labels, token vectors, independent inference state, or
learnable decoder. Shared discrete integer lifting uses real candidate scores;
continuous carrier phase is differentiable before physical quantization."""
import math
from dataclasses import dataclass
import torch
from torch import nn
Q=4
HARDWARE=48
GAMMA=1/math.sqrt(2)
VERSION='alpha-binary-cross-lattice-v2'
@dataclass(frozen=True)
class RawBits:
    data: bytes
    nbits: int
    def __post_init__(self):
        if self.nbits<0 or len(self.data)!=(self.nbits+7)//8:raise ValueError('invalid raw bit extent')
        if self.nbits%8 and self.data[-1]&((1<<(8-self.nbits%8))-1):raise ValueError('nonzero raw bit padding')
def physical_bit_length(nbits,m=2):
    return 2*((int(nbits)+2*m-1)//(2*m))
def physical_length(nbytes,m=2):
    return physical_bit_length(8*int(nbytes),m)
def source_pack(source,device=None,m=2):
    if not 1<=m<=4:raise ValueError('finite carrier group width m must be 1..4')
    if isinstance(source,RawBits):raw=source.data;meta={'format':'bits','nbits':source.nbits}
    elif isinstance(source,str):raw=source.encode('utf-8',errors='strict');meta={'format':'utf8'}
    elif isinstance(source,(bytes,bytearray)):raw=bytes(source);meta={'format':'bytes'}
    elif torch.is_tensor(source):
        t=source.detach().to('cpu').contiguous()
        if t.is_floating_point() and not torch.isfinite(t).all():raise ValueError('finite physical source required')
        if t.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64,torch.float16,torch.float32,torch.float64,torch.bool):raise ValueError('unsupported finite source dtype')
        raw=t.numpy().tobytes();meta={'format':'tensor','dtype':str(t.numpy().dtype),'shape':list(t.shape)}
    else:raise TypeError('supply a real text, bytes or finite sample tensor')
    meta.setdefault('nbits',8*len(raw))
    data=torch.tensor(list(raw),device=device,dtype=torch.long)
    bits=((data[:,None]>>torch.arange(7,-1,-1,device=device))&1).flatten()[:meta['nbits']]
    bits=torch.nn.functional.pad(bits,(0,physical_bit_length(meta['nbits'],m)*m-bits.numel()))
    z=(bits.reshape(-1,m)<<torch.arange(m-1,-1,-1,device=device)).sum(-1)
    return z,meta
def source_unpack(z,meta,m=2):
    q=1<<m
    if z.ndim!=1 or z.numel()%2 or bool(((z<0)|(z>=q)).any()):raise ValueError('incomplete/invalid physical source boundary')
    bits=((z[:,None]>>torch.arange(m-1,-1,-1,device=z.device))&1).flatten()
    nbits=int(meta.get('nbits',bits.numel()))
    if nbits<0 or (meta['format']!='bits' and nbits%8) or physical_bit_length(nbits,m)!=z.numel() or bool(bits[nbits:].any()):
        raise ValueError('invalid exact source extent or nonzero padding')
    data=(torch.nn.functional.pad(bits[:nbits],(0,(-nbits)%8)).reshape(-1,8)<<torch.arange(7,-1,-1,device=z.device)).sum(-1)
    raw=bytes(data.cpu().tolist())
    fmt=meta['format']
    if fmt=='bits':return RawBits(raw,nbits)
    if fmt=='utf8':return raw.decode('utf-8',errors='strict')
    if fmt=='bytes':return raw
    if fmt=='tensor':
        import numpy as np
        arr=np.frombuffer(raw,dtype=np.dtype(meta['dtype']))
        if arr.size!=math.prod(meta['shape']):raise ValueError('incorrect physical sample count')
        return torch.from_numpy(arr.copy().reshape(meta['shape']))
    raise ValueError('unknown physical format')
class PhysicalRelationCodec(nn.Module):
    def __init__(self,m=2,N=48):
        super().__init__()
        # Two identical shared local lifting laws on alternating physical
        # lattice colours. No per-symbol, per-task or per-position learnt ID.
        self.eta_d=nn.Parameter(torch.zeros(2,6),requires_grad=False)
        self.eta_cross=nn.Parameter(torch.zeros(2,4),requires_grad=False)
        self.eta_c=nn.Parameter(torch.zeros(4))
        self.eta_amplitude=nn.Parameter(torch.tensor(3.))
        if not 1<=m<=4 or not 2<=N<=65536:raise ValueError('invalid physical grouping')
        self.register_buffer('geometry',torch.tensor([m,N],dtype=torch.long))
        self.register_buffer('version_counter',torch.zeros((),dtype=torch.long))
    @property
    def m(self):return int(self.geometry[0])
    @property
    def N(self):return int(self.geometry[1])
    @property
    def q(self):return 1<<self.m
    def amplitude(self,like):
        # Hardware carrier scale, not normalization of the eye or brain field.
        return like.new_tensor(GAMMA)*(.25+.75*self.eta_amplitude.to(like).sigmoid())
    def _condition(self,z,indices,layer):
        n=z.numel()
        if not len(indices):return z.new_zeros((0,))
        # Frozen public order; only unchanged parity supplies the conditioner.
        def neighbor(offset):
            ix=indices+offset;ok=(ix>=0)&(ix<n)&((ix//self.N)==(indices//self.N))
            return torch.where(ok,z[ix.clamp(0,max(n-1,0))].to(self.eta_d)*2/(self.q-1)-1.,torch.zeros(len(ix),device=z.device,dtype=self.eta_d.dtype))
        l,r=neighbor(-1),neighbor(1);l3,r3=neighbor(-3),neighbor(3)
        phi=torch.stack((torch.ones_like(l),l,r,l*r,(l+r).tanh(),(l3+r3)*.5),-1)
        # Cross the full actual N-group support through an unchanged-parity
        # field reduction. Different group values can contribute differently
        # through the shared position moments; inverse uses the same field.
        other=torch.arange(layer,n,2,device=z.device)
        frame=other//self.N
        q0=self.q-1;n0=self.N-1
        u=2*z[other]-q0;f=2*(other%self.N)-n0
        nf=(n+self.N-1)//self.N
        features=torch.stack((u,u*f,u*f.square(),u.square()),-1)
        # Integer reductions are exact even under parallel GPU scheduling:
        # no floating summation order can flip an invertible rounding tie.
        sums=z.new_zeros(nf,4).index_add(0,frame,features)
        counts=z.new_zeros(nf).index_add(0,frame,torch.ones_like(u))
        denom=self.eta_d.new_tensor([q0,q0*n0,q0*n0*n0,q0*q0])
        cross=sums[indices//self.N].to(self.eta_d)/(counts[indices//self.N,None].clamp_min(1)*denom)
        return torch.round(phi@self.eta_d[layer]+cross@self.eta_cross[layer]).long()
    def lift(self,z,inverse=False):
        z=z.long().clone()
        if not len(z):return z
        layers=(1,0) if inverse else (0,1)
        for layer in layers:
            target=torch.arange(1-layer,len(z),2,device=z.device)
            shift=self._condition(z,target,layer)
            z[target]=(z[target]-shift if inverse else z[target]+shift).remainder(self.q)
        return z
    def angles(self,n,like):
        j=torch.arange(n,device=like.device,dtype=like.dtype);t=torch.log1p(j)
        p=torch.stack((torch.ones_like(j),t.sin(),t.cos(),(t*.37).sin()),-1)
        return p@self.eta_c.to(like)
    def carrier(self,z):
        if len(z)%2:raise ValueError('physical pair needs both components')
        v=(2*z.to(self.eta_c)/(self.q-1)-1).reshape(-1,2)
        angle=self.angles(len(v),v);c,s=angle.cos(),angle.sin()
        return self.amplitude(v)*torch.stack((c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]),-1)
    def encode(self,source):
        z,meta=source_pack(source,self.eta_c.device,self.m)
        return self.carrier(self.lift(z)),meta
    def decode(self,physical,length,meta):
        if length==0:return source_unpack(torch.empty(0,device=physical.device,dtype=torch.long),meta,self.m)
        if length<0 or length%2 or length>physical.numel():raise ValueError('incomplete physical pair')
        x=physical.flatten()[:length].reshape(-1,2)
        if not torch.isfinite(x).all() or bool((x.abs()>1+1e-6).any()):raise ValueError('invalid physical amplitude')
        angle=self.angles(len(x),x);c,s=angle.cos(),angle.sin()
        v=torch.stack((c*x[:,0]+s*x[:,1],-s*x[:,0]+c*x[:,1]),-1)/self.amplitude(x)
        raw=(v+1)*(self.q-1)/2;z=raw.round().long()
        if bool(((z<0)|(z>=self.q)).any()):raise ValueError('physical grid out of range')
        nearest=2*z.to(v)/(self.q-1)-1
        if bool(((v-nearest).norm(dim=-1)>=1/(self.q-1)).any()):raise ValueError('physical grid recovery margin exceeded')
        return source_unpack(self.lift(z.flatten(),inverse=True),meta,self.m)
    def pack_pairs(self,pairs):
        """One compact device layout for incoming and outgoing waveforms."""
        flat=pairs.reshape(-1)
        n=(len(flat)+HARDWARE-1)//HARDWARE
        data=torch.nn.functional.pad(flat,(0,n*HARDWARE-len(flat))).reshape(n,HARDWARE)
        valid=torch.arange(n*HARDWARE,device=flat.device).reshape(n,HARDWARE)<len(flat)
        return data,valid
    def field(self,sources,like):
        rows=[self.encode(s)[0].to(like) for s in sources]
        lengths=torch.tensor([len(x) for x in rows],device=like.device,dtype=torch.long)
        frames=max(1,(int(lengths.max())+HARDWARE//2-1)//(HARDWARE//2))
        values=like.new_zeros(len(rows),frames,HARDWARE)
        valid=torch.zeros_like(values,dtype=torch.bool)
        for k,row in enumerate(rows):
            packed,mask=self.pack_pairs(row)
            values[k,:len(packed)]=packed;valid[k,:len(packed)]=mask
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
            return '',ended,False,wave
        return data,ended,True,wave
