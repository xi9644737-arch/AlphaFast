"""Reversible raw observations in the native 48-dimensional action entrance.

Only content is encoded here. Real framing/shape/time metadata must use an explicit
agreed serialization. The codec itself contains no modality or semantic assumptions.
"""
import torch

def group_widths(bits):
    if bits==96:return (2,)*48
    if bits==128:return (2,)*16+(3,)*32
    raise ValueError('only 96 and 128-bit experimental layouts')

def pack_raw(data,bits=96):
    widths=group_widths(bits);size=bits//8;out=[]
    for i in range(0,len(data),size):
        block=data[i:i+size];n=len(block)*8
        val=int.from_bytes(block.ljust(size,b'\0'),'big')
        off=0;v=[]
        for w in widths:
            d=(val>>(bits-off-w))&((1<<w)-1)
            v.append((2*d+1-(1<<w))/((1<<w)-1) if off<n else 0.)
            off+=w
        out.append(v)
    return out

def unpack_raw(blocks,bits=96,tolerance=1e-5):
    widths=group_widths(bits);out=bytearray();size=bits//8
    for ix,row in enumerate(blocks):
        if len(row)!=48:raise ValueError('wrong dimension')
        val=0;active=0;ended=False
        for v,w in zip(row,widths):
            v=float(v);q=1<<w
            if abs(v)<=tolerance:ended=True;d=0
            else:
                if ended:raise ValueError('nonzero after padding')
                d=round((v*(q-1)+q-1)/2)
                if not 0<=d<q or abs(v-(2*d+1-q)/(q-1))>tolerance:raise ValueError('off-grid')
                active+=1
            val=(val<<w)|d
        lengths=[n for n in range(1,size+1) if sum(sum(widths[:j])<8*n for j in range(48))==active]
        if len(lengths)!=1:raise ValueError('ambiguous final length')
        n=lengths[0]
        if (ix<len(blocks)-1 and n!=size) or val&((1<<(bits-8*n))-1):
            raise ValueError('invalid padding')
        out.extend(val.to_bytes(size,'big')[:n])
    return bytes(out)

def walsh48(x):
    """Three normalized 16-point Walsh transforms; self-inverse."""
    if x.shape[-1]!=48:raise ValueError('wrong action dimension')
    z=x.reshape(*x.shape[:-1],3,16)
    h=1
    while h<16:
        q=z.reshape(*z.shape[:-1],16//(2*h),2,h)
        a,b=q.unbind(-2)
        z=torch.stack((a+b,a-b),-2).reshape_as(z)
        h*=2
    return (z*.25).reshape_as(x)

def pack_batch(payloads,device,bits=96,dtype=torch.float32,mix=True):
    rows=[torch.tensor(pack_raw(p,bits),device=device,dtype=dtype).reshape(-1,48) for p in payloads]
    lengths=torch.tensor([len(x) for x in rows],device=device)
    o=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True)
    return (walsh48(o) if mix else o),lengths

def bit_variation(blocks):
    """Exact fixed-bit/variable-bit summary for nonempty equal-length integer blocks.
    Do not use this alone to omit recurrent transitions; temporal order matters.
    """
    if not blocks:raise ValueError('empty block collection')
    a=blocks[0];o=a
    for b in blocks[1:]:a&=b;o|=b
    return a,a^o

def variable_plane_encode(blocks,width):
    """Lossless data body for equal-width nonnegative integers.
    Actual serialized headers (width, count, layout) must be supplied by the caller.
    """
    if width<=0 or not blocks or any(b<0 or b.bit_length()>width for b in blocks):
        raise ValueError('invalid blocks')
    fixed,mask=bit_variation(blocks)
    varying=[i for i in range(width) if (mask>>i)&1]
    stable=[i for i in range(width) if not (mask>>i)&1]
    def gather(b,positions):return sum(((b>>x)&1)<<j for j,x in enumerate(positions))
    return mask,gather(fixed,stable),tuple(gather(b,varying) for b in blocks)

def variable_plane_decode(width,mask,fixed,variation):
    if width<=0 or mask<0 or mask.bit_length()>width:raise ValueError('invalid mask')
    varying=[i for i in range(width) if (mask>>i)&1]
    stable=[i for i in range(width) if not (mask>>i)&1]
    if fixed<0 or fixed.bit_length()>len(stable):raise ValueError('invalid fixed bits')
    def scatter(b,positions):return sum(((b>>j)&1)<<x for j,x in enumerate(positions))
    base=scatter(fixed,stable);out=[]
    for v in variation:
        if v<0 or v.bit_length()>len(varying):raise ValueError('invalid variation')
        out.append(base|scatter(v,varying))
    return out

def category_directions96(model,packed):
    """Use the existing 192-category visual effective relation for 48 four-state groups.
    No new parameters; padding contributes zero. This shares the effective matrix,
    but changes to its rows may alter prior visual behavior.
    """
    if packed.shape[-1]!=48:raise ValueError('expected 96-bit unrotated groups')
    if model.sensor.in_features!=192:raise ValueError('requires 192 existing category positions')
    valid=packed!=0
    idx=((packed*3+3)/2).round().long().clamp(0,3)
    idx=idx+4*torch.arange(48,device=packed.device)
    V=model.sensor.weight.T@model.rec.weight.T+model.visual_residual
    return (V[idx]*valid.unsqueeze(-1)).sum(-2)/(48**.5)
