"""Combinatorial Unicode addresses, no learned semantic identity or network branch.

Exact prefix-block normalization excludes arbitrary direct characters and surrogate
addresses. Complexity depends on the number of prefix blocks, not just 81 categories.
"""
import torch

RADICES=(17,16,16,16,16)

def address(cp):
    if not 0<cp<=0x10ffff or 0xd800<=cp<=0xdfff:raise ValueError('invalid non-NUL Unicode scalar')
    return (cp>>16,(cp>>12)&15,(cp>>8)&15,(cp>>4)&15,cp&15)

def scalar(digits):
    if len(digits)!=5 or any(not 0<=d<r for d,r in zip(digits,RADICES)):
        raise ValueError('invalid address')
    cp=0
    for d,r in zip(digits,RADICES):cp=cp*r+d
    address(cp)
    return cp

def tail_blocks(direct):
    """Disjoint radix prefix blocks spanning legal non-direct code points."""
    ex=sorted(set([0,*[ord(c) if isinstance(c,str) else c for c in direct]]))
    ranges=[]
    for lo,hi in ((1,0xd7ff),(0xe000,0x10ffff)):
        pos=lo
        for e in ex:
            if e<pos:continue
            if e>hi:break
            if e>pos:ranges.append((pos,e-1))
            pos=e+1
        if pos<=hi:ranges.append((pos,hi))
    # Every block is represented by fixed prefix and all its free suffix addresses.
    blocks=[]
    for lo,hi in ranges:
        while lo<=hi:
            power=0
            for k in range(1,5):
                size=16**k
                if lo%size or lo+size-1>hi:break
                power=k
            size=16**power
            blocks.append(address(lo)[:5-power])
            lo+=size
    return tuple(blocks)


def compile_tail_blocks(blocks,device=None):
    return torch.tensor([list(p)+[-1]*(5-len(p)) for p in blocks],dtype=torch.long,device=device)

def tail_logmass_and_best(groups,blocks):
    """Exact differentiable tail log-partition and best scalar for one score vector.
    Compiled prefix masks can be reused; remaining work depends on prefix blocks.
    """
    if tuple(len(g) for g in groups)!=RADICES:raise ValueError('wrong mixed-radix scores')
    P=blocks if torch.is_tensor(blocks) else compile_tail_blocks(blocks,groups[0].device)
    if not len(P):raise ValueError('empty tail')
    P=P.to(groups[0].device)
    pad=torch.stack([torch.nn.functional.pad(g,(0,17-len(g)),value=-torch.inf) for g in groups])
    mx,mi=pad.max(1);ls=torch.logsumexp(pad,1)
    fixed=pad[torch.arange(5,device=P.device)[None,:],P.clamp_min(0)]
    mask=P>=0
    logmass=torch.where(mask,fixed,ls[None,:]).sum(1)
    best=torch.where(mask,fixed,mx[None,:]).sum(1)
    i=int(best.argmax())
    digits=torch.where(mask[i],P[i],mi)
    return torch.logsumexp(logmass,0),scalar(digits.tolist()),best[i]
