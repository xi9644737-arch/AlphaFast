import torch
from unicode_address import address,scalar,tail_blocks,compile_tail_blocks,tail_logmass_and_best,RADICES
torch.manual_seed(1);torch.set_num_threads(2)
direct=(65,0x68a8,0x516d,0x10ffff,0xd7ff,0xe000)
blocks=compile_tail_blocks(tail_blocks(direct))
g=[torch.randn(n,dtype=torch.double,requires_grad=True) for n in RADICES]
z,cp,v=tail_logmass_and_best(g,blocks)
x=torch.arange(1,0x110000)
mask=~((x>=0xd800)&(x<=0xdfff))
for d in direct:mask&=x!=d
x=x[mask]
u=g[0][x>>16]+g[1][(x>>12)&15]+g[2][(x>>8)&15]+g[3][(x>>4)&15]+g[4][x&15]
assert torch.allclose(z,u.logsumexp(0),atol=1e-12,rtol=0)
assert cp==int(x[u.argmax()]) and torch.allclose(v,u.max())
a=torch.autograd.grad(z,g);b=torch.autograd.grad(u.logsumexp(0),g)
assert all(torch.allclose(a0,b0,atol=1e-12,rtol=0) for a0,b0 in zip(a,b))
assert all(scalar(address(i))==i for i in direct)
assert sum(16**sum(p<0 for p in block.tolist()) for block in blocks)==len(x)
print('Exact mixed-radix legal tail probability, best codepoint and gradients verified against exhaustive address arithmetic.')