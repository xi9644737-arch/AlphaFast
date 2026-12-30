import torch
from alpha import local_reorganize
from compressed_relation import blocks, unpack, closed_compact

# Algebraic proof check only, not a model ability or speed benchmark.
X=torch.tensor([[[[.2,.1],[0.,.35],[.15,-.2]],[[.4,-.1],[.1,.2],[0.,.15]]]],dtype=torch.float64)
for steps in (0,1,2,4,8):
    Y=X
    for _ in range(steps): Y=local_reorganize(Y)
    Z,G,P=closed_compact(X,steps)
    assert (Y-Z).abs().max()<1e-12
    assert (blocks(Y)-unpack(G,X.shape[-1])).abs().max()<1e-12
print('Closed relation compressed-domain identities passed; no model benchmark.')
