import torch
from dense_feedback import joint_margin_step
# Verify the local coupled correction on a fixed differentiable system, not model ability.
p=torch.nn.Parameter(torch.tensor([.1,-.2,.3],dtype=torch.float64))
A=torch.tensor([[1.,2.,0.],[0.,1.,1.],[1.,0.,1.]],dtype=p.dtype)
r=joint_margin_step(lambda:A@p,[p])
assert r['accepted'] and r['new']<r['old']
print("Dense joint evidence correction passed.")
