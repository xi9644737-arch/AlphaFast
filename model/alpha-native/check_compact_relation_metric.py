"""Small-event Gram inverse-root math check; no task scoring."""
import torch
from action_coordinate_correction import compact_inverse_root
def main():
    rng=torch.Generator().manual_seed(43)
    x=torch.randn(13,40,generator=rng,dtype=torch.float64)
    A=.1*torch.eye(40,dtype=x.dtype)+.9*40*x.T@x/x.square().sum()
    P=compact_inverse_root(x)(torch.eye(40,dtype=x.dtype))
    err=(P@A@P-torch.eye(40,dtype=x.dtype)).abs().max()
    assert err<1e-10,err
    g=torch.randn(17,40,generator=rng,dtype=x.dtype)
    assert (compact_inverse_root(g.T)(torch.eye(17,dtype=x.dtype))).shape==(17,17)
    print('physical compact metric inverse-root error',float(err))
if __name__=='__main__':main()
