"""One-time read-only historical PyTorch numerical reference for Rust port.
Not an inference or training entry. No parameter/optimizer updates.
"""
from pathlib import Path
import argparse,json,sys,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'model'/'alpha-native'))
from developmental_curriculum import restore_course
from native_runtime import PRIVATE
from types import SimpleNamespace
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--previous',type=Path,required=True)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    z=a.parse_args()
    torch.set_num_threads(1);torch.manual_seed(2801)
    model,h,_=restore_course(SimpleNamespace(parent=PRIVATE/'conditional_01',resume=z.previous))
    model.load_state_dict(torch.load(z.source/'curriculum_state.pt',map_location=h.device,weights_only=True),strict=True)
    h=torch.load(z.source/'curriculum_initial.pt',map_location=h.device,weights_only=True)
    model=model.to(device='cpu',dtype=torch.float64);h=h.to(device='cpu',dtype=torch.float64)
    # Real physical projection from an offered finite source. This is a
    # conditional mechanism comparison, not an autonomous reading exam.
    source=model.physical_source_packet(['关系'],h)
    center=torch.tensor([1]);radius=torch.tensor([1]);precision=torch.tensor([2])
    acquired=source.acquire(center,radius,precision,torch.tensor([True]),torch.full((1,24),.41,dtype=torch.float64))
    message=acquired.mean.detach().clone().requires_grad_(True)
    result=model.couple_brain(h,internal=True,endogenous=message,time_scale=.17)[0]
    basis=torch.arange(h.numel(),dtype=torch.float64).reshape_as(h).sin()
    objective=(basis*result).sum()
    dm,dt=torch.autograd.grad(objective,(message,model.tensor_target))
    think=model.think(h,.17)
    out=dict(source='physical real fixture',dtype='f64',duration=.17,message=message.detach().reshape(-1).tolist(),actual_field=result.detach().reshape(-1).tolist(),objective=float(objective.detach()),message_gradient=dm.reshape(-1).tolist(),target_gradient=dt.reshape(-1).tolist(),think_field=think.detach().reshape(-1).tolist())
    z.output.parent.mkdir(parents=True,exist_ok=True);z.output.write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
