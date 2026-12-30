"""One 480-position tensor lift experiment. Shared scalar alpha acts unchanged
on tensor fibers. The symmetric lift is an exact direct-product embedding.
No added interaction or parameter; no new language/eye/brain functional slot.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time
import torch
from native_runtime import PRIVATE,load
from evidence_relation import migrate_coupled_eye_brain
from coupling_small_sample import GROUPS,true_group_loss
from eye_brain_trial import actual

SEED=480222


def choices():
    return [dict(input=q,correct=y) for q,y in [
        ('小吴在右边，小陆在左边。小吴在哪边？','右边'),
        ('木球在右边，石球在左边。左边是什么？','石球'),
        ('紫球在右边，灰球在左边。将紫球放到左边。灰球在哪边？','左边'),
        ('箱子里面只有橘子。有梨吗？','没有'),
        ('原先有一个杯子，放入一个杯子。现在有几个杯子？','两个'),
        ('小张有一支笔，小陈有一本书。小张把笔给小陈。笔现在是谁的？','小陈'),
        ('8比15小吗？','是'),('十加五等于多少？','十五')]]


@torch.no_grad()
def algebra(m,h):
    v=m.tensorize(h);o=m.direction(torch.tensor([[65]],device=h.device))[0,0][None]
    before=m.read(v);scalar=m.read(h)
    a=m.advance(h,o);b=m.advance(v,o)
    expect=m.tensorize(a)
    diff=(b-expect).abs().max().item();read_diff=(m.read(b)-m.read(a)).abs().max().item()
    assert diff<2e-4 and read_diff<5e-3
    return dict(shape=list(v.shape),state_scalars=v.numel(),exact_lift_state_max=diff,exact_lift_read_max=read_diff,initial_read_max=(before-scalar).abs().max().item())


def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,h=load(a.parent,device=device);m,h=migrate_coupled_eye_brain(parent,h,coupling_rank=16)
    raw=json.loads(a.teacher.read_text(encoding='utf8'));test=choices()
    assert not set(x['input'] for x in test)&set(x['input'] for x in raw)
    result=dict(seed=SEED,parent_sha=hashlib.sha256((a.parent/'model.pt').read_bytes()).hexdigest(),algebra=algebra(m,h),systems={})
    for tensor in (False,True):
        model=copy.deepcopy(m);state=model.tensorize(h,perturb=.001,seed=SEED) if tensor else h
        opt=torch.optim.Adam(model.parameters(),lr=3e-4);before=actual(model,state,test,limit=20);records=[];start=time.perf_counter()
        for group in GROUPS:
            rows=[raw[i] for i in group];observed=actual(model,state,rows,limit=16)
            opt.zero_grad(set_to_none=True);loss,detail=true_group_loss(model,state,rows,True);loss.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):raise FloatingPointError('nonfinite gradient')
            opt.step();records.append(dict(observed=observed,**detail))
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;after=actual(model,state,test,limit=20)
        result['systems']['tensor' if tensor else 'scalar']=dict(parameters=sum(p.numel() for p in model.parameters()),state_shape=list(state.shape),seconds=elapsed,before=before,after=after,records=records)
        print('tensor',tensor,[(x['answer'],x['stopped']) for x in after],'seconds',elapsed,flush=True)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('tensor_lift_trial.py','coupling_small_sample.py','evidence_relation.py','native_runtime.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    print('saved',a.out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
