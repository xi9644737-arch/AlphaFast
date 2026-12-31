"""One actual information-acquisition experiment after integrating brain gaze.
The environment reveals a location cue, then only the chosen observation.
Teacher target address and value are disclosed after the choice. Relative
physical coordinates, not model memory addresses. No future value is in cue.
"""
import argparse,json,random,time,hashlib
from pathlib import Path
import torch
from legacy_runtime import PRIVATE,load
from evidence_relation import migrate_coupled_eye_brain

SEED=480120362


def environment(seed,n,width):
    rng=random.Random(seed);out=[]
    for i in range(n):
        target=rng.randrange(width)
        vals=rng.sample(range(-9,15),width)
        out.append(dict(target=target,values=vals))
    return out


def pack(rows,basis):
    width=len(rows[0]['values']);device=basis.device;dtype=basis.dtype
    pos=torch.linspace(-1,1,width,device=device,dtype=dtype).expand(len(rows),-1)
    correct=torch.tensor([r['target'] for r in rows],device=device)
    coordinates=pos.gather(1,correct[:,None])
    cue=basis[:,0][None]+coordinates*basis[:,1][None]
    vals=torch.tensor([r['values'] for r in rows],device=device,dtype=dtype)
    packet=basis[:,2][None,None]+vals[...,None]/10*basis[:,3][None,None]
    truth=vals.gather(1,correct[:,None]).squeeze(1)
    return cue,packet,pos,correct,truth


def choose(model,state,rows,basis,sampling=False):
    cue,packet,pos,correct,truth=pack(rows,basis)
    h=state.expand(len(rows),-1)
    e=model.receive_eye(h,cue); b,_,_=model.couple_brain(e)
    nxt,choice,scores,center,mix,gate=model.select_observation(b,packet,pos,sample=sampling)
    prediction=model.predict_observation(nxt)@basis[:,3]*10
    old_center=model.gaze_distribution(e,pos)[1]
    # Actual teacher outcome becomes visible ONLY after initial choice.
    return prediction,truth,choice,correct,scores,center,old_center,mix,gate


@torch.no_grad()
def assess(model,state,rows,basis):
    p,t,c,g,_,center,old,mix,gate=choose(model,state,rows,basis)
    return dict(chosen=int((c==g).sum()),correct=int(((p-t).abs()<.5).sum()),n=len(rows),mae=float((p-t).abs().mean()),brain_center_change=float((center-old).abs().mean()),brain_mix=float(mix),average_transmission=float(gate.mean()),actual=[dict(**r,choice=int(cc),predicted=float(pp),truth=float(tt)) for r,cc,pp,tt in zip(rows,c,p,t)])


def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,h=load(a.parent,device=device);m,state=migrate_coupled_eye_brain(parent,h,coupling_rank=16,gaze=True)
    basis=torch.linalg.qr(torch.randn(48,4,generator=torch.Generator().manual_seed(SEED),dtype=torch.float64)).Q.to(device=device,dtype=state.dtype)
    train=environment(SEED,64,4)
    test4=environment(SEED+1,16,4);test6=environment(SEED+2,16,6)
    assert not any(x in train for x in test4)
    before=[assess(m,state,z,basis) for z in (test4,test6)];opt=torch.optim.Adam(m.parameters(),lr=3e-4);history=[];start=time.perf_counter()
    for epoch in range(2):
        for j in range(0,len(train),8):
            rows=train[j:j+8];opt.zero_grad(set_to_none=True)
            p,t,c,g,scores,center,old,mix,gate=choose(m,state,rows,basis,sampling=True)
            # Dense verified location correction + verified actual value. A
            # failed look is still a real observation, not a fake teacher read.
            location=torch.nn.functional.cross_entropy(scores,g)
            value=((p-t)/10).square().mean()
            loss=location+value+.02*gate.mean()
            loss.backward()
            if not torch.isfinite(loss) or any(q.grad is not None and not q.grad.isfinite().all() for q in m.parameters()):raise FloatingPointError('nonfinite feedback')
            opt.step();history.append(dict(epoch=epoch,location_loss=float(location.detach()),value_loss=float(value.detach()),chosen=int((c==g).sum()),actual=[dict(**r,choice=int(cc),predicted=float(pp),truth=float(tt)) for r,cc,pp,tt in zip(rows,c,p.detach(),t)]))
    if device=='cuda':torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    after=[assess(m,state,z,basis) for z in (test4,test6)]
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'result.json').write_text(json.dumps(dict(seed=SEED,independent_train=64,updates=len(history),seconds=elapsed,parent_sha=hashlib.sha256((a.parent/'model.pt').read_bytes()).hexdigest(),before=before,after=after,history=history),ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('eye_gaze_trial.py','evidence_relation.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    for b,z in zip(before,after):
        print({k:b[k] for k in ('chosen','correct','n','mae','brain_center_change','brain_mix')},'=>',{k:z[k] for k in ('chosen','correct','n','mae','brain_center_change','brain_mix')},flush=True)
    print('seconds',elapsed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--out',type=Path,required=True);main(p.parse_args())
