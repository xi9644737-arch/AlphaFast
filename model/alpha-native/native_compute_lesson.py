"""One native field: learn real future outcomes and the value of computing.
Long native calculations are eligible for shorter calculation training only
when they actually predict the externally simulated result correctly. No
latent matching, additional abstraction model, or future-answer input."""
import argparse,json,time,math
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import SEED,restore_course,lesson,run,assess,solve_ridge,teacher_readout_correction
from participant_intention_lesson import scene,assess as participant_assess

def motion(seed,n,dev,dt,heldout=False):
    import random
    r=random.Random(seed);pack=[];targets=[];records=[]
    for i in range(n):
        x,y=r.uniform(-.6,.6),r.uniform(-.6,.6)
        u,v=r.uniform(-.06,.06),r.uniform(-.06,.06)
        phi=r.uniform(-.32,.32);damp=r.uniform(.88,1.)
        t1=r.randint(2,3) if not heldout else r.randint(4,5)
        t2=r.randint(2,3) if not heldout else r.randint(4,5)
        # A=rotation/damping, B=drift. Training sees each and A then B;
        # the entire B then A combination and longer duration are withheld.
        A=(phi,0.,0.,damp,t1);B=(0.,u,v,1.,t2)
        if heldout:events=(B,A)
        elif i%3==0:events=(A,(0.,0.,0.,1.,t2))
        elif i%3==1:events=(B,(0.,0.,0.,1.,t1))
        else:events=(A,B)
        xx,yy=x,y
        for angle,dx,dy,attenuate,steps in events:
            cs,sn=math.cos(angle),math.sin(angle)
            for _ in range(steps):xx,yy=attenuate*(cs*xx-sn*yy)+dx,attenuate*(sn*xx+cs*yy)+dy
        row=[0.]*48;row[0:2]=[x,y]
        # The physical schedule is already observable; the subsequent
        # realized positions have not yet occurred and are not supplied.
        for j,event in enumerate(events):
            k=4+j*10;row[k:k+5]=[event[0],event[1],event[2],event[3],event[4]/6.]
        pack.append([row]);targets.append([xx,yy]);records.append(dict(initial=[x,y],schedule=events,actual=[xx,yy]))
    return torch.tensor(pack,device=dev,dtype=dt),torch.ones(n,device=dev,dtype=torch.long),torch.tensor(targets,device=dev,dtype=dt),records

def subset(data,a,b):return data[0][a:b],data[1][a:b],data[2][a:b],data[3][a:b]
def acquire(m,h,data):
    return m.adaptive_observe(h.expand(len(data[1]),*h.shape[1:]),data[0],data[1],budget=7)
def future(m,h):return m.world_intent_prediction(h)[0]
def trajectories(m,state):
    seq=state
    for _ in range(3):seq=m.think(seq,1.)
    short=m.think(state,3.)
    return future(m,state),future(m,seq),future(m,short),seq,short

def success(pred,y):return ((pred-y).abs()<.09).all(1)

@torch.no_grad()
def assess_motion(m,h,data):
    ep=acquire(m,h,data);p0,p3,pc,_,_=trajectories(m,ep['state']);y=data[2]
    thought=sum((row['mode']==1).long() for row in ep['actions']) if ep['actions'] else torch.zeros(len(y),device=h.device,dtype=torch.long)
    record=[dict(**d,autonomous=p.tolist(),long=q.tolist(),short=c.tolist(),thoughts=int(t),finished=bool(f)) for d,p,q,c,t,f in zip(data[3],p0,p3,pc,thought,ep['finished'])]
    return dict(n=len(y),autonomous=int((success(p0,y)&ep['finished']).sum()),long=int(success(p3,y).sum()),short=int(success(pc,y).sum()),long_only=int((success(p3,y)&~success(pc,y)).sum()),mae_autonomous=float((p0-y).abs().mean()),mae_long=float((p3-y).abs().mean()),mae_short=float((pc-y).abs().mean()),thoughts=int(thought.sum()),finished=int(ep['finished'].sum()),actual=record)

def main(a):
    torch.manual_seed(SEED+221);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    train=motion(SEED+222,32,h.device,h.dtype);test=motion(SEED+223,24,h.device,h.dtype,True)
    physical=lesson(SEED+224,32,(1,2,4),h.device,h.dtype);pnew=lesson(SEED+225,20,(1,2,4,5),h.device,h.dtype)
    cross=scene(SEED+226,5,h.device,h.dtype,scale_range=(.7,1.1))
    before=assess_motion(m,h,test);pb=assess(m,h,pnew);cb=participant_assess(m,h,cross);history=[];eligible=0
    for i in range(0,32,8):
        data=subset(train,i,i+8);actual=assess_motion(m,h,data);phys=tuple(t[i:i+8] for t in physical)
        ep=acquire(m,h,data);state=ep['state']
        # Compare actual consequences of all native paths after autonomous
        # acquisition; eligibility is verified before any imitation.
        with torch.no_grad():
            p0,p3,pc,long,short=trajectories(m,state);y=data[2]
            ok=success(p3,y)&~success(pc,y)
            eligible+=int(ok.sum())
        def objective():
            ep=acquire(m,h,data);p0,p3,pc,long,short=trajectories(m,ep['state']);y=data[2]
            # Direct independently observed outcome, not a long-path
            # prediction treated as an answer when it is actually wrong.
            primary=(p0-y).square().mean()+(p3-y).square().mean()
            compact=(pc[ok]-y[ok]).square().mean() if ok.any() else pc.sum()*0
            # Actual comparison determines whether another computation
            # is worthwhile. Learn existing mode and dwell coordinates.
            e0=(p0.detach()-y).square().sum(-1)
            e1=(pc.detach()-y).square().sum(-1)
            e3=(p3.detach()-y).square().sum(-1)
            stop=e0<=torch.minimum(e1,e3)
            # When zero computation meets physical tolerance no further
            # predicted improvement is required for this actual task.
            stop=stop|success(p0.detach(),y)
            coverage=torch.ones(len(y),device=h.device,dtype=h.dtype)
            meta=torch.stack((coverage,coverage/6,coverage*math.log(2)/8),1)
            raw=m.observation_action(torch.cat((m.observation_features(ep['state']),meta),1))
            mode_target=torch.where(stop,torch.full_like(stop,2,dtype=torch.long),torch.ones_like(stop,dtype=torch.long))
            mode=torch.nn.functional.cross_entropy(raw[:,:3],mode_target)
            short_better=(e1<=e3)&~stop
            dwell=torch.nn.functional.cross_entropy(raw[~stop,9:12],torch.where(short_better[~stop],torch.full_like(mode_target[~stop],2),torch.zeros_like(mode_target[~stop]))) if (~stop).any() else raw.sum()*0
            pe,pp,pt=run(m,h,phys,True)
            observation=(pp-pt).square().mean()-.25*torch.stack(pe['logp']).sum(0).mean()
            return primary+compact+.15*(mode+dwell)+observation
        d=opt.step(m,objective)
        # Fit the existing future readout from reached states and revealed
        # true world endpoints. A long trajectory is never a semantic slot.
        with torch.no_grad():
            prefix=subset(train,0,i+8);st=acquire(m,h,prefix)['state'];basep,lp,sp,long,short=trajectories(m,st);y=prefix[2]
            mask=success(lp,y)&~success(sp,y)
            states=torch.cat((st,long,short[mask]));truth=torch.cat((y,y,y[mask]))
            x=states[:,120:].flatten(1);x=torch.cat((x,torch.ones_like(x[:,:1])),1)
            old=torch.cat((m.tensor_world_intent[0].flatten(1).T,m.world_intent_bias[0][None]),0)
            sv=torch.linalg.svdvals(x.double());nz=sv[sv>sv[0]*1e-7];ridge=max(float(nz.square().median())*.05,1e-10)
            fit=solve_ridge(x,truth,old,ridge);m.tensor_world_intent[0].copy_(fit[:-1].T.reshape_as(m.tensor_world_intent[0]));m.world_intent_bias[0].copy_(fit[-1]);opt.moments.pop('tensor_world_intent',None);opt.moments.pop('world_intent_bias',None)
        d.update(actual=actual,eligible=int(ok.sum()));history.append(d);print('new lesson',i,'actual',actual['autonomous'],'long',actual['long'],'short',actual['short'],'eligible',int(ok.sum()),flush=True)
    teacher_readout_correction(m,h,physical)
    after=assess_motion(m,h,test);pa=assess(m,h,pnew);ca=participant_assess(m,h,cross)
    result=dict(stage='07g native internal time and compression',seed=SEED+221,independent_train=32,independent_new=24,successful_long_only_teaching=eligible,before=before,after=after,observation_before=pb,observation_after=pa,participant_before=cb,participant_after=ca,history=history,seconds=time.perf_counter()-start,passed=False)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ('native_compute_lesson.py','evidence_relation.py','developmental_curriculum.py','alpha.py','action_coordinate_correction.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'eligible',eligible,'observation',pb['complete'],pa['complete'],'participant',cb['final_success'],ca['final_success'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
