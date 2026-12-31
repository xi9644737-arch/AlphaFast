"""One closed-loop physical acquisition trial, with unseen location/value pairs.
No unobserved content is available to the decision controller. Outcomes are
revealed only after the acquired trajectory, for both learning and scoring.
"""
import argparse,copy,hashlib,json,time,importlib.util,sys
from pathlib import Path
import torch
from evidence_relation import migrate_multimode
from legacy_runtime import load,PRIVATE
from action_coordinate_correction import MultimodeGradientOptimizer

SEED=913480

def examples(seed,n,width,device,dtype):
    g=torch.Generator().manual_seed(seed)
    marker=torch.randint(width,(n,),generator=g)
    # The current observation must reveal which physical item matters.
    vals=torch.rand(n,width,generator=g)*1.6-.8
    raw=torch.zeros(n,width,48)
    raw[:,:,0]=vals
    raw[torch.arange(n),marker,1]=.8
    raw[:,:,2]=torch.linspace(-.4,.4,width)[None,:]
    actual=vals[torch.arange(n),marker]
    return raw.to(device=device,dtype=dtype),actual.to(device=device,dtype=dtype),marker.to(device)

def fixed(model,h,packet,lengths):
    n=packet.shape[1];positions=torch.linspace(-1,1,n,device=h.device,dtype=h.dtype).expand(h.shape[0],-1)
    available=torch.ones_like(positions,dtype=torch.bool)
    states=[]
    for _ in range(n):
        first=available.to(torch.int64).argmax(-1)
        h,choice,*_=model.select_observation(h,packet,positions,available,prior=positions.gather(1,first[:,None]))
        available=available.scatter(1,choice[:,None],False)
        states.append(h)
    return dict(state=h,trace=torch.stack(states,1),cost=h.new_full((h.shape[0],),n),visits=torch.ones_like(available,dtype=torch.long),finished=torch.ones_like(lengths,dtype=torch.bool),actions=[])

def rollout(model,state,data,adaptive,sample=False):
    packet,truth,marker=data;h=state.expand(len(truth),-1,-1,-1,-1)
    lengths=torch.full((len(truth),),packet.shape[1],device=h.device)
    episode=(model.adaptive_observe(h,packet,lengths,sample=sample,budget=packet.shape[1]*2+2) if adaptive else fixed(model,h,packet,lengths))
    p=model.predict_observation(episode['state'])[:,0]
    return episode,p,truth,marker

@torch.no_grad()
def assess(model,state,data,adaptive):
    e,p,y,marker=rollout(model,state,data,adaptive)
    v=e['visits'];a=e['actions']
    look=sum(int(x['look'].sum()) for x in a)
    return dict(n=len(y),mae=float((p-y).abs().mean()),sign_correct=int(((p>0)==(y>0)).sum()),
        target_seen=int((v.gather(1,marker[:,None])>0).sum()),physical_cost=float(e['cost'].mean()),finished=int(e['finished'].sum()),
        revisit=int((v>1).sum()),unread=int((v==0).sum()),look=look,
        range_counts=[sum(int((x['look']&(x['radius']==j)).sum()) for x in a) for j in (0,1,data[0].shape[1])],
        precision_counts=[sum(int((x['look']&(x['precision']==j)).sum()) for x in a) for j in range(3)],
        dwell_counts=[sum(int((x['look']&(x['dwell']==j)).sum()) for x in a) for j in (1,2,3)],
        think=sum(int((x['mode']==1).sum()) for x in a),
        actual=[dict(truth=float(t),prediction=float(q),target=int(m),visits=r.tolist()) for q,t,m,r in zip(p,y,marker,v)])
def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,s=load(a.parent,device=device);model,h=migrate_multimode(parent,s)
    if a.reference_source:
        spec=importlib.util.spec_from_file_location('alpha_previous_reference',a.reference_source)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
        torch.manual_seed(SEED);control,old_h=mod.migrate_multimode(parent,s)
    else:
        control=copy.deepcopy(model);old_h=h
    test=examples(SEED+1,20,6,device,h.dtype)
    train=examples(SEED+2,96,4,device,h.dtype)
    results={}
    for label,m,initial,adaptive in [('one_visit_reference',control,old_h,False),('adaptive',model,h,True)]:
        before=assess(m,initial,test,adaptive);optimizer=MultimodeGradientOptimizer(lr=.001);hist=[];start=time.perf_counter()
        for offset in range(0,96,8):
            data=tuple(x[offset:offset+8] for x in train)
            capture={}
            def loss():
                ep,p,y,marker=rollout(m,initial,data,adaptive,sample=adaptive)
                errors=(p-y).square()
                obj=errors.mean()
                if adaptive:
                    # The true physical outcome is disclosed AFTER the action
                    # trajectory. One common return credits all selected
                    # extents, precisions, durations, times and locations.
                    # Credit the contribution of each observation using the
                    # measured future outcome, not the quantity of input read.
                    predictions=torch.stack([m.predict_observation(z)[:,0] for z in ep['trace'].unbind(1)])
                    error=(predictions-y[None]).square()
                    first=(m.predict_observation(h.expand(len(y),-1,-1,-1,-1))[:,0]-y).square()
                    previous=torch.cat((first[None],error[:-1]),0)
                    costs=torch.stack([row['physical_cost'] for row in ep['actions']])
                    alive=torch.stack([row['alive'] for row in ep['actions']])
                    rewards=(previous.detach()-error.detach()-.025*costs)*alive
                    returns=rewards.flip(0).cumsum(0).flip(0)
                    advantage=returns-returns.mean(1,keepdim=True)
                    lp=torch.stack(ep['logp'])
                    ent=torch.stack([x['entropy'] for x in ep['actions']])
                    count=alive.sum().clamp_min(1)
                    # Learn prediction throughout the actual observed history,
                    # and learn when additional reading is worth its cost.
                    obj=obj+.3*(error*alive).sum()/count-.4*(advantage*lp).sum()/count-.004*ent.sum()/count
                    # Compare stopping now with the best subsequent measured
                    # consequence along this observed trajectory, net cost.
                    costs_cum=costs.cumsum(0)
                    best=[]
                    for j in range(len(error)):
                        future=error[j:].detach()+.025*(costs_cum[j:]-costs_cum[j]+costs[j])
                        best.append(future.min(0).values)
                    worth=(previous.detach()>torch.stack(best)+.01).to(p.dtype)
                    mode_logits=torch.stack([x['mode_logits'] for x in ep['actions']])
                    continue_logit=torch.logsumexp(mode_logits[:,:,:2],-1)-mode_logits[:,:,2]
                    # A stopped trajectory cannot establish the benefit of an
                    # unexecuted future observation, so don't teach from it.
                    known=alive&torch.stack([x['mode']!=2 for x in ep['actions']])
                    stop_loss=torch.nn.functional.binary_cross_entropy_with_logits(continue_logit,worth,reduction='none')
                    obj=obj+.15*(stop_loss*known).sum()/known.sum().clamp_min(1)
                capture.update(mse=float(errors.detach().mean()),physical=float(ep['cost'].mean()),selected=int((ep['visits'].gather(1,marker[:,None])>0).sum()))
                return obj
            info=optimizer.step(m,loss);info.update(capture);hist.append(info);print(label,offset,info,flush=True)
        if device=='cuda':torch.cuda.synchronize()
        after=assess(m,initial,test,adaptive)
        results[label]=dict(before=before,after=after,history=hist,seconds=time.perf_counter()-start)
        print(label,{k:v for k,v in before.items() if k!='actual'},'=>',{k:v for k,v in after.items() if k!='actual'},flush=True)
    # Verify freedom by driving the physical interface with chosen requests,
    # separately from learned-policy statistics.
    from evidence_relation import PhysicalObservationPacket
    raw=torch.tensor([[[.17,0.],[.63,0.],[-.31,0.]]],device=device,dtype=h.dtype)
    source=PhysicalObservationPacket(raw,torch.tensor([3],device=device))
    center=torch.tensor([1],device=device);one=torch.tensor([0],device=device);active=torch.tensor([True],device=device)
    coarse=source.acquire(center,torch.tensor([3],device=device),one,active)
    fine=source.acquire(center,one,torch.tensor([2],device=device),active)
    repeat=source.acquire(center,one,torch.tensor([2],device=device),active)
    torch.testing.assert_close(fine.mean,repeat.mean)
    torch.testing.assert_close(fine.mean,raw[:,1])
    altered=raw.clone();altered[:,0]+=99;altered[:,2]-=99
    torch.testing.assert_close(PhysicalObservationPacket(altered,torch.tensor([3],device=device)).acquire(center,one,torch.tensor([2],device=device),active).mean,fine.mean)
    # Force an early stop only in this structural verification, never to
    # claim an autonomously learned decision.
    with torch.no_grad():
        bias=model.observation_action.bias.clone()
        weight=model.observation_action.weight.clone()
        model.observation_action.weight.zero_();model.observation_action.bias[:3].copy_(h.new_tensor([-10.,-10.,10.]))
        stopped=model.adaptive_observe(h,test[0][:1],torch.tensor([6],device=device))
        assert stopped['finished'].all() and stopped['visits'].sum()==0
        model.observation_action.bias.copy_(bias);model.observation_action.weight.copy_(weight)
    angle0=h.new_zeros((1,1));angle90=angle0+torch.pi/2
    a0=source.acquire(center,one,one+2,active,angle0).mean
    a90=source.acquire(center,one,one+2,active,angle90).mean
    a360=source.acquire(center,one,one+2,active,angle0+2*torch.pi).mean
    torch.testing.assert_close(a0,a360,atol=1e-6,rtol=1e-5)
    assert (a0-a90).norm()>.3
    v=h.new_zeros(1,48);v[:,0]=1
    e1=model.receive_eye(h,v)[:,:120].norm();e2=model.receive_eye(h,10*v)[:,:120].norm()
    assert e2>e1
    from legacy_runtime import respond
    expression=respond(model,h,['盒子里面有红球吗？'],limit=3)
    results['interface_check']=dict(coarse=coarse.mean.tolist(),fine=fine.mean.tolist(),revisit_equal=True,unselected_independence=True,zero_read_stop=True,phase_0=a0.tolist(),phase_90=a90.tolist(),phase_360=a360.tolist(),eye_amplitude=[float(e1),float(e2)],actual_expression=expression)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'result.json').write_text(json.dumps(dict(seed=SEED,train=96,test=20,results=results,parent_sha=hashlib.sha256((a.parent/'model.pt').read_bytes()).hexdigest()),indent=2),encoding='utf8')
    for n in ('adaptive_observation_trial.py','evidence_relation.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--out',type=Path,required=True);p.add_argument('--reference-source',type=Path);main(p.parse_args())
