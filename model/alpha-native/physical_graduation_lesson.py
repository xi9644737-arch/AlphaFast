"""Nonverbal graduation exercise: act on a world toward a desired future.
The native brain uses the same prediction/goal/action/response dynamics
without any character generation. Physical actuator affordances are given,
not their expected outcomes or the required action. It observes the real
external result with the SAME brain, and may intervene a second time.
"""
import argparse,itertools,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE
from developmental_curriculum import SEED,restore_course,lesson,run,assess,teacher_readout_correction,solve_ridge
from continuous_goal_lesson import paired,trace,acquire,make_packet

def controls(h):
    # Physical joystick displacements, not language events or target ids.
    bank=h.new_zeros((4,48));bank[:,20]=h.new_tensor([1,-1,0,0]);bank[:,22]=h.new_tensor([0,0,1,-1])
    return bank

def natural(data):return data[2]+data[3]

def framed(seed,pairs,device,dtype):
    data=list(paired(seed,pairs,device,dtype))
    frame=torch.tensor([1 if i%2==0 else -1 for i in range(pairs)],device=device).repeat_interleave(2)
    data[0][:,:,12]=frame.to(dtype)[:,None]
    return (*data,frame)

def execute_external(actions,frame):
    # Virtual actuator reacts to actual commanded motion under a measured
    # physical orientation. This rule is OUTSIDE the model.
    dx=dy=0.
    for action in actions:
        sx,sy=((1.,0.),(-1.,0.),(0.,1.),(0.,-1.))[action]
        dx+=.45*sx*int(frame);dy+=.45*sy
    return (dx,dy)

def outcome(data,plans):
    base=natural(data);target=data[4];records=[]
    for i,plan in enumerate(plans):
        delta=execute_external(plan['actions'],data[5][i])
        final=base[i]+base.new_tensor(delta);success=bool((final-target[i]).abs().max()<1e-5)
        needed=bool((target[i]-base[i]).abs().max()>.2)
        records.append(dict(natural=base[i].tolist(),goal=target[i].tolist(),actual=plan,frame=int(data[5][i]),actual_effect=delta,actual_final=final.tolist(),success=success,needed=needed,intervened=bool(plan['actions'])))
    return records

def feedback_data(data,records):
    final=data[2].new_tensor([r['actual_final'] for r in records])
    response=data[2].new_tensor([float(r['intervened']) for r in records])
    d=make_packet(final,torch.zeros_like(final),data[4],response)
    d[0][:,:,12]=data[5].to(final.dtype)[:,None]
    return (*d,data[5])

@torch.no_grad()
def actual_attempt(m,h,data):
    bank=controls(h);e=acquire(m,h.expand(len(data[1]),*h.shape[1:]),data)
    plan=m.plan_physical_actions(e['state'],bank,horizon=2)
    # No forced action when acquisition did not finish.
    for i,ready in enumerate(e['finished']):
        if not bool(ready):plan[i].update(actions=[],intervened=False,thoughts=0)
    executed=torch.cat([m.execute_physical_plan(e['state'][i:i+1],bank,p) for i,p in enumerate(plan)])
    first=outcome(data,plan);response=feedback_data(data,first)
    e2=acquire(m,executed,response);plan2=m.plan_physical_actions(e2['state'],bank,horizon=2)
    for i,ready in enumerate(e2['finished']):
        if not bool(ready):plan2[i].update(actions=[],intervened=False,thoughts=0)
    second=outcome(response,plan2)
    return dict(first=first,second=second,trace_first=trace(e),trace_second=trace(e2),feedback_brain_change=float((e2['state'][:,120:]-executed[:,120:]).norm()))

def attained(m,h,data,attempt):
    bank=controls(h);e=acquire(m,h.expand(len(data[1]),*h.shape[1:]),data,attempt['trace_first'])
    executed=torch.cat([m.execute_physical_plan(e['state'][i:i+1],bank,r['actual']) for i,r in enumerate(attempt['first'])])
    response=feedback_data(data,attempt['first'])
    second=acquire(m,executed,response,attempt['trace_second'])
    return e['state'],second['state'],response

@torch.no_grad()
def assessment(m,h,data):
    a=actual_attempt(m,h,data);f=a['first'];s=a['second']
    need=[i for i,r in enumerate(f) if r['needed']];none=[i for i,r in enumerate(f) if not r['needed']]
    return dict(n=len(f),first_success=sum(r['success'] for r in f),final_success=sum(r['success'] for r in s),
      needed=len(need),needed_final=sum(s[i]['success'] for i in need),unnecessary=len(none),correctly_no_intervention=sum(not f[i]['intervened'] and not s[i]['intervened'] and s[i]['success'] for i in none),
      repaired=sum(not r['success'] and q['success'] for r,q in zip(f,s)),paired_both=sum(s[i]['success'] and s[i+1]['success'] for i in range(0,len(s),2)),
      actual=f,second=s,trace_first=a['trace_first'],trace_second=a['trace_second'],feedback_brain_change=a['feedback_brain_change'])

def replay(m,state,data):
    bank=controls(state);base=natural(data);target=data[4]
    roots=[];afters=[];effects=[];responses=[];indices=[]
    B=len(state)
    # The virtual environment actually executes all these affordable paths;
    # every alternative is a resettable real simulator outcome, not
    # additional independent observed initial scenes.
    for length in range(3):
        paths=list(itertools.product(range(len(bank)),repeat=length))
        n=len(paths)
        for thoughts in range(2):
            root=state if thoughts==0 else m.think(state)
            rr=root[:,None].expand(B,n,*state.shape[1:]).reshape(B*n,*state.shape[1:])
            if length:
                ids=torch.tensor(paths,device=state.device,dtype=torch.long)
                actions=bank[ids][None].expand(B,n,-1,-1).reshape(B*n,length,bank.shape[1])
                after=m.prospective_action_state(rr,actions)
            else:after=rr
            effect=state.new_tensor([execute_external(p,frame) for frame in data[5].tolist() for p in paths])
            ix=torch.arange(B,device=state.device).repeat_interleave(n)
            success=((base.index_select(0,ix)+effect-target.index_select(0,ix)).abs().amax(1)<1e-5)
            response=state.new_zeros((B*n,2));response[:,0]=float(length>0);response[:,1]=success
            roots.append(rr);afters.append(after);effects.append(effect);responses.append(response);indices.append(ix)
    return torch.cat(roots),torch.cat(afters),torch.cat(effects),torch.cat(responses),torch.cat(indices)

def objective(m,state,data):
    b=natural(data);g=data[4];world,goal=m.world_intent_prediction(state)
    root,after,actual,response,index=replay(m,state,data)
    effect=m.predict_actual_action_outcome(after,root)
    pred=world.index_select(0,index)+effect;truth=b.index_select(0,index)+actual
    logits=torch.einsum('bixyz,kixyz->bk',after[:,120:],m.tensor_expression_effect)+m.expression_effect_bias
    w=(world-b).square().mean();q=(goal-g).square().mean();r=(effect-actual).square().mean();f=(pred-truth).square().mean()
    c=F.binary_cross_entropy_with_logits(logits,response)
    return w+q+r+f+.2*c,dict(natural=float(w.detach()),goal=float(q.detach()),actual_effect=float(r.detach()),actual_future=float(f.detach()),response=float(c.detach()))

@torch.no_grad()
def finite(m,state,data):
    root,after,actual,response,index=replay(m,state,data)
    def phi(t):return torch.cat((t,torch.ones_like(t[:,:1])),1)
    a=phi(state[:,120:].flatten(1));b=phi((after[:,120:]-root[:,120:]).flatten(1));c=phi(after[:,120:].flatten(1))
    report=[]
    for i,(x,y) in enumerate(((a,natural(data)),(a,torch.atanh(data[4].clamp(-.97,.97))),(b,2*torch.atanh((actual/2).clamp(-.97,.97))))):
        old=torch.cat((m.tensor_world_intent[i].flatten(1).T,m.world_intent_bias[i][None]),0)
        sv=torch.linalg.svdvals(x.double());live=sv[sv>sv[0]*1e-7];ridge=max(float(live.square().median())*.05,1e-5)
        fitted=solve_ridge(x,y,old,ridge)
        m.tensor_world_intent[i].copy_(fitted[:-1].T.reshape_as(m.tensor_world_intent[i]));m.world_intent_bias[i].copy_(fitted[-1])
        report.append(dict(role=i,rank=len(live),ridge=ridge))
    old=torch.cat((m.tensor_expression_effect.flatten(1).T,m.expression_effect_bias[None]),0)
    fitted=solve_ridge(c,response*4-2,old,.002)
    m.tensor_expression_effect.copy_(fitted[:-1].T.reshape_as(m.tensor_expression_effect));m.expression_effect_bias.copy_(fitted[-1])
    return report,len(actual)

def main(a):
    torch.manual_seed(SEED+141);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    train=framed(SEED+142,12,dev,dt);test=framed(SEED+143,10,dev,dt)
    physical=lesson(SEED+144,24,(1,2,4),dev,dt);physical_new=lesson(SEED+145,20,(1,2,4,5),dev,dt)
    before=assessment(m,h,test);history=[]
    for i in range(0,24,4):
        data=tuple(x[i:i+4] for x in train);phys=tuple(x[i:i+4] for x in physical);attempt=actual_attempt(m,h,data);capture={}
        def loss():
            s1,s2,response=attained(m,h,data,attempt);a1,d1=objective(m,s1,data);a2,d2=objective(m,s2,response)
            pe,p,t=run(m,h,phys,True);pl=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(first=d1,feedback=d2,physical=float(pl.detach()))
            return a1+a2+pl+.25*ob
        d=opt.step(m,loss);d.update(capture);d['actual']=attempt;history.append(d);print('physical goal',i,'first',sum(r['success'] for r in attempt['first']),'second',sum(r['success'] for r in attempt['second']),flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        states=[];datasets=[]
        for i,step in enumerate(history):
            data=tuple(x[i*4:i*4+4] for x in train);s1,s2,feedback=attained(m,h,data,step['actual'])
            states.extend((s1,s2));datasets.extend((data,feedback))
        state=torch.cat(states);data=tuple(torch.cat([d[j] for d in datasets],0) for j in range(6))
        corrections,replays=finite(m,state,data)
        for k in list(opt.moments):
            if k in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or k.startswith(('observation_action.','future_readout.')):opt.moments.pop(k)
    after=assessment(m,h,test);physical_after=assess(m,h,physical_new)
    result=dict(stage='06c nonverbal graduation trial',seed=SEED+141,prior_course=a.resume.name,independent_pairs_teaching=12,independent_pairs_test=10,nonverbal=True,actual_replays=replays,before=before,after=after,observation_retained=physical_after,corrections=corrections,records=history,seconds=time.perf_counter()-start,graduation_candidate_pass=after['final_success']>=18 and after['needed_final']>=.9*after['needed'] and after['correctly_no_intervention']>=.9*after['unnecessary'] and physical_after['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('physical_graduation_lesson.py','continuous_goal_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k not in ('actual','second','trace_first','trace_second')},'after',{k:v for k,v in after.items() if k not in ('actual','second','trace_first','trace_second')},'observation',physical_after['complete'],'passed',result['graduation_candidate_pass'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
