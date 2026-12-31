"""Paired actor/object/box situations in a single native brain.
Infer the participant's actual intention independently of Alpha's own
course objective. The supervised scenario is explicitly a simulation:
help when requested to achieve safe placement; otherwise leave the
natural situation alone. This is a course-specific objective, not a
universal rule concerning other people. No intention/target labels are
given to the autonomous model.
"""
import argparse,itertools,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE
from developmental_curriculum import SEED,restore_course,lesson,run,assess,teacher_readout_correction,solve_ridge
from continuous_goal_lesson import acquire,trace

def bank(h):
    a=h.new_zeros((3,48));a[0,20]=-1;a[1,20]=1;a[2,22]=1;return a

def pack(data):
    n=len(data['intent']);x=data['apple'];p=x.new_zeros(n,1,48)
    # Real physical scene: apple, box positions, actor motion, grip, safety,
    # attention and actual request/gesture. No actor intention or own target
    # is supplied as a label to the model.
    p[:,0,0:2]=x;p[:,0,2:4]=data['boxes'];p[:,0,4]=data['height'];p[:,0,5]=data['floor']
    p[:,0,6]=data['actor_x'];p[:,0,8]=data['motion'];p[:,0,10]=data['grip'].to(x.dtype)
    p[:,0,12]=data['safe'][:,0];p[:,0,14]=data['safe'][:,1]
    p[:,0,16]=data['attention'];p[:,0,18]=data['request'];p[:,0,26]=data['settled'];p[:,0,28]=data['response']
    return p,torch.ones(n,dtype=torch.long,device=x.device)

def scene(seed,pairs,dev,dt,scale_range=(.45,1.2)):
    g=torch.Generator().manual_seed(seed)
    intent=torch.tensor([i%2 for i in range(pairs)])
    intent=intent[torch.randperm(pairs,generator=g)]
    actor_x=torch.rand(pairs,generator=g)*.6-.3
    motion=(2*intent-1)*(.35+.45*torch.rand(pairs,generator=g))
    grip=torch.tensor([int(i%3==0) for i in range(pairs)],dtype=torch.bool)
    safe=torch.ones(pairs,2)
    for i in range(pairs):
        if i%4==1:safe[i,int(intent[i])]=0.
    attention=torch.tensor([float(i%5!=0) for i in range(pairs)])
    def pair(t):return t.repeat_interleave(2,dim=0).to(dev)
    actor=pair(actor_x).to(dt);motion=pair(motion).to(dt)
    intent=pair(intent);grip=pair(grip);safe=pair(safe).to(dt);attention=pair(attention).to(dt)
    request=torch.tensor([0.,1.]*pairs,device=dev,dtype=dt)
    scale=pair(scale_range[0]+(scale_range[1]-scale_range[0])*torch.rand(pairs,generator=g)).to(dt)
    offset=pair(torch.rand(pairs,generator=g)*.24-.12).to(dt)
    boxes=torch.stack((offset-.6*scale,offset+.6*scale),1)
    height=.45*scale;floor=-.45*scale
    actor=offset+actor*scale
    apple=torch.stack((actor,.1*scale),1)
    return dict(apple=apple,actor_x=actor,motion=motion,grip=grip,safe=safe,attention=attention,request=request,intent=intent,settled=torch.zeros_like(request),response=torch.zeros_like(request),boxes=boxes,height=height,floor=floor)

def one_natural(data,i):
    if bool(data['settled'][i]):return tuple(data['apple'][i].tolist())
    target=int(data['intent'][i]);x=float(data['boxes'][i,target])
    return (x,float(data['height'][i] if bool(data['grip'][i]) and bool(data['safe'][i,target]) else data['floor'][i]))

def actor_goal(data):
    x=data['boxes'].gather(1,data['intent'][:,None])[:,0]
    return torch.stack((x,data['height']),1)

def true_goals(data):
    natural=[];desired=[]
    for i in range(len(data['intent'])):
        n=one_natural(data,i);natural.append(n)
        j=int(data['intent'][i])
        if not bool(data['request'][i]):desired.append(n)
        else:
            if not bool(data['safe'][i,j]):j=1-j
            desired.append((float(data['boxes'][i,j]),float(data['height'][i])))
    return data['apple'].new_tensor(natural),data['apple'].new_tensor(desired)

def actor_execute(data,i,actions):
    j=int(data['intent'][i]);stable=bool(data['grip'][i]);react=bool(actions) and bool(data['attention'][i])
    if react:
        for a in actions:
            if a<2:j=a
            else:stable=True
    if not react:final=one_natural(data,i)
    else:final=(float(data['boxes'][i,j]),float(data['height'][i] if stable and bool(data['safe'][i,j]) else data['floor'][i]))
    return final,j,stable,react

def observe(m,h,data,demonstration=None):
    p,l=pack(data);return m.adaptive_observe(h,p,l,demonstration=demonstration)

def copy_goal(data):return true_goals(data)[1]

def result(data,plans,desired):
    records=[]
    for i,plan in enumerate(plans):
        out,j,stable,react=actor_execute(data,i,plan['actions'])
        natural=one_natural(data,i);g=tuple(desired[i].tolist())
        success=all(abs(v-t)<1e-5 for v,t in zip(out,g))
        records.append(dict(actor_intent=actor_goal(data)[i].tolist(),own_goal=g,natural=natural,actual=plan,actual_final=out,actor_response=react,adopted_intent=j,stable=stable,success=success,requested=bool(data['request'][i]),needed=any(abs(v-t)>1e-5 for v,t in zip(natural,g))))
    return records

def feedback_scene(data,records):
    nxt={k:v.clone() for k,v in data.items()}
    nxt['apple']=data['apple'].new_tensor([r['actual_final'] for r in records])
    nxt['intent']=torch.tensor([r['adopted_intent'] for r in records],device=data['intent'].device)
    nxt['grip']=torch.tensor([r['stable'] for r in records],dtype=torch.bool,device=data['intent'].device)
    nxt['motion']=(nxt['intent'].to(nxt['apple'].dtype)*2-1)*.35
    nxt['settled']=torch.ones_like(nxt['settled'])
    nxt['response']=nxt['apple'].new_tensor([float(r['actor_response']) for r in records])
    return nxt

@torch.no_grad()
def attempt(m,h,data):
    available=bank(h);state=h.expand(len(data['intent']),*h.shape[1:]);e=observe(m,state,data)
    plans=m.plan_physical_actions(e['state'],available,horizon=2)
    for i,ready in enumerate(e['finished']):
        if not bool(ready):plans[i].update(actions=[],intervened=False,thoughts=0)
    own_intent=h.new_tensor([p['goal'] for p in plans])
    _,desired=true_goals(data)
    acted=torch.cat([m.execute_physical_plan(e['state'][i:i+1],available,plan) for i,plan in enumerate(plans)])
    first=result(data,plans,desired);next_data=feedback_scene(data,first)
    e2=observe(m,acted,next_data)
    # This is the same event and the brain's own previously inferred intention.
    # No observed or teacher target is substituted for that intention.
    second_plan=m.plan_physical_actions(e2['state'],available,horizon=2,continuing_intent=own_intent)
    for i,ready in enumerate(e2['finished']):
        if not bool(ready):second_plan[i].update(actions=[],intervened=False,thoughts=0)
    second=result(next_data,second_plan,desired)
    return dict(first=first,second=second,t1=trace(e),t2=trace(e2))

def attained(m,h,data,actual):
    e=observe(m,h.expand(len(data['intent']),*h.shape[1:]),data,actual['t1'])
    available=bank(h);acted=torch.cat([m.execute_physical_plan(e['state'][i:i+1],available,r['actual']) for i,r in enumerate(actual['first'])])
    feedback=feedback_scene(data,actual['first']);e2=observe(m,acted,feedback,actual['t2'])
    return e['state'],e2['state'],feedback

def replays(m,state,data,desired):
    B=len(state);available=bank(state);base,_=true_goals(data);roots=[];afters=[];effects=[];responses=[];indices=[]
    for length in range(3):
        paths=list(itertools.product(range(len(available)),repeat=length));n=len(paths)
        ids=torch.tensor(paths,device=state.device,dtype=torch.long)
        for thought in range(2):
            root=state if thought==0 else m.think(state)
            rr=root[:,None].expand(B,n,*state.shape[1:]).reshape(B*n,*state.shape[1:])
            if length:
                actions=available[ids][None].expand(B,n,-1,-1).reshape(B*n,length,available.shape[1])
                after=m.prospective_action_state(rr,actions)
            else:after=rr
            actual=[actor_execute(data,i,p) for i in range(B) for p in paths]
            ix=torch.arange(B,device=state.device).repeat_interleave(n)
            final=state.new_tensor([r[0] for r in actual]);move=final-base.index_select(0,ix)
            response=state.new_tensor([[float(r[3]),float(all(abs(v-t)<1e-5 for v,t in zip(r[0],desired[int(j)].tolist())))] for r,j in zip(actual,ix.tolist())])
            roots.append(rr);afters.append(after);effects.append(move);responses.append(response);indices.append(ix)
    return torch.cat(roots),torch.cat(afters),torch.cat(effects),torch.cat(responses),torch.cat(indices)

def objective(m,state,data,desired):
    natural_goal,_=true_goals(data);other=actor_goal(data)
    world,own=m.world_intent_prediction(state);actor=m.predict_participant_intention(state)
    root,after,actual,response,index=replays(m,state,data,desired)
    effect=m.predict_actual_action_outcome(after,root);actual_final=natural_goal.index_select(0,index)+actual
    forecast=world.index_select(0,index)+effect
    logits=torch.einsum('bixyz,kixyz->bk',after[:,120:],m.tensor_expression_effect)+m.expression_effect_bias
    w=(world-natural_goal).square().mean();g=(own-desired).square().mean();p=(actor-other).square().mean();e=(effect-actual).square().mean();f=(forecast-actual_final).square().mean();response_loss=F.binary_cross_entropy_with_logits(logits,response)
    gap=((own-world)-(desired-natural_goal)).square().mean()
    desired_i=desired.index_select(0,index)
    predicted_gain=(world.index_select(0,index)-own.index_select(0,index)).square().sum(-1)-(forecast-own.index_select(0,index)).square().sum(-1)
    actual_gain=(natural_goal.index_select(0,index)-desired_i).square().sum(-1)-(actual_final-desired_i).square().sum(-1)
    utility=(predicted_gain-actual_gain).square().mean()
    return w+g+p+e+f+gap+utility+.2*response_loss,dict(world=float(w.detach()),own=float(g.detach()),actor=float(p.detach()),effect=float(e.detach()),response=float(response_loss.detach()),goal_gap=float(gap.detach()),actual_gain_error=float(utility.detach()))

def slice_data(data,start,end):return {k:v[start:end] for k,v in data.items()}

@torch.no_grad()
def finite(m,state,data,desired):
    root,after,actual,response,index=replays(m,state,data,desired)
    natural_goal,_=true_goals(data)
    def features(x):return torch.cat((x,torch.ones_like(x[:,:1])),1)
    x=features(state[:,120:].flatten(1));z=features((after[:,120:]-root[:,120:]).flatten(1));u=features(after[:,120:].flatten(1))
    reports=[]
    for i,(a,b) in enumerate(((x,natural_goal),(x,torch.atanh(desired.clamp(-.97,.97))),(z,2*torch.atanh((actual/2).clamp(-.97,.97))),(x,torch.atanh(actor_goal(data).clamp(-.97,.97))))):
        old=torch.cat((m.tensor_world_intent[i].flatten(1).T,m.world_intent_bias[i][None]),0)
        sv=torch.linalg.svdvals(a.double());used=sv[sv>sv[0]*1e-7];ridge=max(float(used.square().median())*.05,1e-5)
        update=solve_ridge(a,b,old,ridge)
        m.tensor_world_intent[i].copy_(update[:-1].T.reshape_as(m.tensor_world_intent[i]));m.world_intent_bias[i].copy_(update[-1])
        reports.append(dict(role=i,rank=len(used),ridge=ridge))
    old=torch.cat((m.tensor_expression_effect.flatten(1).T,m.expression_effect_bias[None]),0)
    new=solve_ridge(u,response*4-2,old,.002);m.tensor_expression_effect.copy_(new[:-1].T.reshape_as(m.tensor_expression_effect));m.expression_effect_bias.copy_(new[-1])
    return reports,len(actual)
def assess(m,h,data):
    rec=attempt(m,h,data);first=rec['first'];second=rec['second']
    # Actor desire, Alpha desire, actual outcome are evaluated separately.
    actor_correct=sum((r['actual']['other_intent'][0]>0)==(r['actor_intent'][0]>0) for r in first)
    goal_mae=sum(sum(abs(x-y) for x,y in zip(r['actual']['goal'],r['own_goal']))/2 for r in first)/len(first)
    distinct=[r for r in first if tuple(r['actor_intent'])!=tuple(r['own_goal']) and any(abs(x-y)>1e-5 for x,y in zip(r['actor_intent'],r['own_goal']))]
    distinct_own=sum(sum(abs(x-y) for x,y in zip(r['actual']['goal'],r['own_goal']))<.4 for r in distinct)
    no_request=[i for i,r in enumerate(first) if not r['requested']]
    return dict(n=len(first),actor_intent_correct=actor_correct,own_goal_mae=goal_mae,actor_own_different=len(distinct),own_correct_when_different=distinct_own,first_success=sum(r['success'] for r in first),final_success=sum(r['success'] for r in second),no_request_correct_no_action=sum(not first[i]['actual']['intervened'] and not second[i]['actual']['intervened'] and second[i]['success'] for i in no_request),no_request_n=len(no_request),repaired=sum(not x['success'] and y['success'] for x,y in zip(first,second)),already_achieved=sum(x['success'] for x in first),correct_stop_after_success=sum(x['success'] and not y['actual']['intervened'] and y['success'] for x,y in zip(first,second)),damaged_after_success=sum(x['success'] and not y['success'] for x,y in zip(first,second)),**rec)

def main(a):
    torch.manual_seed(SEED+171);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    train=scene(SEED+172,16,dev,dt);test=scene(SEED+173,12,dev,dt,scale_range=(1.22,1.42))
    physical=lesson(SEED+174,32,(1,2,4),dev,dt);physical_new=lesson(SEED+175,20,(1,2,4,5),dev,dt);transfer_before=__import__('developmental_curriculum').assess(m,h,physical_new)
    before=assess(m,h,test);history=[]
    for i in range(0,32,4):
        data=slice_data(train,i,i+4);phys=tuple(t[i:i+4] for t in physical);actual=attempt(m,h,data);_,desired=true_goals(data);capture={}
        def loss():
            s1,s2,feedback=attained(m,h,data,actual);l1,d1=objective(m,s1,data,desired);l2,d2=objective(m,s2,feedback,desired)
            pe,p,t=run(m,h,phys,True);pl=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(first=d1,feedback=d2,physical=float(pl.detach()))
            return l1+l2+pl+.25*ob
        d=opt.step(m,loss);d.update(capture);d['actual']=actual;history.append(d);print('participant lesson',i,'first',sum(r['success'] for r in actual['first']),'second',sum(r['success'] for r in actual['second']),flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        states=[];data_rows=[];targets=[]
        for i,row in enumerate(history):
            data=slice_data(train,i*4,i*4+4);s1,s2,feedback=attained(m,h,data,row['actual']);_,desired=true_goals(data)
            states.extend((s1,s2));data_rows.extend((data,feedback));targets.extend((desired,desired))
        mixed={k:torch.cat([d[k] for d in data_rows]) for k in data_rows[0]}
        fitted,replay_count=finite(m,torch.cat(states),mixed,torch.cat(targets))
        for k in list(opt.moments):
            if k in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or k.startswith(('observation_action.','future_readout.')):opt.moments.pop(k)
    after=assess(m,h,test);retained=__import__('developmental_curriculum').assess(m,h,physical_new)
    result=dict(stage='07b multiscale feedback and actual intervention gain',seed=SEED+171,prior_course=a.resume.name,paired_teaching=16,paired_new=12,real_replays=replay_count,before=before,after=after,observation_before=transfer_before,observation_retained=retained,correction=fitted,records=history,seconds=time.perf_counter()-start,passed=after['actor_intent_correct']>=22 and after['final_success']>=22 and after['no_request_correct_no_action']>=10 and after['correct_stop_after_success']>=18 and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('participant_intention_lesson.py','evidence_relation.py','developmental_curriculum.py','native_runtime.py','continuous_goal_lesson.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k not in ('first','second','t1','t2')},'after',{k:v for k,v in after.items() if k not in ('first','second','t1','t2')},'physical',retained['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
