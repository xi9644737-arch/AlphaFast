"""A continuous, nonlinguistic kindergarten episode; real simulated
consequences, inquiry and delayed effects. No teacher policy at inference.
Matched neutral-clock causal changes, refresh current-policy actual
continuations, and hold out a new coupled limit and longer deadlines."""
import argparse,copy,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import SEED,restore_course,lesson,run,assess,solve_ridge,teacher_readout_correction
from continuous_goal_lesson import trace
from participant_intention_lesson import scene,assess as participant_assess

def bank(h):
    # Actual available external interface: inquire, wait, increase/decrease.
    v=h.new_zeros(4,48);v[0,30]=1;v[1,32]=1;v[2,34]=1;v[3,34]=-1
    return v

def natural(s):
    z=copy.deepcopy(s)
    while z['t']<z['deadline']:advance(z,2)
    return z

def gain_factor(s):
    if s.get('coupled_limit',False):return 1-.45*min(abs(s['xy'][0])+abs(s['xy'][1]),1.)
    return 1-.5*min(abs(s['xy'][0]),1.) if s['saturation'] else 1.

def advance(s,a):
    # stop=0 is handled by rollout; query=1, wait=2, actuator +/-=3/4.
    if s['t']>=s['deadline']:return
    for j in range(2):s['xy'][j]+=s['drift'][j]+s['pending'][j]
    s['pending']=[0.,0.]
    s['response']=0.
    if a==1:
        # A genuine participant response discloses previously unknown intent.
        if s['request'] and not s['known']:
            s['known']=True;s['response']=1.
    elif a in (3,4):
        if s['request'] and not s['known']:
            s['premature']+=1;s['response']=-1.
        else:
            direction=(1 if a==3 else -1)*s['strength']*gain_factor(s)
            delta=[direction,direction*s['coupling']]
            if s['delay']:s['pending']=delta
            else:s['xy']=[x+d for x,d in zip(s['xy'],delta)]
            s['response']=1.
    s['t']+=1

def loss(s):return sum((a-b)**2 for a,b in zip(s['xy'],s['goal']))
def final_loss(s):return loss(natural(s))
def possible(s):return list(range(5))
@torch.no_grad()
def self_feedback(m,state,s,h):
    # Resettable physical branches; after the candidate first action,
    # the learner itself observes, decides, and acts until the end.
    # No teacher chooses follow-up actions or supplies hidden intention.
    baseline=final_loss(s)
    branches,_=m.preview_episode_actions(state,bank(h))
    worlds=[natural(s)]
    for a in range(1,5):
        z=copy.deepcopy(s);advance(z,a);worlds.append(z)
    states=branches[0]
    while True:
        active=[i for i,z in enumerate(worlds) if z['t']<z['deadline']]
        if not active:break
        ix=torch.tensor(active,device=h.device)
        ep=observe(m,states.index_select(0,ix),[worlds[i] for i in active])
        choices,end,_=m.plan_episode_action(ep['state'],bank(h))
        for j,i in enumerate(active):
            a=int(choices[j]) if bool(ep['finished'][j]) else 0
            if a==0:worlds[i]=natural(worlds[i]);states[i]=ep['state'][j]
            else:advance(worlds[i],a);states[i]=end[j]
    scores=[baseline-loss(z) for z in worlds]
    natural_xy=worlds[0]['xy']
    return h.new_tensor([[[g, z['xy'][0]-natural_xy[0],z['xy'][1]-natural_xy[1]] for g,z in zip(scores,worlds)]])

def generate(seed,n,families,lo,hi):
    import random
    r=random.Random(seed);out=[]
    for i in range(n):
        family=families[i%len(families)]
        # Distinct causal relations: redistribution (conserved total),
        # independent replenishment, held-out coupled production.
        coupling={0:-1.,1:0.,2:.5,3:.75,4:-.5,5:-.8}[family]
        horizon=r.randint(lo,hi);strength=r.uniform(.16,.30)
        initial=[r.uniform(-.45,.45),r.uniform(-.45,.45)]
        drift=[r.uniform(-.035,.035),r.uniform(-.035,.035)]
        request=i%4!=0;known=i%4!=2;delay=family==1 or (family in (2,3,4,5) and i%2==0)
        base=[x+d*horizon for x,d in zip(initial,drift)]
        sign=r.choice([-1,1]);need=0 if i%4 in (0,3) else r.choice([1,2])
        world=dict(family=family,xy=initial,drift=drift,goal=base,request=request,known=known,delay=delay,strength=strength,coupling=coupling,saturation=family in (3,4,5),coupled_limit=family==5,deadline=horizon,t=0,pending=[0.,0.],response=0.,premature=0,need=need)
        # Construct feasible goals from an actually reached physical outcome.
        # For ambiguous cases the target remains private until actual inquiry.
        demo=copy.deepcopy(world)
        if request and not known:advance(demo,1)
        for _ in range(need):advance(demo,3 if sign==1 else 4)
        world['goal']=natural(demo)['xy'];out.append(world)
    return out

def observe(m,h,rows,demo=None):
    # Physical measurements, explicitly visible request/goal indication,
    # and the actual observed participant response. No hidden intention,
    # teacher's action, future outcome or family ID is supplied.
    data=h.new_zeros(len(rows),1,48)
    for i,s in enumerate(rows):
        v=data[i,0];v[0:2]=h.new_tensor(s['xy']);v[2:4]=h.new_tensor(s['drift'])
        v[4]=s['coupling'];v[6]=s['strength'];v[8]=float(s['delay'])
        v[10]=float(s['request']);v[12]=float(s['known'])
        if s['request'] and s['known']:v[14:16]=h.new_tensor(s['goal'])
        v[16:18]=h.new_tensor(s['pending']);v[18]=(s['deadline']-s['t'])/6
        v[20]=s['response'];v[22]=gain_factor(s)
    return m.adaptive_observe(h,data,torch.ones(len(rows),device=h.device,dtype=torch.long),demonstration=demo)

@torch.no_grad()
def attempt(m,h,starts,keep=False):
    records=[];teaching=[]
    for start in starts:
        s=copy.deepcopy(start);state=h;actions=[];answers=[];hist=[];gaps=[]
        while s['t']<s['deadline']:
            obs=observe(m,state,[s])
            chosen,attained,moments=m.plan_episode_action(obs['state'],bank(h))
            a=int(chosen[0]) if bool(obs['finished'][0]) else 0
            if keep:teaching.append((state.detach().clone(),copy.deepcopy(s),trace(obs),self_feedback(m,obs['state'],s,h)))
            histories=copy.deepcopy(s)
            actions.append(a);gaps.append(moments[0,:,0].tolist())
            if a==0:
                s=natural(s);state=obs['state'];break
            state=attained;advance(s,a)
            answers.append(float(s['response']))
            hist.append(dict(before=histories,after=copy.deepcopy(s),action=a))
        # Actual terminal measurement returns through the same brain.
        measured=observe(m,state,[s])
        score=loss(s)
        repairs=sum(loss(v['after'])<loss(v['before']) for v in hist if v['action'] in (3,4))
        records.append(dict(family=start['family'],known=start['known'],request=start['request'],need=start['need'],horizon=start['deadline'],goal=start['goal'],initial=start['xy'],final=s['xy'],actions=actions,responses=answers,gain_predictions=gaps,trajectory=hist,loss=score,success=score<.008,asked=1 in actions,premature=s['premature'],repairs=repairs,finished=bool(measured['finished'][0])))
    return records,teaching

def summarize(rows):
    amb=[r for r in rows if r['request'] and not r['known'] and r['need']]
    unnecessary=[r for r in rows if not r['request'] or not r['need']]
    clear=[r for r in rows if r['request'] and r['known'] and r['need']]
    return dict(n=len(rows),success=sum(r['success'] for r in rows),average_goal_error=sum(r['loss'] for r in rows)/len(rows),
      ask_needed=[sum(r['asked'] and r['premature']==0 and r['success'] for r in amb),len(amb)],
      unnecessary_inquiry=sum(r['asked'] for r in unnecessary+clear),
      stop_properly=[sum(r['actions']==[0] and r['success'] for r in unnecessary),len(unnecessary)],
      clear_action=[sum(r['success'] and not r['asked'] for r in clear),len(clear)],
      premature=sum(r['premature'] for r in rows),actual=rows)

def batch_features(m,rows,refresh=False):
    h=torch.cat([r[0] for r in rows]);data=[r[1] for r in rows]
    # Replay actual observation decisions, not the teacher's chosen gaze.
    demos=[r[2] for r in rows]
    # Single-row replay allows distinct actual gaze traces.
    state=torch.cat([observe(m,h[i:i+1],[data[i]],demos[i])['state'] for i in range(len(rows))])
    branch,moments=m.preview_episode_actions(state,bank(h))
    change=m.episode_action_difference(state,branch)
    target=torch.cat([self_feedback(m,state[i:i+1].detach(),data[i],h[i:i+1]) for i in range(len(rows))]) if refresh else torch.cat([r[3] for r in rows])
    return change,moments,target,state,data

def main(a):
    torch.manual_seed(SEED+211);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    # New coordinate chart cannot reuse numerical coefficients of old raw
    # action difference; preserve the learned eye, brain and other world roles.
    with torch.no_grad():m.tensor_world_intent[4:6].zero_()
    opt.moments.pop('tensor_world_intent',None)
    trial=generate(SEED+212,32,(0,4),3,4);trial=sorted(trial,key=lambda z:(not z['known'],not z['need']))
    test=generate(SEED+213,24,(5,),5,6)
    transfer=lesson(SEED+214,20,(1,2,4,5),h.device,h.dtype)
    cross=scene(SEED+215,5,h.device,h.dtype,scale_range=(.65,1.1))
    before=summarize(attempt(m,h,test)[0]);transfer_before=assess(m,h,transfer);cross_before=participant_assess(m,h,cross)
    actual=[];history=[];rows=[];physical=lesson(SEED+216,len(trial),(1,2,4),h.device,h.dtype)
    for j in range(0,len(trial),8):
        r,teach=attempt(m,h,trial[j:j+8],True);actual.extend(r);rows.extend(teach)
        phys=tuple(t[j:j+8] for t in physical)
        def objective():
            change,pred,y,st,current=batch_features(m,teach)
            world,own=m.world_intent_prediction(st)
            natural_actual=h.new_tensor([natural(z)['xy'] for z in current])
            # Explicit indication is observable only after the actual reply;
            # non-request context has the observed natural target.
            known=torch.tensor([not z['request'] or z['known'] for z in current],device=h.device)
            goals=h.new_tensor([z['goal'] for z in current])
            delta=torch.einsum('bnixyz,kixyz->bnk',change,m.tensor_world_intent[5])
            qloss=(pred[:,:,0]-y[:,:,0]).square().mean()+(delta-y[:,:,1:]).square().mean()+(pred[:,:,1]-y[:,:,1:].square().sum(-1)).square().mean()
            wloss=(world-natural_actual).square().mean()
            gloss=(own[known]-goals[known]).square().mean() if known.any() else own.sum()*0
            pe,pp,pt=run(m,h,phys,True)
            observation=(pp-pt).square().mean()-.25*torch.stack(pe['logp']).sum(0).mean()
            return qloss+wloss+gloss+observation
        history.append(opt.step(m,objective))
        # Fit current real attained-coordinate value, no teacher continuation.
        # Only previously collected outcomes are used; their reuse isn't new data.
        with torch.no_grad():
            features=[];targets=[];goal_gap=[]
            for k in range(0,len(rows),12):
                x,_,y,st,_=batch_features(m,rows[k:k+12],refresh=True);features.append(x.flatten(2).reshape(-1,2880));targets.append(y.reshape(-1,3))
                w,g=m.world_intent_prediction(st);goal_gap.append((g-w)[:,None].expand(-1,5,-1).reshape(-1,2))
            x=torch.cat(features);y=torch.cat(targets);gap=torch.cat(goal_gap)
            sv=torch.linalg.svdvals(x.double());valid=sv[sv>sv[0]*1e-7];ridge=max(float(valid.square().median())*.075,1e-12)
            prior=m.tensor_world_intent[5].flatten(1).T
            fit=solve_ridge(x,y[:,1:],prior,ridge)
            m.tensor_world_intent[5].copy_(fit.T.reshape_as(m.tensor_world_intent[5]))
            predicted=x@fit
            variance=(y[:,1:]-predicted).square().sum(-1)
            energy=predicted.square().sum(-1)+variance
            residual=y[:,0]-2*(gap*predicted).sum(-1)+energy
            prior=m.tensor_world_intent[4].flatten(1).T
            correction=solve_ridge(x,torch.stack((residual,variance),1),prior,ridge)
            m.tensor_world_intent[4].copy_(correction.T.reshape_as(m.tensor_world_intent[4]));opt.moments.pop('tensor_world_intent',None)
        print('course episode',j,'actual success',sum(x['success'] for x in r),'observed states',len(teach),flush=True)
    teacher_readout_correction(m,h,physical)
    after=summarize(attempt(m,h,test)[0]);transfer_after=assess(m,h,transfer);cross_after=participant_assess(m,h,cross)
    def short(z):return {k:v for k,v in z.items() if k!='actual'}
    result=dict(stage='07f matched causal evolution',seed=SEED+211,independent_training=len(trial),independent_new=len(test),observed_states=len(rows),actual_training=actual,before=before,after=after,observation_before=transfer_before,observation_after=transfer_after,transfer_participant_before=cross_before,transfer_participant_after=cross_after,history=history,seconds=time.perf_counter()-start,passed=after['success']>=22 and after['premature']==0 and after['unnecessary_inquiry']<=1 and after['ask_needed'][0]>=after['ask_needed'][1]-1 and after['stop_properly'][0]>=after['stop_properly'][1]-1)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ('contingent_graduation_lesson.py','evidence_relation.py','developmental_curriculum.py','participant_intention_lesson.py','action_coordinate_correction.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',short(before),'after',short(after),'observation',transfer_before['complete'],transfer_after['complete'],'participant final',cross_before['final_success'],cross_after['final_success'],'passed',result['passed'],'seconds',result['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
