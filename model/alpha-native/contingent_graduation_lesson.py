"""A continuous, nonlinguistic kindergarten episode; real simulated
consequences, inquiry and delayed effects. No teacher policy at inference.
Train on redistribution/replenishment; withhold coupled production as a
complete relation family, and withhold longer deadlines."""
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
            direction=(1 if a==3 else -1)*s['strength']
            delta=[direction,direction*s['coupling']]
            if s['delay']:s['pending']=delta
            else:s['xy']=[x+d for x,d in zip(s['xy'],delta)]
            s['response']=1.
    s['t']+=1

def loss(s):return sum((a-b)**2 for a,b in zip(s['xy'],s['goal']))
def final_loss(s):return loss(natural(s))
def possible(s):return list(range(5))
def consequence(s,a):
    z=copy.deepcopy(s)
    if a==0:return natural(z)
    advance(z,a)
    # After first candidate, the external teacher actually demonstrates
    # one of its possible remaining actions. It cannot inspect hidden intent:
    # unknown intention must be obtained by a real question first.
    # Teacher's verified rollouts generate feedback, never inference actions.
    while z['t']<z['deadline']:
        if not z['request']:return natural(z)
        if not z['known']:
            advance(z,1);continue
        base=final_loss(z);choice=0
        for candidate in (2,3,4):
            r=copy.deepcopy(z);advance(r,candidate);e=final_loss(r)
            if e<base-1e-10:base=e;choice=candidate
        if choice==0:return natural(z)
        advance(z,choice)
    return z

def generate(seed,n,families,lo,hi):
    import random
    r=random.Random(seed);out=[]
    for i in range(n):
        family=families[i%len(families)]
        # Distinct causal relations: redistribution (conserved total),
        # independent replenishment, held-out coupled production.
        coupling={0:-1.,1:0.,2:.5}[family]
        horizon=r.randint(lo,hi);strength=r.uniform(.16,.30)
        initial=[r.uniform(-.45,.45),r.uniform(-.45,.45)]
        drift=[r.uniform(-.035,.035),r.uniform(-.035,.035)]
        request=i%4!=0;known=i%4!=2;delay=family==1 or (family==2 and i%2==0)
        base=[x+d*horizon for x,d in zip(initial,drift)]
        sign=r.choice([-1,1]);need=0 if i%4 in (0,3) else r.choice([1,2])
        desired=[base[0]+sign*strength*need,base[1]+sign*strength*need*coupling]
        out.append(dict(family=family,xy=initial,drift=drift,goal=desired,request=request,known=known,delay=delay,strength=strength,coupling=coupling,deadline=horizon,t=0,pending=[0.,0.],response=0.,premature=0,need=need))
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
        v[20]=s['response']
    return m.adaptive_observe(h,data,torch.ones(len(rows),device=h.device,dtype=torch.long),demonstration=demo)

def teacher_feedback(rows,h):
    target=[]
    for s in rows:
        bare=final_loss(s)
        gains=[bare-loss(consequence(s,a)) for a in range(5)]
        target.append([[g,g*g] for g in gains])
    return h.new_tensor(target)

@torch.no_grad()
def attempt(m,h,starts,keep=False):
    records=[];teaching=[]
    for start in starts:
        s=copy.deepcopy(start);state=h;actions=[];answers=[];hist=[];gaps=[]
        while s['t']<s['deadline']:
            obs=observe(m,state,[s])
            chosen,attained,moments=m.plan_episode_action(obs['state'],bank(h))
            a=int(chosen[0]) if bool(obs['finished'][0]) else 0
            if keep:teaching.append((state.detach().clone(),copy.deepcopy(s),trace(obs),teacher_feedback([s],h)))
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

def batch_features(m,rows):
    h=torch.cat([r[0] for r in rows]);data=[r[1] for r in rows]
    # Replay actual observation decisions, not the teacher's chosen gaze.
    demos=[r[2] for r in rows]
    # Single-row replay allows distinct actual gaze traces.
    state=torch.cat([observe(m,h[i:i+1],[data[i]],demos[i])['state'] for i in range(len(rows))])
    branch,moments=m.preview_episode_actions(state,bank(h))
    change=branch[:,:,120:]-state[:,None,120:]
    target=torch.cat([r[3] for r in rows])
    return change,moments,target

def main(a):
    torch.manual_seed(SEED+181);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    trial=generate(SEED+182,24,(0,1),3,4)
    test=generate(SEED+183,24,(2,),5,6)
    transfer=lesson(SEED+184,20,(1,2,4,5),h.device,h.dtype)
    cross=scene(SEED+185,5,h.device,h.dtype,scale_range=(.65,1.1))
    before=summarize(attempt(m,h,test)[0]);transfer_before=assess(m,h,transfer);cross_before=participant_assess(m,h,cross)
    actual=[];history=[];rows=[]
    for j in range(0,len(trial),6):
        r,teach=attempt(m,h,trial[j:j+6],True);actual.extend(r);rows.extend(teach)
        for batch in (teach,):
            def objective():
                _,pred,y=batch_features(m,batch)
                return (pred-y).square().mean()
            history.append(opt.step(m,objective))
        print('course episode',j,'actual success',sum(x['success'] for x in r),'observed states',len(teach),flush=True)
    # Finite correction of the single native value readout from actual
    # attained states and actually executed counterfactual trajectories.
    with torch.no_grad():
        features=[];targets=[]
        for j in range(0,len(rows),12):
            x,_,y=batch_features(m,rows[j:j+12]);features.append(x.flatten(2).reshape(-1,2880));targets.append(y.reshape(-1,2))
        x=torch.cat(features);y=torch.cat(targets)
        prior=m.tensor_world_intent[4].flatten(1).T
        sv=torch.linalg.svdvals(x.double());valid=sv[sv>sv[0]*1e-7]
        ridge=max(float(valid.square().median())*.05,1e-5)
        fit=solve_ridge(x,y,prior,ridge)
        m.tensor_world_intent[4].copy_(fit.T.reshape_as(m.tensor_world_intent[4]));opt.moments.pop('tensor_world_intent',None)
    after=summarize(attempt(m,h,test)[0]);transfer_after=assess(m,h,transfer);cross_after=participant_assess(m,h,cross)
    def short(z):return {k:v for k,v in z.items() if k!='actual'}
    result=dict(stage='07c contingent long horizon',seed=SEED+181,independent_training=len(trial),independent_new=len(test),observed_states=len(rows),actual_training=actual,before=before,after=after,observation_before=transfer_before,observation_after=transfer_after,transfer_participant_before=cross_before,transfer_participant_after=cross_after,history=history,seconds=time.perf_counter()-start,passed=after['success']>=22 and after['premature']==0 and after['unnecessary_inquiry']<=1 and after['ask_needed'][0]>=after['ask_needed'][1]-1 and after['stop_properly'][0]>=after['stop_properly'][1]-1)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ('contingent_graduation_lesson.py','evidence_relation.py','developmental_curriculum.py','participant_intention_lesson.py','action_coordinate_correction.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',short(before),'after',short(after),'observation',transfer_before['complete'],transfer_after['complete'],'participant final',cross_before['final_success'],cross_after['final_success'],'passed',result['passed'],'seconds',result['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
