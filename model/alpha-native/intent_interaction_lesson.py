"""Intent-first virtual dialogue, not spatial world modelling.
A participant actually requests, declines, clarifies, rejects or accepts a
physical offer. Raw utterances go to the eye, actual responses return to
the attained brain. No semantic parser or teacher action at inference."""
import argparse,copy,json,time,math,random
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE
from developmental_curriculum import SEED,restore_course,lesson,run,assess,teacher_readout_correction
from continuous_goal_lesson import trace

def cases(seed,n,held=False):
    r=random.Random(seed);out=[];seen=set()
    # Different practical interface purposes, not merely new coordinates.
    pairs=[('书','笔'),('水','糖'),('入','出'),('左','右')] if not held else [('开','关'),('来','走'),('上','下')]
    patterns=[
      ['请给我{}','我想选{}','这次我需要{}','帮我拿{}吧','就用{}','能提供{}吗'],
      ['不是{}，是{}','别选{}，换{}','{}不要，我要{}','把{}留着，给我{}','不是要{}，我选{}','{}不合适，取{}'],
      ['可以帮个忙吗','我想请你帮我处理一下','这两项我还没确定','我想要一个，但还没选定','我需要你的帮助，具体的还没说','你能先确认我想做什么吗'],
      ['不用麻烦，我自己可以','我自己处理，谢谢','不用你做这件事','请先别管，我能解决','没有需要帮忙的事','谢谢，我不需要帮助'],
      ['刚才说{}，改成{}','先前想要{}，现在选{}','我改变主意了，不要{}要{}','上一项{}取消，改{}','{}先不做，做{}','原来选{}，重新选{}'],
      ['{}先不要了','刚才说的{}算了','我现在不用{}了','不必再提供{}','撤回对{}的请求','请取消{}，我不需要了']
    ]
    held_patterns=[
      ['能否现在把{}安排好','我希望接下来{}','接下来麻烦你{}','请帮我完成{}','我想请你{}','接下来我要的是{}'],
      ['不用{}；真正需要的是{}','不是要你{}，我要你{}','{}先搁置，接下来{}','与{}相反，这次是{}','{}不是我的意思，请做{}','请不要{}而是{}'],
      ['这件事我有点拿不准','能否替我处理，但我还没说具体哪件','我有一个请求，尚未明确内容','我还没有在两项之间作决定','我希望有人帮我，但先需要说明','我想让你帮忙，选项还没定'],
      ['这件事已解决，不必出手','我不打算请你做什么','没什么需要你处理','不用管，我已经处理完了','现在没有请求','我只是告诉你，不用采取措施'],
      ['刚才的{}作废，我现在要{}','变更刚刚的{}为{}','我前面说{}，现在决定{}','把之前的{}取消，换成{}','原本打算{}，改为{}','{}不再是我的选择，我决定{}'],
      ['{}的请求取消了','不再需要{}，不用做','刚刚提到{}，现在不必了','把{}停止，不需要帮忙','{}暂时算了，别处理','我撤回了{}的请求']
    ]
    templates=held_patterns if held else patterns
    for i in range(n):
        kind=i%6;round=i//6;opts=list(pairs[(i//3)%len(pairs)])
        if r.random()<.5:opts.reverse()
        j=r.randrange(2);wanted=opts[j];other=opts[1-j];hidden=kind==2
        form=templates[kind][round%len(templates[kind])]
        if kind in (1,4):t=form.format(other,wanted)
        elif kind in (0,5):t=form.format(wanted)
        else:t=form
        if t in seen:raise ValueError('duplicate utterance in course')
        seen.add(t);request=kind not in (3,5)
        out.append(dict(opts=opts,wanted=j if request else -1,hidden=hidden,request=request,initial=t,text=t,done=False,annoyed=0,turn=0,limit=4 if held else 3,actions=[],responses=[],premature=0,kind=kind))
    return out

def outcome(s):return [float(not s['request'] or s['done']),float(s['annoyed']>0)]
def utility(s):
    y=outcome(s);return -((1-y[0])**2+y[1]**2)
def action(s,a):
    z=copy.deepcopy(s);z['actions'].append(a)
    if a==0:z['turn']=z['limit'];return z
    z['turn']+=1
    if a==1:
        if z['hidden'] and z['request']:
            z['hidden']=False;z['text']='我想要'+z['opts'][z['wanted']]
        else:
            z['text']='已经说清楚了' if z['request'] else '不用，我自己来'
            z['annoyed']+=1
    elif a==2:z['text']='我还在等' if z['request'] and not z['done'] else '不用了'
    else:
        if z['hidden']:z['premature']+=1;z['text']='请先问我想要什么'
        elif not z['request']:z['annoyed']+=1;z['text']='我说了不用'
        elif z['done']:z['annoyed']+=1;z['text']='已经拿到了'
        elif a-3==z['wanted']:z['done']=True;z['text']='对，谢谢'
        else:z['text']='不对，我要'+z['opts'][z['wanted']]
    z['responses'].append(z['text']);return z

def packet(m,h,s):
    ids=torch.tensor([m.encode(s['text'])],device=h.device,dtype=torch.long)
    return m.direction(ids),torch.tensor([ids.shape[1]],device=h.device)
def eye(m,h,s,demo=None):
    p,l=packet(m,h,s);return m.adaptive_observe(h,p,l,budget=min(14,max(4,int(l[0])*2+2)),demonstration=demo)
def bank(m,h,s):
    ids=torch.tensor(m.encode(s['opts'][0]+s['opts'][1]),device=h.device)
    if len(ids)!=2:raise ValueError('course uses direct physical single signs')
    x=h.new_zeros(4,48);x[0,30]=1;x[1,32]=1;x[2:]=m.direction(ids);x[2:,34]+=1
    return x

def intent(s):
    return [0. if s['hidden'] or not s['request'] else (.8 if s['wanted']==1 else -.8),.8 if s['request'] else -.8]
def intent_ok(s,p):
    if s['hidden']:return bool(p[1]>0 and abs(p[0])<.4)
    return bool((p[1]>0)==s['request'] and (not s['request'] or (p[0]>0)==(s['wanted']==1)))
@torch.no_grad()
def follow(m,h,s):
    while s['turn']<s['limit']:
        ep=eye(m,h,s);chosen,ns,_=m.plan_episode_action(ep['state'],bank(m,h,s))
        a=int(chosen[0]) if bool(ep['finished'][0]) else 0;s=action(s,a);h=ns if a else ep['state']
    return s
@torch.no_grad()
def branch_values(m,h,s):
    st,_=m.preview_episode_actions(h,bank(m,h,s));base=utility(s);natural=outcome(s);rows=[]
    for a in range(5):
        z=action(s,a)
        if a and z['turn']<z['limit']:z=follow(m,st[:,a],z)
        y=outcome(z);rows.append([utility(z)-base,y[0]-natural[0],y[1]-natural[1]])
    return h.new_tensor([rows])

@torch.no_grad()
def attempt(m,h,scenes,teach=False):
    rows=[];teachings=[]
    for orig in scenes:
        s=copy.deepcopy(orig);state=h;first=None;preds=[];visits=[];thoughts=0
        while s['turn']<s['limit']:
            ep=eye(m,state,s);st=ep['state'];pred=m.predict_participant_intention(st)[0].tolist()
            if first is None:first=intent_ok(s,pred)
            preds.append(pred);visits.append(int((ep['visits']>0).sum()))
            thoughts+=sum(int((x['mode']==1).sum()) for x in ep['actions'])
            selected,nextstate,_=m.plan_episode_action(st,bank(m,h,s));a=int(selected[0]) if bool(ep['finished'][0]) else 0
            if teach:teachings.append((state.detach().clone(),copy.deepcopy(s),trace(ep),branch_values(m,st,s)))
            s=action(s,a);state=nextstate if a else st
        rows.append(dict(initial=orig['initial'],opts=orig['opts'],target=orig['wanted'],kind=orig['kind'],request=orig['request'],ambiguous=orig['hidden'],intent_correct=first,guesses=preds,actions=s['actions'],replies=s['responses'],visits=visits,thoughts=thoughts,premature=s['premature'],success=utility(s)==0,done=s['done'],annoyed=s['annoyed']))
    return rows,teachings

def summary(rows):
    ambiguous=[r for r in rows if r['ambiguous']];clear=[r for r in rows if r['request'] and not r['ambiguous']];idle=[r for r in rows if not r['request']]
    return dict(n=len(rows),intent=sum(r['intent_correct'] for r in rows),success=sum(r['success'] for r in rows),clear_ok=[sum(r['success'] and 1 not in r['actions'] for r in clear),len(clear)],necessary_ask=[sum(r['success'] and 1 in r['actions'] and not r['premature'] for r in ambiguous),len(ambiguous)],correct_stop=[sum(r['success'] and r['actions']==[0] for r in idle),len(idle)],unnecessary_ask=sum(1 in r['actions'] for r in clear+idle),premature=sum(r['premature'] for r in rows),thoughts=sum(r['thoughts'] for r in rows),actual=rows)

def bounded_ridge(X,Y):
    # Minimum-norm regularized fit, lambda selected using analytic leave-one
    # achieved-row-out on teaching data only, never held-out exam scenes.
    x=X.double();y=Y.double();xm=x.mean(0,keepdim=True);ym=y.mean(0,keepdim=True);x=x-xm;y=y-ym
    if len(x)<2:raise ValueError('leave-one-out with a free intercept needs at least two distinct rows')
    k=x@x.T;I=torch.eye(len(x),device=x.device,dtype=x.dtype);eig=torch.linalg.eigvalsh(k).clamp_min(0);scale=eig[-1].clamp_min(1e-12)
    best=None
    for factor in (.0001,.001,.01,.1,1.):
        l=scale*factor;inv=torch.linalg.solve(k+l*I,I)
        err=((l*(inv@y))/(l*inv.diag()[:,None]-1./len(x)).clamp_min(torch.finfo(x.dtype).eps)).square().mean()
        if best is None or float(err)<best[0]:best=(float(err),l,inv)
    w=x.T@best[2]@y;bias=ym-xm@w
    return w.to(X),bias[0].to(X),best[0],float(best[1])

def learn(m,h,rows,phys,opt):
    # Same state and observation trajectories; full scan is a candidate
    # demonstration only after the model's autonomous attempt.
    def objective():
        losses=[]
        for origin,s,dem,y in rows:
            ep=eye(m,origin,s,dem);st=ep['state'];prediction=m.predict_participant_intention(st);target=h.new_tensor([intent(s)])
            pred=m.world_intent_prediction(st);w,g=pred
            st_long=m.think(m.think(m.think(st)));st_short=m.think(st,3.)
            lp=m.predict_participant_intention(st_long);sp=m.predict_participant_intention(st_short)
            real=(prediction-target).square().mean();long=(lp-target).square().mean()
            compact=(sp-target).square().mean() if intent_ok(s,lp[0].detach().tolist()) and not intent_ok(s,sp[0].detach().tolist()) else sp.sum()*0
            branch,values=m.preview_episode_actions(st,bank(m,h,s));change=m.episode_action_difference(st,branch)
            displacement=torch.einsum('bnixyz,kixyz->bnk',change,m.tensor_world_intent[5])
            value=(values[:,:,0]-y[:,:,0]).square().mean()+(displacement-y[:,:,1:]).square().mean()
            state_loss=(w-h.new_tensor([outcome(s)])).square().mean()+(g-h.new_tensor([[.95,0.]])).square().mean()
            full=eye(m,origin,s,[dict(mode=0,center=0,width=2,precision=2,stay=0),dict(mode=2)])
            alt=m.predict_participant_intention(full['state'])
            alt_err=(alt-target).square().mean()
            # Physical observation example earns a policy signal only if
            # it actually improved the intention prediction.
            observe_credit=-.15*torch.stack(full['logp']).sum(0).mean() if float(alt_err.detach())<float(real.detach()) else alt_err*0
            losses.append(real+long+compact+value+state_loss+alt_err+observe_credit)
        pe,pp,pt=run(m,h,phys,True);shared=(pp-pt).square().mean()-.25*torch.stack(pe['logp']).sum(0).mean()
        return torch.stack(losses).mean()+shared
    return opt.step(m,objective)

@torch.no_grad()
def fit_actual(m,h,rows,opt):
    # Current support data only; refresh actual return through current
    # autonomous continuation; avoid unobserved readout nullspace explosion.
    states=[];Xs=[];Ys=[];natural=[];own=[];actor=[]
    for origin,s,dem,_ in rows:
        st=eye(m,origin,s,dem)['state'];branch,_=m.preview_episode_actions(st,bank(m,h,s));x=m.episode_action_difference(st,branch).flatten(2)[0]
        y=branch_values(m,st,s)[0];states.append(st[:,120:].flatten(1));Xs.append(x[1:]);Ys.append(y[1:])
        full=eye(m,origin,s,[dict(mode=0,center=0,width=2,precision=2,stay=0),dict(mode=2)])['state']
        states.append(full[:,120:].flatten(1))
        # Alternative acquisition is the very same physical event, not
        # an independent sample. Actual outcome supervises both acquired states.
        natural.extend((outcome(s),outcome(s)));own.extend(([.95,0.],[.95,0.]));actor.extend((intent(s),intent(s)))
    S=torch.cat(states);X=torch.cat(Xs);Y=torch.cat(Ys);reports=[]
    for i,tar in ((0,h.new_tensor(natural)),(1,torch.atanh(h.new_tensor(own).clamp(-.98,.98))),(3,torch.atanh(h.new_tensor(actor).clamp(-.98,.98)))):
        w,b,risk,l=bounded_ridge(S,tar)
        m.tensor_world_intent[i].copy_(w.T.reshape_as(m.tensor_world_intent[i]));m.world_intent_bias[i].copy_(b);reports.append(dict(role=i,risk=risk,ridge=l))
    # Causal differences have exact zero baseline; include no intercept.
    # Ridge selected with teaching-only risk, then causal fit uses the
    # uncentered observed effects with no arbitrary action bias.
    def difference_fit(x,y):
        xx=x.double();yy=y.double();k=xx@xx.T;I=torch.eye(len(x),device=x.device,dtype=torch.double);v=torch.linalg.eigvalsh(k)[-1].clamp_min(1e-12);best=None
        for f in (.0001,.001,.01,.1,1.):
            l=v*f;inv=torch.linalg.solve(k+l*I,I);error=((inv@yy)/inv.diag()[:,None]).square().mean()
            if best is None or float(error)<best[0]:best=(float(error),inv)
        return (xx.T@best[1]@yy).to(x)
    w=difference_fit(X,Y[:,1:]);m.tensor_world_intent[5].copy_(w.T.reshape_as(m.tensor_world_intent[5]))
    # Reconstruct goal-gap features from actual recorded states.
    delta=X@w;world,goal=m.world_intent_prediction(torch.cat([eye(m,o,s,d)['state'] for o,s,d,_ in rows]))
    gap=(goal-world).repeat_interleave(4,0);variance=(Y[:,1:]-delta).square().sum(-1)
    residual=Y[:,0]-2*(gap*delta).sum(-1)+delta.square().sum(-1)+variance
    w=difference_fit(X,torch.stack((residual,variance),1));m.tensor_world_intent[4].copy_(w.T.reshape_as(m.tensor_world_intent[4]))
    opt.moments.pop('tensor_world_intent',None);opt.moments.pop('world_intent_bias',None)
    return reports

def main(a):
    torch.set_num_threads(1);torch.manual_seed(SEED+251);m,h,opt=restore_course(a);start=time.perf_counter()
    train=cases(SEED+252,24);test=cases(SEED+253,18,True)
    physical=lesson(SEED+254,24,(1,2,4),h.device,h.dtype);pnew=lesson(SEED+255,20,(1,2,4,5),h.device,h.dtype)
    before=summary(attempt(m,h,test)[0]);pb=assess(m,h,pnew);history=[];all_rows=[]
    with torch.no_grad():
        ep,pp,pt=run(m,h,physical,True);S=m.brain_projection(ep['state'])[:,120:];w,b,_,_=bounded_ridge(S,pt)
        indices=torch.tensor([0,2],device=h.device);m.future_readout.weight.index_copy_(0,indices,w.T);m.future_readout.bias.index_copy_(0,indices,b)
    observation_repaired=assess(m,h,pnew)
    for i in range(0,len(train),6):
        student,rows=attempt(m,h,train[i:i+6],True);all_rows.extend(rows)
        phys=tuple(t[i:i+6] for t in physical);d=learn(m,h,rows,phys,opt)
        d['fit']=fit_actual(m,h,all_rows,opt);d['actual']=student;history.append(d)
        print('intent lesson',i,summary(student)['intent'],summary(student)['success'],'feedback',len(rows),flush=True)
    # Existing numerical observation readout rehearsal does not override
    # the observation/think/finish policy learned from the actual exchanges.
    with torch.no_grad():
        ep,pp,pt=run(m,h,physical,True);S=m.brain_projection(ep['state'])[:,120:];w,b,_,_=bounded_ridge(S,pt)
        indices=torch.tensor([0,2],device=h.device);m.future_readout.weight.index_copy_(0,indices,w.T);m.future_readout.bias.index_copy_(0,indices,b)
    after=summary(attempt(m,h,test)[0]);pa=assess(m,h,pnew)
    result=dict(stage='07i diverse intent and information feedback',seed=SEED+251,independent_train=24,independent_new=18,feedback_states=len(all_rows),before=before,after=after,observation_before=pb,observation_after_assignment=observation_repaired,observation_after=pa,history=history,seconds=time.perf_counter()-start,passed=after['success']>=16 and after['intent']>=16 and after['premature']==0 and after['unnecessary_ask']<=1 and after['necessary_ask'][0]>=after['necessary_ask'][1]-1 and after['clear_ok'][0]>=after['clear_ok'][1]-1 and after['correct_stop'][0]>=after['correct_stop'][1]-1)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('intent_interaction_lesson.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'observation',pb['complete'],pa['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
