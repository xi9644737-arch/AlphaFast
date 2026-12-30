"""Continuous goal-directed graduation curriculum.

Paired actual scenes: the same natural future, a changed physical goal.
The student's actual acquisition choices and selected whole interventions are
replayed exactly for learning. Real response is received by the already
acted-on brain, then a second autonomous decision is made. Complete
external goal attainment is the objective, not next-token prediction.
"""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import SEED,restore_course,lesson,run,assess,teacher_readout_correction,solve_ridge
from intervention_world_lesson import natural,listener,rows_for,objective,finite_feedback

def make_packet(current,velocity,target,response=None):
    lens=torch.ones(len(current),device=current.device,dtype=torch.long)
    packet=current.new_zeros((len(current),1,48))
    for ch,v in ((0,current),(8,velocity),(14,target)):
        packet[:,:,ch]=v[:,0,None];packet[:,:,ch+2]=v[:,1,None]
    packet[:,:,4]=1;packet[:,:,6]=1
    if response is not None:packet[:,:,18]=response[:,None]
    return packet,lens,current,velocity,target

def paired(seed,n,device,dtype):
    g=torch.Generator().manual_seed(seed)
    baseline=torch.rand(n,2,generator=g)*.6-.3
    velocity=torch.rand(n,2,generator=g)*.5-.25;current=baseline-velocity
    directions=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.],[1.,1.],[-1.,1.],[1.,-1.],[-1.,-1.]])
    first=[];second=[]
    for i in range(n):
        step=.45*directions[i%len(directions)]
        if i%2==0:first.append(baseline[i]);second.append(baseline[i]+step)
        else:first.append(baseline[i]+step);second.append(baseline[i]-step)
    target=torch.stack([v for pair in zip(first,second) for v in pair]).to(device,dtype)
    return make_packet(current.repeat_interleave(2,0).to(device,dtype),velocity.repeat_interleave(2,0).to(device,dtype),target)

def trace(ep):
    return [dict(mode=a['mode'].tolist(),center=a['position'].tolist(),width=a['width'].tolist(),precision=a['precision'].tolist(),stay=(a['dwell']-1).tolist()) for a in ep['actions']]

def acquire(m,h,data,actual_trace=None):
    return m.adaptive_observe(h,data[0],data[1],demonstration=actual_trace)

def external_records(out,data):
    b=natural(data);g=data[4];records=[]
    for i,a in enumerate(out):
        intervened=bool(a.get('intervened',a['answer']))
        move,understood=listener(a['answer'],a['stopped'],intervened)
        final=b[i]+b.new_tensor(move);success=bool((final-g[i]).abs().max()<1e-5)
        needed=bool((g[i]-b[i]).abs().max()>.2)
        records.append(dict(natural=b[i].tolist(),target=g[i].tolist(),actual=a,actual_reaction_delta=move,understood=understood,actual_final=final.tolist(),success=success,needed=needed,intervened=intervened))
    return records

def actual_feedback(data,records):
    final=data[2].new_tensor([r['actual_final'] for r in records])
    response=data[2].new_tensor([1 if r['understood'] else (-1 if r['intervened'] else 0) for r in records])
    # A real measured listener state and response, not a target action.
    return make_packet(final,torch.zeros_like(final),data[4],response)

@torch.no_grad()
def attempt(m,h,data):
    initial=h.expand(len(data[1]),*h.shape[1:]);ep=acquire(m,initial,data)
    out,executed=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=3,return_state=True)
    rec=external_records(out,data)
    feedback=actual_feedback(data,rec);ep2=acquire(m,executed,feedback)
    out2,executed2=express_from_state(m,ep2['state'],ep2['finished'].tolist(),limit=3,return_state=True)
    second=external_records(out2,feedback)
    assert torch.isfinite(executed2).all()
    return dict(first=rec,second=second,trace_first=trace(ep),trace_feedback=trace(ep2),feedback_brain_change=float((ep2['state'][:,120:]-executed[:,120:]).norm()))

def attained(m,h,data,attempts):
    # Exactly the actual student-selected physical acquisition sequence,
    # actual chosen intervention, and measured response are replayed.
    e=acquire(m,h.expand(len(data[1]),*h.shape[1:]),data,attempts['trace_first'])
    committed=torch.cat([m.execute_plan_state(e['state'][i:i+1],r['actual']) for i,r in enumerate(attempts['first'])],0)
    feedback=actual_feedback(data,attempts['first'])
    e2=acquire(m,committed,feedback,attempts['trace_feedback'])
    return e['state'],e2['state'],feedback

def path_affinities(m,states,rows,features=False):
    # Aggregate a WHOLE physical action path and compare completed actual
    # outcomes. No next token is a target; the factors are proposal support.
    groups={}
    for i,r in enumerate(rows):
        if r['intervened'] and len(r['ids']):groups.setdefault((len(r['ids']),r['ticks']),[]).append((i,r))
    scores={};blocks={}
    W=m.code[:,:m.d];scale=m.d**.5*W[:256].square().mean().sqrt().clamp_min(1e-6)
    for (length,ticks),items in groups.items():
        index=torch.tensor([r['i'] for _,r in items],device=states.device)
        curr=states.index_select(0,index)
        for _ in range(ticks):curr=m.think(curr)
        actions=torch.tensor([r['ids'] for _,r in items],device=states.device,dtype=torch.long)
        total=states.new_zeros(len(items));raw_features=[]
        for j in range(length):
            ids=actions[:,j]
            z=m.read(curr).log_softmax(-1);total=total+z.gather(1,ids[:,None])[:,0]
            if features:
                proj=m.brain_projection(curr)
                raw_features.append(torch.cat((m.read_norm(proj[:,120:440]*m.state_scale)/scale,proj[:,440:]),1).detach()/length)
            curr=m.observe_single(curr,m.direction(ids)+m.action_delta)
        for k,(number,row) in enumerate(items):
            scores[number]=total[k]/length
            if features:blocks[number]=[(int(actions[k,j]),raw_features[j][k]) for j in range(length)]
    return scores,blocks

def reward(data,row):
    baseline=natural(data)[row['i']]
    goal=data[4][row['i']]
    final=baseline+baseline.new_tensor(row['move'])
    return -float((final-goal).square().sum())

def preferences(data,rows,scores):
    by={}
    for i,score in scores.items():by.setdefault(rows[i]['i'],[]).append((i,reward(data,rows[i]),score))
    comparisons=[]
    for candidates in by.values():
        best=max(candidates,key=lambda r:r[1])
        # Real response: compare feasible better outcome against invalid or
        # inferior whole speech, including the student's highest-affinity
        # actual alternatives. Omit ties; no token-level teacher labels.
        worse=sorted([r for r in candidates if best[1]-r[1]>.04],key=lambda r:float(r[2].detach()),reverse=True)[:4]
        for bad in worse:comparisons.append((best[0],bad[0],min(1.,best[1]-bad[1])))
    return comparisons

def preference_loss(m,state,data,rows):
    scores,_=path_affinities(m,state,rows);pairs=preferences(data,rows,scores)
    if not pairs:return state.new_zeros(())
    return torch.stack([F.softplus(scores[b]-scores[g])*w for g,b,w in pairs]).mean()

@torch.no_grad()
def finite_path_preference(m,state,data,rows):
    scores,blocks=path_affinities(m,state,rows,True);pairs=preferences(data,rows,scores)
    if not pairs:return dict(pairs=0,delta=0.)
    symbols=sorted({token for g,b,_ in pairs for ix in (g,b) for token,_ in blocks[ix]})
    mapping={token:i for i,token in enumerate(symbols)}
    x=state.new_zeros((len(pairs),len(symbols),m.brain_dim))
    W=m.code[:,:m.d].clone();R=m.code[:,m.d:].clone();prior=torch.cat((W,m.extra_language.weight),1)
    need=[]
    for i,(g,b,w) in enumerate(pairs):
        for sign,number in ((1,g),(-1,b)):
            for token,phi in blocks[number]:x[i,mapping[token]]+=sign*phi
        actual_margin=(x[i]*prior[symbols]).sum()
        need.append((x.new_tensor(.3+w)-actual_margin).clamp_min(0))
    A=x.flatten(1).double();n=torch.stack(need).double()
    active=n>1e-5
    if not active.any():return dict(pairs=len(pairs),delta=0.)
    A=A[active];n=n[active];gram=A@A.T
    ridge=max(float(gram.diagonal().median())*.001,1e-5)
    d=(A.T@torch.linalg.solve(gram+ridge*torch.eye(len(A),device=A.device,dtype=A.dtype),n)).to(x).reshape(len(symbols),-1)
    new=prior.clone();new[symbols]+=d
    effective=W@m.rec.weight.T+R
    m.code[:,:m.d].copy_(new[:,:m.d]);m.code[:,m.d:].copy_(effective-new[:,:m.d]@m.rec.weight.T);m.extra_language.weight.copy_(new[:,m.d:])
    return dict(pairs=len(pairs),active=int(active.sum()),delta=float(d.norm()),ridge=ridge)

def combined(m,h,data,attempts):
    s1,s2,feedback=attained(m,h,data,attempts)
    rows1=rows_for(m,data,attempts['first']);rows2=rows_for(m,feedback,attempts['second'])
    loss1,metrics1=objective(m,s1,data,rows1);loss2,metrics2=objective(m,s2,feedback,rows2)
    pref1=preference_loss(m,s1,data,rows1);pref2=preference_loss(m,s2,feedback,rows2)
    return loss1+loss2+2*(pref1+pref2),dict(first=metrics1,after_real_feedback=metrics2,whole_path_preference=float((pref1+pref2).detach()))

def assess_closed(m,h,data):
    a=attempt(m,h,data);first=a['first'];second=a['second']
    need=[i for i,r in enumerate(first) if r['needed']]
    necessary_final=sum(second[i]['success'] for i in need)
    unnecessary=[i for i,r in enumerate(first) if not r['needed']]
    return dict(n=len(first),first_success=sum(r['success'] for r in first),final_success=sum(r['success'] for r in second),needed=len(need),needed_final=necessary_final,first_intervention_success=sum(first[i]['success'] and first[i]['intervened'] for i in need),repaired_by_feedback=sum(not r['success'] and q['success'] for r,q in zip(first,second)),deliberate_no_intervention=sum(not first[i]['intervened'] and not second[i]['intervened'] and second[i]['success'] for i in unnecessary),unnecessary=len(unnecessary),pairs_both=sum(second[i]['success'] and second[i+1]['success'] for i in range(0,len(second),2)),understood_first=sum(r['understood'] for r in first),understood_second=sum(r['understood'] for r in second),**a)

def main(a):
    torch.manual_seed(SEED+131);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    train=paired(SEED+132,12,dev,dt);test=paired(SEED+133,10,dev,dt)
    physical=lesson(SEED+134,24,(1,2,4),dev,dt);physical_test=lesson(SEED+135,20,(1,2,4,5),dev,dt)
    # Exact continuity verification on attained student observation, chosen
    # plan, real external response, and next native observation.
    check=attempt(m,h,tuple(t[:2] for t in train))
    with torch.no_grad():
        s1,s2,_=attained(m,h,tuple(t[:2] for t in train),check)
        assert torch.isfinite(s1).all() and torch.isfinite(s2).all()
    before=assess_closed(m,h,test);history=[]
    for i in range(0,24,4):
        data=tuple(t[i:i+4] for t in train);phys=tuple(t[i:i+4] for t in physical);actual=attempt(m,h,data);capture={}
        def loss():
            value,metrics=combined(m,h,data,actual)
            pe,p,t=run(m,h,phys,True);p_loss=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(metrics,physical=float(p_loss.detach()))
            return value+p_loss+.25*ob
        d=opt.step(m,loss);d.update(capture);d['attempt']=actual;history.append(d);print('continuous',i,'first',sum(x['success'] for x in actual['first']),'after response',sum(x['success'] for x in actual['second']),'affinity loss',capture['whole_path_preference'],flush=True)
    teacher_readout_correction(m,h,physical)
    # One whole-trajectory finite correction on attained states, not a
    # character score target. Both actual outcome phases enter together.
    with torch.no_grad():
        states=[];all_data=[];rows=[];offset=0
        for i,step in enumerate(history):
            data=tuple(t[i*4:i*4+4] for t in train);actual=step['attempt']
            s1,s2,feedback=attained(m,h,data,actual)
            for state,world,rec in ((s1,data,actual['first']),(s2,feedback,actual['second'])):
                states.append(state);all_data.append(world)
                r=rows_for(m,world,rec)
                for x in r:x['i']+=offset
                rows.extend(r);offset+=len(state)
        stack=torch.cat(states);actual_data=tuple(torch.cat([d[j] for d in all_data],0) for j in range(5))
        fitted=finite_feedback(m,stack,actual_data,rows)
        ranked=finite_path_preference(m,stack,actual_data,rows)
        for k in list(opt.moments):
            if k in ('readout_W','extra_language.weight','tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or k.startswith(('observation_action.','future_readout.')):opt.moments.pop(k)
    after=assess_closed(m,h,test);retained=assess(m,h,physical_test)
    result=dict(stage='06b continuous outcome choice',seed=SEED+131,prior_course=a.resume.name,paired_teaching=12,new_pairs=10,first_and_second_real_interactions=48,physical_review=24,before=before,after=after,observation_retained=retained,same_native_state_feedback=True,actual_complete_path_preference=ranked,finite_feedback=fitted,records=history,seconds=time.perf_counter()-start,graduation_candidate_pass=after['final_success']>=18 and after['needed_final']>=.9*after['needed'] and after['deliberate_no_intervention']>=.9*after['unnecessary'] and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('continuous_goal_lesson.py','intervention_world_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py','action_coordinate_correction.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k not in ('first','second','trace_first','trace_feedback')},'after',{k:v for k,v in after.items() if k not in ('first','second','trace_first','trace_feedback')},'physical',retained['complete'],'whole preference',ranked,'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
