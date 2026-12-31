"""Common-coordinate futures: natural development, desired future, and
intervened future. A virtual listener drifts independently, then may respond
to the brain's entire expression. The brain may deliberately not intervene.
No phrase template or desired action enters the autonomous policy.
"""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import (SEED,DEMO,restore_course,lesson,run,assess,teacher_readout_correction,solve_ridge)

def scene(seed,n,device,dtype):
    g=torch.Generator().manual_seed(seed)
    natural=torch.rand(n,2,generator=g)*.6-.3
    velocity=torch.rand(n,2,generator=g)*.5-.25
    current=natural-velocity
    moves=torch.tensor([[0,0],[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]],dtype=torch.float32)
    indices=torch.tensor([0 if i%4==0 else 1+(i%8) for i in range(n)])
    indices=indices[torch.randperm(n,generator=g)];target=natural+.45*moves[indices]
    lens=torch.tensor([1+i%3 for i in range(n)],device=device)
    packet=torch.zeros(n,3,48,device=device,dtype=dtype)
    for index,vector in ((0,current),(8,velocity),(14,target)):
        packet[:,:,index]=vector[:,0].to(device,dtype)[:,None];packet[:,:,index+2]=vector[:,1].to(device,dtype)[:,None]
    packet[:,:,4]=1;packet[:,:,6]=1
    # Only visible physical current position, velocity and destination
    # come in; no intended action, target word or natural future is supplied.
    return packet,lens,current.to(device,dtype),velocity.to(device,dtype),target.to(device,dtype)
def natural(data):return data[2]+data[3]
def listener(text,finished,intervened):
    # Outside the brain: virtual partner executes the content it understands.
    if not intervened:return (0.,0.),False
    if not finished:return (0.,0.),False
    text=text.strip().rstrip('。！？.!?')
    aliases={'左边':'左','右边':'右','上面':'上','下面':'下','往左':'左','向左':'左','往右':'右','向右':'右','向上':'上','向下':'下'}
    text=aliases.get(text,text)
    d={'左':(-.45,0.),'右':(.45,0.),'上':(0.,.45),'下':(0.,-.45)}
    if not text or len(text)>2 or any(c not in d for c in text):return (0.,0.),False
    if len(text)==2 and ((text[0] in '左右')==(text[1] in '左右')):return (0.,0.),False
    return tuple(sum(d[c][i] for c in text) for i in range(2)),True
def appropriate(delta):
    x,y=delta
    return ('左' if x<-.2 else '右' if x>.2 else '')+('下' if y<-.2 else '上' if y>.2 else '')
def observe(m,h,data,teacher=False):
    return m.adaptive_observe(h.expand(len(data[1]),*h.shape[1:]),data[0],data[1],demonstration=DEMO if teacher else None)

@torch.no_grad()
def actual_interaction(m,h,data):
    ep=observe(m,h,data);out=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=3)
    base=natural(data);goal=data[4];records=[]
    for i,answer in enumerate(out):
        intervened=bool(answer.get('intervened',answer['answer']))
        delta,understood=listener(answer['answer'],answer['stopped'],intervened)
        final=base[i]+base.new_tensor(delta);success=bool((final-goal[i]).abs().max()<1e-5)
        needed=bool((goal[i]-base[i]).abs().max()>.2)
        records.append(dict(natural=base[i].tolist(),target=goal[i].tolist(),actual=answer,actual_reaction_delta=delta,understood=understood,actual_final=final.tolist(),success=success,needed=needed,intervened=intervened,desired=appropriate((goal[i]-base[i]).tolist())))
    forecasts=[r for r in records if r['actual'].get('forecast') is not None]
    def mae(key,truth):
        pairs=[(r['actual'].get(key),r[truth]) for r in forecasts if r['actual'].get(key) is not None]
        return sum(sum(abs(x-y) for x,y in zip(p,q))/2 for p,q in pairs)/max(1,len(pairs))
    return dict(n=len(records),success=sum(r['success'] for r in records),natural_cases=sum(not r['needed'] for r in records),correctly_no_intervention=sum(not r['needed'] and not r['intervened'] and r['success'] for r in records),needed_cases=sum(r['needed'] for r in records),correct_intervention=sum(r['needed'] and r['intervened'] and r['success'] for r in records),unnecessary_intervention=sum(not r['needed'] and r['intervened'] for r in records),understood=sum(r['understood'] for r in records),world_mae=mae('world','natural'),goal_mae=mae('goal','target'),effect_mae=mae('effect','actual_reaction_delta'),final_mae=mae('forecast','actual_final'),actual=records)

def rows_for(m,data,actual):
    base=natural(data);goals=data[4];rows=[]
    for i,rec in enumerate(actual):
        # Whole expressions only. The virtual partner's actual movement
        # resulting from each replay is the consequence target.
        teacher=appropriate((goals[i]-base[i]).tolist())
        choices=['',teacher,'左','右','上','下','左上','右上','左下','右下']
        if teacher and len(teacher)==2:choices.append(teacher[::-1])
        if teacher and len(teacher)==1:choices.append({'左':'左边','右':'右边','上':'上面','下':'下面'}[teacher])
        candidates=[(text,m.encode(text),0,True,bool(text)) for text in dict.fromkeys(choices)]
        out=rec['actual'];candidates.append((out['answer'],out['ids'],out.get('thoughts',0),out['stopped'],out.get('intervened',bool(out['answer']))))
        for alt in out.get('alternatives',[]):
            text=m.decode_bytes(alt['ids']).decode('utf8','replace')
            candidates.append((text,alt['ids'],alt.get('thoughts',0),True,alt.get('intervened',bool(alt['ids']))))
        seen=set()
        for text,ids,ticks,stop,intervened in candidates:
            k=(tuple(ids),ticks,stop,intervened)
            if k in seen:continue
            seen.add(k)
            move,understood=listener(text,stop,intervened)
            final=base[i]+base.new_tensor(move)
            success=bool((final-goals[i]).abs().max()<1e-5)
            events=list(ids)+([0] if stop and intervened else [])
            rows.append(dict(i=i,ids=events,ticks=ticks,text=text,move=move,understood=understood,success=success,intervened=intervened))
    return rows

def replay(m,states,rows):
    groups={}
    for r in rows:groups.setdefault((len(r['ids']),r['ticks']),[]).append(r)
    start=[];end=[];movement=[];response=[];index=[];acted=[]
    for (length,thoughts),items in groups.items():
        ix=torch.tensor([r['i'] for r in items],device=states.device);root=states.index_select(0,ix)
        for _ in range(thoughts):root=m.think(root)
        ids=torch.tensor([r['ids'] for r in items],device=states.device,dtype=torch.long).reshape(len(items),length)
        after=m.prospective_expression_state(root,ids) if length else root
        start.append(root);end.append(after);movement.append(states.new_tensor([r['move'] for r in items]));response.append(states.new_tensor([[float(r['understood']),float(r['success'])] for r in items]));index.append(ix);acted.append(states.new_tensor([float(r['intervened']) for r in items]))
    return torch.cat(start),torch.cat(end),torch.cat(movement),torch.cat(response),torch.cat(index),torch.cat(acted)

def objective(m,state,data,rows):
    actual_base=natural(data);actual_goal=data[4];world,goal=m.world_intent_prediction(state)
    root,after,move,response,index,acted=replay(m,state,rows)
    predicted=m.predict_actual_action_outcome(after,root)
    final=world.index_select(0,index)+predicted
    actual_final=actual_base.index_select(0,index)+move
    response_logits=torch.einsum('bixyz,kixyz->bk',after[:,120:],m.tensor_expression_effect)+m.expression_effect_bias
    world_loss=(world-actual_base).square().mean();goal_loss=(goal-actual_goal).square().mean()
    intervention_loss=(final-actual_final).square().mean();movement_loss=(predicted-move).square().mean()
    response_loss=F.binary_cross_entropy_with_logits(response_logits,response)
    loss=world_loss+goal_loss+intervention_loss+movement_loss+.25*response_loss
    return loss,dict(world=float(world_loss.detach()),goal=float(goal_loss.detach()),intervention=float(intervention_loss.detach()),actual_delta=float(movement_loss.detach()),response=float(response_loss.detach()))

@torch.no_grad()
def finite_feedback(m,state,data,rows):
    root,after,move,response,index,acted=replay(m,state,rows)
    def features(h):return torch.cat((h,torch.ones_like(h[:,:1])),1)
    x=features(state[:,120:].flatten(1));z=features((after[:,120:]-root[:,120:]).flatten(1));u=features(after[:,120:].flatten(1))
    changes=[]
    for i,(a,b) in enumerate(((x,natural(data)),(x,torch.atanh(data[4].clamp(-.97,.97))),(z,2*torch.atanh((move/2).clamp(-.97,.97))))):
        prior=torch.cat((m.tensor_world_intent[i].flatten(1).T,m.world_intent_bias[i][None]),0)
        sv=torch.linalg.svdvals(a.double());used=sv[sv>sv[0]*1e-7]
        ridge=max(float(used.square().median())*.05,1e-5)
        updated=solve_ridge(a,b,prior,ridge)
        m.tensor_world_intent[i].copy_(updated[:-1].T.reshape_as(m.tensor_world_intent[i]));m.world_intent_bias[i].copy_(updated[-1])
        changes.append(dict(role=i,rank=len(used),ridge=ridge,delta=float((updated-prior).norm())))
    old=torch.cat((m.tensor_expression_effect.flatten(1).T,m.expression_effect_bias[None]),0)
    new=solve_ridge(u,response*4-2,old,.002)
    m.tensor_expression_effect.copy_(new[:-1].T.reshape_as(m.tensor_expression_effect));m.expression_effect_bias.copy_(new[-1])
    return changes

def main(a):
    torch.manual_seed(SEED+121);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    for k in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias'):opt.moments.pop(k,None)
    teaching=scene(SEED+122,32,dev,dt);test=scene(SEED+123,20,dev,dt)
    physical=lesson(SEED+124,32,(1,2,4),dev,dt);physical_new=lesson(SEED+125,20,(1,2,4,5),dev,dt)
    before=actual_interaction(m,h,test);history=[]
    for i in range(0,32,4):
        data=tuple(x[i:i+4] for x in teaching);phys=tuple(x[i:i+4] for x in physical)
        actual=actual_interaction(m,h,data);capture={}
        def obj():
            ep=observe(m,h,data,True);rows=rows_for(m,data,actual['actual'])
            loss,metrics=objective(m,ep['state'],data,rows)
            pe,p,t=run(m,h,phys,True);physical_loss=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(metrics,physical=float(physical_loss.detach()),real_replays=len(rows))
            return loss+physical_loss+.25*ob
        d=opt.step(m,obj);d.update(capture);d['student_actual']=actual;history.append(d);print('intervention lesson',i,'success',actual['success'],'natural',actual['correctly_no_intervention'],'feedback',capture,flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        ep=observe(m,h,teaching,True);rows=rows_for(m,teaching,[r for d in history for r in d['student_actual']['actual']])
        corrected=finite_feedback(m,ep['state'],teaching,rows)
        for k in list(opt.moments):
            if k in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or k.startswith(('observation_action.','future_readout.')):opt.moments.pop(k)
    after=actual_interaction(m,h,test);retained=assess(m,h,physical_new)
    result=dict(stage='06a natural and intervened future',seed=SEED+121,prior_course=a.resume.name,teaching_scenes=32,independent_new=20,physical_review=32,real_replays=len(rows),before=before,after=after,observation_retained=retained,finite_correction=corrected,records=history,seconds=time.perf_counter()-start,passed=after['success']>=18 and after['correctly_no_intervention']>=4 and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('intervention_world_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py','action_coordinate_correction.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'physical',retained['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
