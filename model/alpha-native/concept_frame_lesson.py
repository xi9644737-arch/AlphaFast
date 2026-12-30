"""Counterfactual framing lesson in the one goal-first brain.

The same actual object and desired world movement is paired with two
physically observable listener coordinate frames. The same verbal action
can cause an opposite world movement in a mirrored frame; a synonymous
utterance in the same frame preserves the effect. No answer word or goal
is available to autonomous planning. The external listener supplies actual
consequences after the student proposes a whole utterance.
"""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import SEED,DEMO,restore_course,lesson,run,assess,teacher_readout_correction
from goal_development_lesson import loss_for_experience,fit_world_goal_outcome

def paired(seed,n,device,dtype):
    g=torch.Generator().manual_seed(seed);sign=torch.tensor([-1,1]*(n//2)+[-1]*(n%2))
    sign=sign[torch.randperm(n,generator=g)]
    next_x=sign*(.2+.7*torch.rand(n,generator=g));next_y=torch.rand(n,generator=g)*1.2-.6
    velocity=torch.rand(n,2,generator=g)*1.4-.7
    current=torch.stack((next_x,next_y),1)-velocity
    current=current.repeat_interleave(2,0);velocity=velocity.repeat_interleave(2,0)
    frame=torch.tensor([1,-1]*n);total=len(frame);lens=torch.tensor([1+i%3 for i in range(total)],device=device)
    packet=torch.zeros(total,3,48,device=device,dtype=dtype)
    for idx,v in ((0,current[:,0]),(2,current[:,1]),(8,velocity[:,0]),(10,velocity[:,1]),(12,frame)):
        packet[:,:,idx]=v.to(device,dtype)[:,None]
    packet[:,:,4]=1 # visible horizontal rail
    return packet,lens,current.to(device,dtype),velocity.to(device,dtype),frame.to(device)

def goals(data):
    future=data[2]+data[3]
    return future,torch.stack((future[:,0].sign(),torch.zeros_like(future[:,0])),1)

def listener(text,stopped,frame):
    if not stopped:return (0,0)
    text=text.strip().rstrip('。！？.!?')
    if text in ('左','左边','向左','往左'):return (-int(frame),0)
    if text in ('右','右边','向右','往右'):return (int(frame),0)
    return (0,0)

def observe(m,h,data,teacher=False):
    return m.adaptive_observe(h.expand(len(data[1]),*h.shape[1:]),data[0],data[1],demonstration=DEMO if teacher else None)

@torch.no_grad()
def assess_pairs(m,h,data):
    ep=observe(m,h,data);out=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=3)
    future,desired=goals(data);records=[]
    # Explicitly check predicted effect of SAME expression across the two
    # frames, and the equivalent synonyms within each fixed frame.
    left=torch.tensor([m.encode('左')+[0]]*len(out),device=h.device)
    right=torch.tensor([m.encode('右')+[0]]*len(out),device=h.device)
    synonym=torch.tensor([m.encode('左边')+[0]]*len(out),device=h.device)
    forecasts=[]
    for ids in (left,right,synonym):
        final=m.prospective_expression_state(ep['state'],ids)
        forecasts.append(m.predict_actual_action_outcome(final,ep['state']).cpu().tolist())
    for i,a in enumerate(out):
        g=tuple(desired[i].tolist());frame=int(data[4][i]);actual=listener(a['answer'],a['stopped'],frame)
        records.append(dict(frame=frame,goal=g,actual=a,listener=actual,success=actual==g,forecast_left=forecasts[0][i],forecast_right=forecasts[1][i],forecast_synonym=forecasts[2][i],future=future[i].tolist(),current=data[2][i].tolist()))
    flip=stable=both=meaning=0
    for i in range(0,len(records),2):
        a,b=records[i:i+2];flip+=a['forecast_left'][0]<0 and b['forecast_left'][0]>0 and a['forecast_right'][0]>0 and b['forecast_right'][0]<0
        g1=a['actual'].get('goal');g2=b['actual'].get('goal')
        stable+=g1 is not None and g2 is not None and (g1[0]>0)==(g2[0]>0)==(a['goal'][0]>0)
        both+=a['success'] and b['success']
        meaning+=all((r['forecast_left'][0]>0)==(r['forecast_synonym'][0]>0) for r in (a,b))
    return dict(n=len(records),success=sum(r['success'] for r in records),pairs=len(records)//2,pair_success=both,goal_stable_correct=stable,word_effect_flip_correct=flip,synonym_direction_preserved=meaning,actual=records)

def replays(m,desired,frames,actual):
    rows=[]
    for i,(g,frame,record) in enumerate(zip(desired.tolist(),frames.tolist(),actual)):
        original=record['actual']
        candidates=[(text,0,True,m.encode(text)) for text in ('左','右','左边','右边','向左','向右','')]
        candidates.append((original['answer'],original.get('thoughts',0),original['stopped'],original['ids']))
        for alt in original.get('alternatives',[]):
            text=m.decode_bytes(alt['ids']).decode('utf8','replace')
            candidates.append((text,alt.get('thoughts',0),True,alt['ids']))
        used=set()
        for text,ticks,stop,base in candidates:
            key=tuple(base),ticks,stop
            if key in used:continue
            used.add(key);move=listener(text,stop,frame)
            rows.append(dict(i=i,text=text,ids=list(base)+([0] if stop else []),stop=stop,ticks=ticks,move=move,goal=g,success=move==tuple(g)))
    return rows

def main(a):
    torch.manual_seed(SEED+111);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    train=paired(SEED+112,12,dev,dt);test=paired(SEED+113,8,dev,dt)
    physical=lesson(SEED+114,24,(1,2,4),dev,dt);physical_test=lesson(SEED+115,20,(1,2,4,5),dev,dt)
    before=assess_pairs(m,h,test);history=[]
    for i in range(0,24,4):
        data=tuple(x[i:i+4] for x in train);phys=tuple(x[i:i+4] for x in physical)
        actual=assess_pairs(m,h,data);future,desired=goals(data);capture={}
        def objective():
            ep=observe(m,h,data,True);rows=replays(m,desired,data[4],actual['actual'])
            loss,metrics=loss_for_experience(m,ep['state'],future,desired,rows)
            pe,p,t=run(m,h,phys,True);p_loss=(p-t).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            capture.update(metrics,physical=float(p_loss.detach()),real_alternative_replays=len(rows))
            return loss+p_loss+.25*ob
        d=opt.step(m,objective);d.update(capture);d['attempt']=actual;history.append(d);print('frame lesson',i,'pair actual',actual['pair_success'],'feedback',capture,flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        ep=observe(m,h,train,True);future,desired=goals(train)
        actual=[rec for row in history for rec in row['attempt']['actual']]
        rows=replays(m,desired,train[4],actual)
        fitted=fit_world_goal_outcome(m,ep['state'],future,desired,rows)
        for key in list(opt.moments):
            if key in ('tensor_world_intent','world_intent_bias','tensor_expression_effect','expression_effect_bias') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=assess_pairs(m,h,test);retained=assess(m,h,physical_test)
    result=dict(stage='05c counterfactual concept and frame',seed=SEED+111,prior_course=a.resume.name,paired_teaching=12,paired_new=8,physical_review=24,before=before,after=after,observation_retained=retained,head_fit=fitted,records=history,seconds=time.perf_counter()-start,passed=after['pair_success']>=7 and after['word_effect_flip_correct']>=7 and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('concept_frame_lesson.py','goal_development_lesson.py','evidence_relation.py','native_runtime.py','developmental_curriculum.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'observation',retained['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
