"""Corrective lesson: learn the external effect of partial and complete speech.
The same brain predicts useful actual movement and completion, and is taught
by virtual listener replays of its own and demonstrated possible utterances.
A teacher never supplies the held-out correct right-up expression.
"""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE
from developmental_curriculum import (SEED,DEMO,restore_course,lesson,run,assess,backgrounds,acquire_word,imitate_assess,teacher_readout_correction,expressive_sequence_decision_correction,solve_ridge)
from compositional_expression_lesson import scenes,observe,interact,intent,movement
from contextual_expression_lesson import scenes as rail_scenes,labels as rail_labels,observe as rail_observe,interact as rail_interact

def contribution(action,goal):
    return any(a!=0 and a==g for a,g in zip(action,goal)) and all(a==0 or a==g for a,g in zip(action,goal))

def examples(data,rail=False):
    # The lesson executes the actual listener with each proposed phrase,
    # to determine which direction contributes and whether it completes.
    rows=[];flip={'左':'右','右':'左','上':'下','下':'上'}
    if rail:
        words=rail_labels(data)
        goals=[movement(w,True) for w in words]
    else:
        words=[intent(float(x),float(y)) for x,y in zip(data[2],data[3])]
        goals=[movement(w,True) for w in words]
    for i,(word,goal) in enumerate(zip(words,goals)):
        if rail:
            phrases=[word,flip[word],'',word+word]
        else:
            x,y=word
            phrases=[x,y,flip[x],flip[y],word,word[::-1],flip[x]+y,x+flip[y],x+x,'']
        for text in dict.fromkeys(phrases):
            actual=movement(text,True)
            quality=contribution(actual,goal);complete=actual==goal
            # A preview can be an expression prefix or an explicit ending.
            # In both cases the movement of the proposed utterance is
            # measured; completion predicts sufficiency of the content.
            for stop in (False,True):
                if not stop and not text:continue
                rows.append(dict(scene=i,text=text,stop=stop,quality=quality,complete=complete,actual=actual,goal=goal))
    return rows

def feedback_states(m,states,rows):
    groups={}
    for r in rows:
        ids=m.encode(r['text'])+([0] if r['stop'] else [])
        groups.setdefault(len(ids),[]).append((r,ids))
    feats=[];targets=[];actual_rows=[]
    for length,group in groups.items():
        # The model previews selected real external events using the same
        # actual self-observation transitions. No target enters the preview.
        ix=torch.tensor([r['scene'] for r,_ in group],device=states.device)
        ids=torch.tensor([ids for _,ids in group],device=states.device)
        h=m.prospective_expression_state(states.index_select(0,ix),ids)
        feats.append(h[:,120:].flatten(1))
        targets.append(states.new_tensor([[float(r['quality']),float(r['complete'])] for r,_ in group]))
        actual_rows.extend(r for r,_ in group)
    return torch.cat(feats),torch.cat(targets),actual_rows

def effect_loss(m,states,rows):
    x,y,_=feedback_states(m,states,rows)
    return F.binary_cross_entropy_with_logits(x@m.tensor_expression_effect.flatten(1).T+m.expression_effect_bias,y)

@torch.no_grad()
def teach_effect_readout(m,new_state,new_rows,old_state,old_rows):
    x,y,_=feedback_states(m,new_state,new_rows)
    ox,oy,_=feedback_states(m,old_state,old_rows)
    x=torch.cat((x,ox));y=torch.cat((y,oy));x=torch.cat((x,torch.ones_like(x[:,:1])),1)
    prior=torch.cat((m.tensor_expression_effect.flatten(1).T,m.expression_effect_bias[None]),0)
    # A regularized finite correction on ACTUAL preview trajectories and
    # externally verified outcomes. Scale ridge to measured singular values.
    sv=torch.linalg.svdvals(x.double())
    relevant=sv[sv>sv[0]*1e-7];ridge=max(float(relevant.square().median())*.02,1e-7)
    upd=solve_ridge(x,4*y-2,prior,ridge)
    m.tensor_expression_effect.copy_(upd[:-1].T.reshape_as(m.tensor_expression_effect))
    m.expression_effect_bias.copy_(upd[-1])
    return dict(actual_replays=len(y),rank=len(relevant),ridge=ridge,finite_delta=float((upd-prior).norm()))

@torch.no_grad()
def forecast(m,h,data):
    ep=observe(m,h,data)
    x,y,replays=feedback_states(m,ep['state'],examples(data))
    pred=(x@m.tensor_expression_effect.flatten(1).T+m.expression_effect_bias).sigmoid()
    # Quality means positive useful correct movement (including a partial
    # correct contribution); completion requires both requested directions.
    bce=F.binary_cross_entropy(pred,y)
    records=[dict(**r,predicted=p.tolist()) for r,p in zip(replays,pred.cpu())]
    count_q=0;count_c=0;count=0
    for i in range(len(data[1])):
        group=[r for r in records if r['scene']==i and r['stop']]
        good=[r['predicted'][0] for r in group if r['quality']]
        bad=[r['predicted'][0] for r in group if not r['quality']]
        full=[r['predicted'][1] for r in group if r['complete']]
        unfinished=[r['predicted'][1] for r in group if not r['complete']]
        count_q+=min(good)>max(bad);count_c+=min(full)>max(unfinished);count+=1
    average={}
    for name,mask in [('useful',y[:,0]==1),('wrong',y[:,0]==0),('complete',y[:,1]==1),('incomplete',y[:,1]==0)]:
        average[name]=pred[mask].mean(0).tolist()
    return dict(n=count,quality_ranked=count_q,completion_ranked=count_c,bce=float(bce),average=average,records=records)

def main(a):
    torch.manual_seed(SEED+51);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    data=scenes(SEED+52,6,dev,dt,True);test=scenes(SEED+53,4,dev,dt,False)
    old=rail_scenes(SEED+54,9,dev,dt);physical=lesson(SEED+55,24,(1,2,4),dev,dt);physical_new=lesson(SEED+56,20,(1,2,4,5),dev,dt)
    words=['你','我','好','来','走','人']*2;prior=backgrounds(m,h,SEED+57,len(words))
    before=interact(m,h,test);forecast_before=forecast(m,h,test);history=[]
    for i in range(0,len(data[1]),3):
        current=tuple(x[i:i+3] for x in data);review=tuple(x[i:i+3] for x in old)
        own=interact(m,h,current);previous=rail_interact(m,h,review);j=(i//3)*2;ws=words[j:j+2];bs=prior[j:j+2];imit=imitate_assess(m,bs,ws);phys=tuple(x[(i//3)*4:(i//3)*4+4] for x in physical);capture={}
        def objective():
            ep=observe(m,h,current,True);re=rail_observe(m,h,review,True)
            losses=[]
            for k,rec in enumerate(own['actual']):
                out=rec['actual'];teacher=rec['intent']
                # Both legal expression orders receive actual teacher
                # demonstration under different independent placements.
                if (i+k)%2:teacher=teacher[::-1]
                v,_=m.learn_expression_loss(ep['state'][k:k+1],m.encode(teacher),out['ids'],semantic_success=rec['success'],actual_stopped=out['stopped'],actual_effect_quality=contribution(rec['listener'],rec['goal']));losses.append(v)
            replay=effect_loss(m,ep['state'],examples(current))
            oldreplay=effect_loss(m,re['state'],examples(review,True));previous_losses=[]
            for k,(w,rec) in enumerate(zip(rail_labels(review),previous['actual'])):
                out=rec['actual'];v,_=m.learn_expression_loss(re['state'][k:k+1],m.encode(w),out['ids'],semantic_success=rec['success'],actual_stopped=out['stopped']);previous_losses.append(v)
            pe,pred,truth=run(m,h,phys,True);p=(pred-truth).square().mean();ob=-torch.stack(pe['logp']).sum(0).mean()
            ie=acquire_word(m,bs,ws,teacher=True);il=[]
            for k,(w,rec) in enumerate(zip(ws,imit['actual'])):
                out=rec['actual'];v,_=m.learn_expression_loss(ie['state'][k:k+1],m.encode(w),out['ids'],semantic_success=out['answer']==w,actual_stopped=out['stopped']);il.append(v)
            capture.update(meaning=float(torch.stack(losses).mean().detach()),effect=float(replay.detach()),prior_effect=float(oldreplay.detach()),physical=float(p.detach()))
            return torch.stack(losses).mean()+replay+.6*oldreplay+.6*torch.stack(previous_losses).mean()+.4*torch.stack(il).mean()+p+.4*ob
        d=opt.step(m,objective);d.update(capture);d['actual']=own;d['prior']=previous;d['imit']=imit;history.append(d);print('feedback lesson',i,'actual',own['correct'],'feedback',capture,flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        ep=observe(m,h,data,True);re=rail_observe(m,h,old,True);ie=acquire_word(m,backgrounds(m,h,SEED+57,len(words)),words,True)
        # Demonstrate actual alternative order in a subset, not a fixed
        # output protocol. Both orders are judged by physical outcome.
        taught=[intent(float(x),float(y)) for x,y in zip(data[2],data[3])]
        commands=[w if i%2==0 else w[::-1] for i,w in enumerate(taught)]+rail_labels(old)+words
        expressive_sequence_decision_correction(m,torch.cat((ep['state'],re['state'],ie['state']),0),[m.encode(w) for w in commands])
        correction=teach_effect_readout(m,ep['state'],examples(data),re['state'],examples(old,True))
        for key in list(opt.moments):
            if key in ('readout_W','extra_language.weight','tensor_expression_effect','expression_effect_bias') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=interact(m,h,test);forecast_after=forecast(m,h,test)
    previous=rail_interact(m,h,rail_scenes(SEED+58,8,dev,dt));retained=assess(m,h,physical_new);im_after=imitate_assess(m,backgrounds(m,h,SEED+59,len(words)),words)
    result=dict(stage='04b partial consequence and completion',seed=SEED+51,prior_course=a.resume.name,teaching=18,prior_review=18,physical_review=24,imitation_review=12,before=before,after=after,forecast_before=forecast_before,forecast_after=forecast_after,actual_effect_fit=correction,prior_after=previous,observation_retained=retained,imitation_retained=im_after,records=history,seconds=time.perf_counter()-start,passed=after['correct']>=14 and after['held_out']>=3 and previous['correct']>=14 and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('compositional_feedback_lesson.py','compositional_expression_lesson.py','developmental_curriculum.py','native_runtime.py','evidence_relation.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['correct'],'after',after,'forecast before',forecast_before['quality_ranked'],forecast_before['completion_ranked'],'after',forecast_after['quality_ranked'],forecast_after['completion_ranked'],'fit',correction,'prior',previous['correct'],'physical',retained['complete'],'imitation',im_after['correct'],'passed',result['passed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
