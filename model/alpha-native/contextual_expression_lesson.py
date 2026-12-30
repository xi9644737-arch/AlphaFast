"""A second grounded intent: the same object on differently oriented rails.
The visible rail vector changes the physical movement requested; only the
external listener interprets the learner's actual communication.
"""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import (SEED,DEMO,restore_course,lesson,run,assess,backgrounds,acquire_word,imitate_assess,teacher_readout_correction,expressive_state_decision_correction)

def scenes(seed,pairs,device,dtype,legacy=False):
    g=torch.Generator().manual_seed(seed)
    signs=torch.tensor([[-1,-1],[-1,1],[1,-1],[1,1]]*(pairs//4)+[[-1,1]]*(pairs%4))
    signs=signs[torch.randperm(pairs,generator=g)]
    xy=signs*(.15+.75*torch.rand(pairs,2,generator=g))
    if legacy:axis=torch.full((pairs,),-1,dtype=torch.long)
    else:xy=xy.repeat_interleave(2,dim=0);axis=torch.tensor([0,1]*pairs)
    n=len(xy);lens=torch.tensor([1+i%3 for i in range(n)],device=device)
    packet=torch.zeros(n,3,48,device=device,dtype=dtype)
    packet[:,:,0]=xy[:,0].to(device)[:,None];packet[:,:,2]=xy[:,1].to(device)[:,None]
    # Physical rail has horizontal/vertical components. No word/label in input.
    packet[:,:,4]=(axis==0).to(device,dtype)[:,None];packet[:,:,6]=(axis==1).to(device,dtype)[:,None]
    return packet,lens,xy[:,0].to(device,dtype),xy[:,1].to(device,dtype),axis.to(device)

def labels(data):
    return [('下' if float(y)<0 else '上') if int(a)==1 else ('左' if float(x)<0 else '右') for x,y,a in zip(data[2],data[3],data[4])]

def listener(out):
    if not out['stopped']:return (0,0)
    text=out['answer'].strip().rstrip('。！？.!?')
    for aliases,action in [(('左','左边','向左','往左','在左边'),(-1,0)),(('右','右边','向右','往右','在右边'),(1,0)),(('上','上面','向上','往上','在上面'),(0,1)),(('下','下面','向下','往下','在下面'),(0,-1))]:
        if text in aliases:return action
    return (0,0)

def observe(m,h,data,teacher=False):
    return m.adaptive_observe(h.expand(len(data[1]),*h.shape[1:]),data[0],data[1],demonstration=DEMO if teacher else None)

@torch.no_grad()
def interact(m,h,data):
    ep=observe(m,h,data)
    answers=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=3)
    records=[]
    for x,y,a,answer in zip(data[2],data[3],data[4],answers):
        goal=(0,-1 if float(y)<0 else 1) if int(a)==1 else (-1 if float(x)<0 else 1,0)
        move=listener(answer)
        records.append(dict(x=float(x),y=float(y),rail=int(a),actual=answer,listener_movement=move,goal=goal,success=bool(move==goal)))
    return dict(n=len(records),correct=sum(r['success'] for r in records),horizontal=sum(r['success'] for r in records if r['rail']==0),vertical=sum(r['success'] for r in records if r['rail']==1),complete_pairs=sum(records[i]['success'] and records[i+1]['success'] for i in range(0,len(records)-1,2)) if all(r['rail']>=0 for r in records) else None,ready=sum(r['actual']['acquisition_finished'] for r in records),finished=sum(r['actual']['stopped'] for r in records),actual=records)

def main(a):
    torch.manual_seed(SEED+31);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter()
    dev=h.device;dt=h.dtype
    train=scenes(SEED+32,12,dev,dt);legacy=scenes(SEED+33,8,dev,dt,True)
    test=scenes(SEED+34,8,dev,dt);old_test=scenes(SEED+35,16,dev,dt,True)
    physical=lesson(SEED+36,24,(1,2,4),dev,dt);physical_new=lesson(SEED+37,20,(1,2,4,5),dev,dt)
    words=['你','我','好','来','走','人']*2;prior=backgrounds(m,h,SEED+38,len(words))
    before=interact(m,h,test);old_before=interact(m,h,old_test)
    # Independent preview batching must agree with the exact individual
    # evaluation, using actual attained states and all legal candidates.
    with torch.no_grad():
        from actual_decision import prefix_legal
        states=observe(m,h,tuple(x[:2] for x in test))['state']
        legal,complete=prefix_legal(m,[])
        candidates=list(dict.fromkeys([int(k) for k in legal if k!=0]+([0] if complete else [])))
        assert m.choose_expression_batch(states,[candidates,candidates])==[m.choose_expression(state[None],candidates) for state in states]
    history=[]
    for i in range(0,len(train[1]),4):
        data=tuple(x[i:i+4] for x in train)
        if i<16:
            j=(i//4)*2;data=tuple(torch.cat((x,y[j:j+2]),0) for x,y in zip(data,legacy))
        actual=interact(m,h,data);j=(i//4)*2;ws=words[j:j+2];bs=prior[j:j+2]
        im=imitate_assess(m,bs,ws);phys=tuple(x[i:i+4] for x in physical);capture={}
        def objective():
            ep=observe(m,h,data,True);meaning=[]
            for k,(word,real) in enumerate(zip(labels(data),actual['actual'])):
                out=real['actual'];v,_=m.learn_expression_loss(ep['state'][k:k+1],m.encode(word),out['ids'],semantic_success=real['success'],actual_stopped=out['stopped']);meaning.append(v)
            pe,pred,truth=run(m,h,phys,True);physical_loss=(pred-truth).square().mean();observe_loss=-torch.stack(pe['logp']).sum(0).mean()
            ie=acquire_word(m,bs,ws,teacher=True);review=[]
            for k,(word,real) in enumerate(zip(ws,im['actual'])):
                out=real['actual'];v,_=m.learn_expression_loss(ie['state'][k:k+1],m.encode(word),out['ids'],semantic_success=out['answer']==word,actual_stopped=out['stopped']);review.append(v)
            capture.update(meaning=float(torch.stack(meaning).mean().detach()),physical=float(physical_loss.detach()),imitation=float(torch.stack(review).mean().detach()))
            return torch.stack(meaning).mean()+.5*torch.stack(review).mean()+physical_loss+.4*observe_loss
        d=opt.step(m,objective);d.update(capture);d['actual_communication']=actual;d['imitation_attempt']=im;history.append(d)
        print('rail',i,'actual',actual['correct'],'feedback',capture,flush=True)
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        ep=observe(m,h,train,True);old=observe(m,h,legacy,True);prior=backgrounds(m,h,SEED+38,len(words));ie=acquire_word(m,prior,words,teacher=True)
        chosen=labels(train)+labels(legacy)+words
        expressive_state_decision_correction(m,torch.cat((ep['state'],old['state'],ie['state']),0),torch.tensor([m.encode(w)[0] for w in chosen],device=dev))
        for key in list(opt.moments):
            if key in ('readout_W','extra_language.weight') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=interact(m,h,test);old_after=interact(m,h,old_test);retained=assess(m,h,physical_new)
    imitation=imitate_assess(m,backgrounds(m,h,SEED+39,len(words)),words)
    passed=after['correct']>=14 and after['complete_pairs']>=6 and old_after['correct']>=14 and retained['complete']>=18
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(stage='03b contextual direction and actual rail geometry',seed=SEED+31,prior_course=a.resume.name,paired_teaching=12,legacy_teaching=8,physical_review=24,imitation_review=12,initial=before,after=after,legacy_before=old_before,legacy_after=old_after,observation_retained=retained,imitation_retained=imitation,passed=passed,parallel_preview_equal=True,records=history,seconds=time.perf_counter()-start)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('contextual_expression_lesson.py','grounded_expression_lesson.py','developmental_curriculum.py','native_runtime.py','evidence_relation.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['correct'],'after',after,'legacy',old_before['correct'],old_after['correct'],'physical',retained['complete'],'imitation',imitation['correct'],'passed',passed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
