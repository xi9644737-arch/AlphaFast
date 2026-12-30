"""One grounded preschool communication lesson in the continuing Alpha field.

A virtual listener moves toward the location described by Alpha's actual
expression. The required side is not supplied to the policy. Its independent
physical position determines success only after the listener acts. The
listener recognizes alternative valid utterances; glyph equality is not
the semantic reward. The environment is outside the model/codec.
"""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import (
    SEED,DEMO,restore_course,lesson,run,assess,backgrounds,acquire_word,
    imitate_assess,teacher_readout_correction,expressive_state_decision_correction
)

def scene(seed,n,device,dtype):
    g=torch.Generator().manual_seed(seed)
    side=torch.tensor([-1,1]*(n//2)+[-1]*(n%2))
    side=side[torch.randperm(n,generator=g)]
    x=side*(.15+.75*torch.rand(n,generator=g))
    y=torch.rand(n,generator=g)*1.6-.8
    lengths=torch.tensor([1+int(i%3) for i in range(n)],device=device)
    data=torch.zeros(n,3,48,device=device,dtype=dtype)
    data[:,:,0]=x.to(device)[:,None]
    data[:,:,2]=y.to(device)[:,None]
    return data,lengths,x.to(device,dtype),y.to(device,dtype)

def teacher_words(data):
    return ['左' if float(x)<0 else '右' for x in data[2]]

def external_listener(text,finished):
    # A deterministic external partner, NOT a model component. It executes a
    # recognized expression when the speaker finishes; many phrasings can
    # lead to the same physical movement, with ambiguous speech rejected.
    clean=text.strip().rstrip('。！？.!?')
    if not finished:return 0
    if clean in ('左','左边','向左','往左','在左边'):return -1
    if clean in ('右','右边','向右','往右','在右边'):return 1
    return 0

def observe(m,h,data,teacher=False):
    packet,lens,_,_=data
    states=h.expand(len(lens),*h.shape[1:])
    return m.adaptive_observe(states,packet,lens,demonstration=DEMO if teacher else None)

@torch.no_grad()
def interaction(m,h,data):
    ep=observe(m,h,data)
    output=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=3)
    records=[]
    for x,y,answer in zip(data[2],data[3],output):
        target=-1 if float(x)<0 else 1
        movement=external_listener(answer['answer'],answer['stopped'])
        records.append(dict(x=float(x),irrelevant_y=float(y),actual=answer,listener_movement=movement,target_side=target,success=bool(movement==target)))
    return dict(n=len(records),success=sum(r['success'] for r in records),ready=sum(r['actual']['acquisition_finished'] for r in records),finished=sum(r['actual']['stopped'] for r in records),actual=records)

def main(a):
    torch.manual_seed(SEED+21);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter()
    device=h.device;dtype=h.dtype
    teachings=scene(SEED+22,24,device,dtype)
    unseen=scene(SEED+23,16,device,dtype)
    physical=lesson(SEED+24,24,(1,2,4),device,dtype)
    physical_new=lesson(SEED+25,20,(1,2,4,5),device,dtype)
    words=['你','我','好','来','走','人']*2
    prior=backgrounds(m,h,SEED+26,len(words))
    initial=interaction(m,h,unseen);history=[]
    for i in range(0,24,4):
        data=tuple(t[i:i+4] for t in teachings)
        verified=interaction(m,h,data);j=(i//4)*2
        ws=words[j:j+2];bs=prior[j:j+2];imitated=imitate_assess(m,bs,ws)
        phys=tuple(t[i:i+4] for t in physical);phys_attempt=assess(m,h,phys)
        capture={}
        def objective():
            ep=observe(m,h,data,teacher=True)
            learned=[]
            for k,(teacher,real) in enumerate(zip(teacher_words(data),verified['actual'])):
                answer=real['actual']
                loss,detail=m.learn_expression_loss(ep['state'][k:k+1],m.encode(teacher),answer['ids'],semantic_success=real['success'],actual_stopped=answer['stopped'])
                learned.append(loss)
            pe,forecast,truth=run(m,h,phys,True)
            physical_error=(forecast-truth).square().mean()
            observation_loss=-torch.stack(pe['logp']).sum(0).mean()
            ie=acquire_word(m,bs,ws,teacher=True)
            review=[]
            for k,(word,real) in enumerate(zip(ws,imitated['actual'])):
                out=real['actual'];l,_=m.learn_expression_loss(ie['state'][k:k+1],m.encode(word),out['ids'],semantic_success=out['answer']==word,actual_stopped=out['stopped']);review.append(l)
            capture.update(meaning=float(torch.stack(learned).mean().detach()),observation=float(physical_error.detach()),imitation=float(torch.stack(review).mean().detach()))
            return torch.stack(learned).mean()+.5*torch.stack(review).mean()+physical_error+.4*observation_loss
        update=opt.step(m,objective);update.update(capture);update['actual_communication']=verified;update['actual_imitation']=imitated;update['physical_attempt']=phys_attempt;history.append(update)
        print('grounded lesson',i,'listener success',verified['success'],'feedback',capture,flush=True)
    # Compute one joint finite correction from actual teacher demonstration
    # trajectories of both communication and prior imitation. Preserve the
    # physical input map exactly under this change, not internal geometry.
    teacher_readout_correction(m,h,physical)
    with torch.no_grad():
        ep=observe(m,h,teachings,True)
        prior=backgrounds(m,h,SEED+26,len(words))
        ie=acquire_word(m,prior,words,teacher=True)
        chosen=teacher_words(teachings)+words
        targets=torch.tensor([m.encode(w)[0] for w in chosen],dtype=torch.long,device=device)
        expressive_state_decision_correction(m,torch.cat((ep['state'],ie['state']),0),targets)
        for key in list(opt.moments):
            if key in ('readout_W','extra_language.weight') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=interaction(m,h,unseen)
    retained=assess(m,h,physical_new)
    imitation=imitate_assess(m,backgrounds(m,h,SEED+27,len(words)),words)
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(stage='03a contextual expression co-taught with imitation',seed=SEED+21,prior_course=a.resume.name,teaching_scenes=24,independent_new_scenes=16,physical_review=24,imitation_review=12,initial=initial,after=after,observation_retained=retained,imitation_retained=imitation,passed=after['success']>=14 and retained['complete']>=18,records=history,seconds=time.perf_counter()-start,listener_is_external=True)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('grounded_expression_lesson.py','developmental_curriculum.py','native_runtime.py','evidence_relation.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('initial',initial['success'],'after',after,'physical',{k:v for k,v in retained.items() if k!='actual'},'imitation',imitation['correct'],'passed',result['passed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
