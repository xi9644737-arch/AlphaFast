"""Fourth lesson: from single directions to composition of actual intents.
A crossing guide permits both axes. The listener executes a complete message
as physical movement; one-sign speech produces only one axis of the movement.
One correct two-sign composition is held out of teaching demonstrations.
"""
import argparse,json,time,importlib.util,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from native_runtime import PRIVATE,express_from_state
from evidence_relation import PhysicalObservationPacket
from developmental_curriculum import (SEED,DEMO,restore_course,lesson,run,assess,backgrounds,acquire_word,imitate_assess,teacher_readout_correction,expressive_sequence_decision_correction)
from contextual_expression_lesson import scenes as prior_scenes,labels as prior_labels,observe as prior_observe,interact as prior_interact

def scenes(seed,per,device,dtype,train):
    g=torch.Generator().manual_seed(seed)
    # The positive target "right up" is never demonstrated as a correct
    # composition during training. The constituent actions are known.
    quadrants=[(-1,-1),(-1,1),(1,-1)] if train else [(-1,-1),(-1,1),(1,-1),(1,1)]
    signs=torch.tensor(quadrants*per);signs=signs[torch.randperm(len(signs),generator=g)]
    xy=signs*(.15+.75*torch.rand(len(signs),2,generator=g))
    n=len(xy);lens=torch.tensor([1+i%3 for i in range(n)],device=device)
    packet=torch.zeros(n,3,48,device=device,dtype=dtype)
    packet[:,:,0]=xy[:,0].to(device)[:,None];packet[:,:,2]=xy[:,1].to(device)[:,None]
    # Actual crossing track has both horizontal and vertical components.
    packet[:,:,4]=1;packet[:,:,6]=1
    return packet,lens,xy[:,0].to(device,dtype),xy[:,1].to(device,dtype)
def intent(x,y):return ('左' if x<0 else '右')+('下' if y<0 else '上')
def movement(text,stopped):
    if not stopped:return (0,0)
    text=text.strip().rstrip('。！？.!?')
    table={'左':(-1,0),'右':(1,0),'上':(0,1),'下':(0,-1)}
    if not text or any(c not in table for c in text) or len(text)>2:return (0,0)
    if len(text)==2 and ((text[0] in '左右')==(text[1] in '左右')):return (0,0)
    return tuple(sum(table[c][i] for c in text) for i in range(2))
def observe(m,h,data,teacher=False):
    return m.adaptive_observe(h.expand(len(data[1]),*h.shape[1:]),data[0],data[1],demonstration=DEMO if teacher else None)
@torch.no_grad()
def interact(m,h,data):
    ep=observe(m,h,data)
    out=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=4)
    arr=[]
    for x,y,a in zip(data[2],data[3],out):
        x=float(x);y=float(y);goal=(-1 if x<0 else 1,-1 if y<0 else 1);act=movement(a['answer'],a['stopped'])
        arr.append(dict(x=x,y=y,intent=intent(x,y),goal=goal,actual=a,listener=act,success=act==goal,partial=(act[0]==goal[0] and act[1]==0) or (act[1]==goal[1] and act[0]==0)))
    return dict(n=len(arr),correct=sum(r['success'] for r in arr),taught_compositions=sum(r['success'] for r in arr if r['intent']!='右上'),held_out=sum(r['success'] for r in arr if r['intent']=='右上'),partial=sum(r['partial'] for r in arr),finished=sum(r['actual']['stopped'] for r in arr),ready=sum(r['actual']['acquisition_finished'] for r in arr),actual=arr)
def alternative_speech(x,y):
    word=intent(x,y)
    flip={'左':'右','右':'左','上':'下','下':'上'}
    return [('correct',word),('wrong',flip[word[0]]+word[1]),('partial',word[0]),('early_stop','')]
def forecast_replays(m,states,data,record=False):
    # Predict candidate consequences BEFORE exposing actual virtual listener
    # feedback. Each proposed utterance is physically replayed separately;
    # no hypothetical teacher label is supplied to the brain.
    variants=[]
    for i,(x,y) in enumerate(zip(data[2],data[3])):
        x=float(x);y=float(y);goal=(-1 if x<0 else 1,-1 if y<0 else 1)
        for kind,text in alternative_speech(x,y):
            ids=m.encode(text)+[0];variants.append((i,kind,text,ids,goal))
    total=[];rows=[]
    for length in sorted({len(r[3]) for r in variants}):
        group=[r for r in variants if len(r[3])==length]
        index=torch.tensor([r[0] for r in group],device=states.device)
        events=torch.tensor([r[3] for r in group],device=states.device)
        logits=m.predict_expression_effect(states.index_select(0,index),events)
        # The independently executed listener supplies correct physical effect.
        outcomes=[movement(r[2],True) for r in group]
        labels=states.new_tensor([[float(out==r[4])]*2 for out,r in zip(outcomes,group)])
        total.append(F.binary_cross_entropy_with_logits(logits,labels,reduction='sum'))
        if record:
            probs=logits.detach().sigmoid().cpu().tolist()
            for r,actual,l,prob in zip(group,outcomes,labels.cpu().tolist(),probs):rows.append(dict(scene=r[0],kind=r[1],utterance=r[2],actual_movement=actual,goal=r[4],actual=l,predicted=prob))
    loss=sum(total)/(2*len(variants))
    return loss,rows

@torch.no_grad()
def assess_forecast(m,h,data):
    ep=observe(m,h,data)
    loss,rows=forecast_replays(m,ep['state'],data,True)
    grouped={kind:[r for r in rows if r['kind']==kind] for kind in ('correct','wrong','partial','early_stop')}
    averages={kind:[sum(r['predicted'][k] for r in group)/len(group) for k in range(2)] for kind,group in grouped.items()}
    ranked=0;ranked_finished=0
    for scene in range(len(data[1])):
        a=[r for r in rows if r['scene']==scene];good=next(r for r in a if r['kind']=='correct');bad=[r for r in a if r['kind']!='correct']
        ranked+=all(good['predicted'][0]>b['predicted'][0] for b in bad);ranked_finished+=all(good['predicted'][1]>b['predicted'][1] for b in bad)
    return dict(count=len(rows),bce=float(loss),averages=averages,success_ranked=ranked,completion_ranked=ranked_finished,rows=rows)

def verify_acquisition(a,device):
    # Numerical identity check, not a new learning experiment.
    old_file=a.resume/'evidence_relation.py'
    spec=importlib.util.spec_from_file_location('previous_packet_reference',old_file)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    torch.manual_seed(SEED+70)
    values=torch.randn(9,5,48,device=device,dtype=torch.float64)
    lengths=torch.tensor([1,2,3,4,5,1,3,5,0],device=device);center=torch.tensor([0,1,0,2,4,0,1,2,0],device=device)
    radius=torch.tensor([0,1,2,0,3,0,1,4,0],device=device);precision=torch.arange(9,device=device)%3;active=torch.arange(9,device=device)%4!=0
    phase=torch.randn(9,24,device=device,dtype=torch.float64)
    gradients=[];results=[]
    for cls in (old.PhysicalObservationPacket,PhysicalObservationPacket):
        v=values.clone().requires_grad_();ph=phase.clone().requires_grad_();s=cls(v,lengths).acquire(center,radius,precision,active,ph)
        gradients.append(torch.autograd.grad((s.mean.square()+s.ordered_moment.square()).sum(),(v,ph)));results.append(s)
    for attr in ('mean','ordered_moment','sample_cost'):torch.testing.assert_close(getattr(results[0],attr),getattr(results[1],attr),rtol=1e-10,atol=1e-10)
    for x,y in zip(*gradients):torch.testing.assert_close(x,y,rtol=1e-10,atol=1e-10)
    return dict(max_mean_error=float((results[0].mean-results[1].mean).abs().max()),max_gradient_error=max(float((x-y).abs().max()) for x,y in zip(*gradients)))
def main(a):
    torch.manual_seed(SEED+41);torch.set_num_threads(1)
    m,h,opt=restore_course(a);start=time.perf_counter();dev=h.device;dt=h.dtype
    check=verify_acquisition(a,dev)
    training=scenes(SEED+42,6,dev,dt,True);test=scenes(SEED+43,4,dev,dt,False)
    old=prior_scenes(SEED+44,9,dev,dt)
    phys=lesson(SEED+45,24,(1,2,4),dev,dt);phys_new=lesson(SEED+46,20,(1,2,4,5),dev,dt)
    words=['你','我','好','来','走','人']*2;prior=backgrounds(m,h,SEED+47,len(words))
    before=interact(m,h,test);before_forecast=assess_forecast(m,h,test);history=[]
    for i in range(0,len(training[1]),3):
        data=tuple(x[i:i+3] for x in training);review=tuple(x[i:i+3] for x in old)
        actual=interact(m,h,data);past=prior_interact(m,h,review);j=(i//3)*2;ws=words[j:j+2];bs=prior[j:j+2];imit=imitate_assess(m,bs,ws);physical=tuple(x[(i//3)*4:(i//3)*4+4] for x in phys);capture={}
        def objective():
            ep=observe(m,h,data,True);meaning=[]
            for k,rec in enumerate(actual['actual']):
                out=rec['actual'];v,_=m.learn_expression_loss(ep['state'][k:k+1],m.encode(rec['intent']),out['ids'],semantic_success=rec['success'],actual_stopped=out['stopped']);meaning.append(v)
            replay,_=forecast_replays(m,ep['state'],data)
            re=prior_observe(m,h,review,True);prior_losses=[]
            for k,(word,rec) in enumerate(zip(prior_labels(review),past['actual'])):
                out=rec['actual'];v,_=m.learn_expression_loss(re['state'][k:k+1],m.encode(word),out['ids'],semantic_success=rec['success'],actual_stopped=out['stopped']);prior_losses.append(v)
            pe,p,t=run(m,h,physical,True);pl=(p-t).square().mean();observed=-torch.stack(pe['logp']).sum(0).mean()
            ie=acquire_word(m,bs,ws,teacher=True);il=[]
            for k,(word,rec) in enumerate(zip(ws,imit['actual'])):
                out=rec['actual'];v,_=m.learn_expression_loss(ie['state'][k:k+1],m.encode(word),out['ids'],semantic_success=out['answer']==word,actual_stopped=out['stopped']);il.append(v)
            capture.update(meaning=float(torch.stack(meaning).mean().detach()),replay=float(replay.detach()),prior=float(torch.stack(prior_losses).mean().detach()),physical=float(pl.detach()))
            return torch.stack(meaning).mean()+.6*replay+.5*torch.stack(prior_losses).mean()+.4*torch.stack(il).mean()+pl+.4*observed
        d=opt.step(m,objective);d.update(capture);d['actual']=actual;d['prior_expression']=past;d['imitation']=imit;history.append(d);print('composition',i,'actual',actual['correct'],'feedback',capture,flush=True)
    teacher_readout_correction(m,h,phys)
    with torch.no_grad():
        ep=observe(m,h,training,True);re=prior_observe(m,h,old,True);ie=acquire_word(m,backgrounds(m,h,SEED+47,len(words)),words,teacher=True)
        commands=[intent(float(x),float(y)) for x,y in zip(training[2],training[3])]+prior_labels(old)+words
        expressive_sequence_decision_correction(m,torch.cat((ep['state'],re['state'],ie['state']),0),[m.encode(word) for word in commands])
        for key in list(opt.moments):
            if key in ('readout_W','extra_language.weight') or key.startswith(('observation_action.','future_readout.')):opt.moments.pop(key)
    after=interact(m,h,test);after_forecast=assess_forecast(m,h,test)
    prior_after=prior_interact(m,h,prior_scenes(SEED+48,8,dev,dt));retained=assess(m,h,phys_new)
    im_after=imitate_assess(m,backgrounds(m,h,SEED+49,len(words)),words)
    result=dict(stage='04a composite direction and consequence prediction',seed=SEED+41,prior_course=a.resume.name,teacher_combinations=18,teacher_prior=18,physical_review=24,imitation_review=12,held_out_intention='右上',before=before,after=after,forecast_before=before_forecast,forecast_after=after_forecast,prior_after=prior_after,observation_retained=retained,imitation_retained=im_after,physical_acquisition_equivalence=check,records=history,seconds=time.perf_counter()-start,passed=after['correct']>=14 and after['held_out']>=3 and prior_after['correct']>=14 and retained['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('compositional_expression_lesson.py','contextual_expression_lesson.py','developmental_curriculum.py','native_runtime.py','evidence_relation.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['correct'],'after',after,'forecast before',before_forecast['success_ranked'],before_forecast['completion_ranked'],'after',after_forecast['success_ranked'],after_forecast['completion_ranked'],'prior',prior_after['correct'],'physical',retained['complete'],'imitation',im_after['correct'],'passed',result['passed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
