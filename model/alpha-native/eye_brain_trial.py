"""Unified 480-state eye/brain comparison from the same Astra parent.
Teacher facts are revealed only after an actual free response. The official
checkpoint is never written, and the experiment retains the original outputs.
"""
import argparse,copy,hashlib,json,random,time
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from native_runtime import PRIVATE,load,respond
from evidence_relation import migrate_coupled_eye_brain

SEED=480120360


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def loss(model,h,rows):
    seq=[torch.tensor(model.encode(x['input']),device=h.device,dtype=torch.long) for x in rows]
    lengths=torch.tensor([len(q) for q in seq],device=h.device)
    ids=pad_sequence(seq,batch_first=True)
    _,s,_=model.advance_directions(model.direction(ids),lengths,h.expand(len(seq),-1),read=False)
    answers=[torch.tensor(model.encode(x['correct'])+[0],device=h.device,dtype=torch.long) for x in rows]
    ys=pad_sequence(answers,batch_first=True,padding_value=-100)
    lengths=torch.tensor([len(y)-1 for y in answers],device=h.device)
    feed=ys[:,:-1].clamp_min(0)
    if feed.shape[1]:
        _,_,trace=model.advance_directions(model.direction(feed)+model.action_delta,lengths,s,read=False)
        logits=torch.cat((model.read(s)[:,None],model.read(trace)),1)
    else:logits=model.read(s)[:,None]
    return torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),ys.reshape(-1),ignore_index=-100)


def actual(model,h,rows,limit=24):
    pred=respond(model,h,[x['input'] for x in rows],limit)
    return [dict(input=x['input'],truth=x['correct'],**y) for x,y in zip(rows,pred)]


def verify(model,h):
    with torch.no_grad():
        o1=model.direction(torch.tensor([[65]],device=h.device))[0,0][None]
        o2=model.direction(torch.tensor([[66]],device=h.device))[0,0][None]
        seen1=model.receive_eye(h,o1);seen2=model.receive_eye(h,o2)
        assert h.shape[-1]==480 and seen1.shape[-1]==480
        torch.testing.assert_close(seen1[:,120:],h[:,120:],atol=0.,rtol=0.)
        b1,_,_=model.couple_brain(seen1,transfer=1.);b2,_,_=model.couple_brain(seen2,transfer=1.)
        z1,_,_=model.couple_brain(seen1,transfer=0.);z2,_,_=model.couple_brain(seen2,transfer=0.)
        torch.testing.assert_close(z1[:,120:],z2[:,120:],atol=0.,rtol=0.)
        _,base,extra=model.split_field(h)
        changed=torch.cat((h[:,:120],base+.001,extra),-1)
        return dict(eye_difference=float((seen1[:,:120]-seen2[:,:120]).norm()),brain_difference=float((b1[:,120:]-b2[:,120:]).norm()),no_transmission_difference=float((z1[:,120:]-z2[:,120:]).norm()),brain_to_eye_difference=float((model.receive_eye(changed,o1)[:,:120]-seen1[:,:120]).norm()),internal_difference=float((model.think(b1)[:,120:]-b1[:,120:]).norm()))


def cases():
    # Independent teacher-verifiable conditions, new objects and operands.
    return [dict(input=q,correct=y) for q,y in [
       ('小邱在右边，小安在左边。小安在哪边？','左边'),
       ('小芬有绿球，小孟有黄球。小孟把黄球给小芬。绿球现在是谁的？','小芬'),
       ('书房的灯原本关闭。打开，再关掉。现在灯亮了吗？','没有'),
       ('柜子里有七个梨，再放进去两个。一共有几个梨？','九个梨'),
       ('九加四等于多少？','十三'),
       ('十一减三等于多少？','八'),
       ('青色杯子在右边，银色杯子在左边。把青色杯子移到左边。银色杯子在哪里？','左边'),
       ('17比9大吗？','是')]]


def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,h=load(a.parent,device=device);formal,fh=load(PRIVATE,device=device)
    new,nh=migrate_coupled_eye_brain(parent,h)
    data=json.loads(a.teacher.read_text(encoding='utf8'));assert len(data)==32
    hold=cases();assert not set(x['input'] for x in hold)&set(x['input'] for x in data)
    result={'seed':SEED,'state':{'eye':120,'brain':360,'language':0},'parent_sha256':digest(a.parent/'model.pt'),'teacher_count':len(data),'formal_before':actual(formal,fh,hold),'algebra':verify(new,nh),'systems':{}}
    for name,model,state in [('parent',copy.deepcopy(parent),h),('coupled',new,nh)]:
        opt=torch.optim.Adam(model.parameters(),lr=3e-4);before=actual(model,state,hold);training=[];start=time.perf_counter()
        for i in range(0,len(data),4):
            rows=data[i:i+4]
            # Teacher answers are not used by the free-response interface.
            observed=actual(model,state,rows,limit=20)
            opt.zero_grad(set_to_none=True);l=loss(model,state,rows);l.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):raise FloatingPointError('nonfinite gradient')
            grads={k:float(p.grad.norm()) for k,p in model.named_parameters() if p.grad is not None and (k.startswith('eye_') or k.startswith('brain_eye') or k.startswith('extra_') or k.startswith('transfer_control'))}
            opt.step();training.append(dict(observed=observed,loss=float(l.detach()),gradients=grads))
        if device=='cuda':torch.cuda.synchronize()
        after=actual(model,state,hold);elapsed=time.perf_counter()-start
        result['systems'][name]={'before':before,'after':after,'training':training,'seconds':elapsed,'parameters':sum(p.numel() for p in model.parameters())}
        if name=='coupled':
            result['trained_coupling']=verify(model,state)
            with torch.no_grad():
                e=model.receive_eye(state,model.direction(torch.tensor([[65]],device=device))[0,0][None]);tr=model.transfer_control(e).clamp(0,1)
                result['transfer_range']=[float(tr.min()),float(tr.max())]
        print(name,'before',[(x['answer'],x['stopped']) for x in before],'after',[(x['answer'],x['stopped']) for x in after], 'seconds',elapsed,flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('eye_brain_trial.py','evidence_relation.py','native_runtime.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    print('saved',a.out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');parser.add_argument('--teacher',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);main(parser.parse_args())
