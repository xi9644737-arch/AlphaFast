"""Two jointly changed mechanisms: shared outcome constraints and low-rank
coupling. Groups are teacher-verified relation families, not inference roles.
"""
import argparse,copy,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from native_runtime import PRIVATE,load,respond
from evidence_relation import migrate_coupled_eye_brain
from eye_brain_trial import actual

SEED=480120361
# The given teacher explicitly distinguished these real kinds of relations.
# No sample address, group marker, answer or rule is supplied in inference.
GROUPS=[range(0,4),range(4,8),range(8,16),range(16,22),range(22,25),range(25,29),range(29,32)]


def question_states(model,h,rows):
    seq=[torch.tensor(model.encode(x['input']),device=h.device) for x in rows]
    lengths=torch.tensor([len(x) for x in seq],device=h.device)
    ids=pad_sequence(seq,batch_first=True)
    o=model.direction(ids);state=h.expand(len(seq),*h.shape[1:]);total=o.new_zeros(());count=o.new_zeros(())
    for j in range(o.shape[1]):
        nxt,gate=model.advance_with_gate(state,o[:,j]);valid=(lengths>j)[:,None]
        state=torch.where(valid.reshape(state.shape[0],*([1]*(state.ndim-1))),nxt,state);total=total+(gate*valid).sum();count=count+valid.sum()*gate.shape[-1]
    return state,total/count.clamp_min(1)


def score(model,state,texts):
    ys=[torch.tensor(model.encode(x)+[0],dtype=torch.long,device=state.device) for x in texts]
    lengths=torch.tensor([len(y)-1 for y in ys],device=state.device)
    target=pad_sequence(ys,batch_first=True,padding_value=-100)
    feed=target[:,:-1].clamp_min(0)
    if feed.shape[1]:
        _,_,trace=model.advance_directions(model.direction(feed)+model.action_delta,lengths,state,read=False)
        logit=torch.cat((model.read(state)[:,None],model.read(trace)),1)
    else:logit=model.read(state)[:,None]
    valid=target!=-100
    logp=logit.log_softmax(-1).gather(-1,target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return (logp*valid).sum(-1)/valid.sum(-1)


def true_group_loss(model,h,rows,structured):
    state,gate=question_states(model,h,rows)
    correct=[x['correct'] for x in rows]; wrong=[x['error'].split('：',1)[0] for x in rows]
    a=score(model,state,correct);base=-a.mean()
    if not structured:return base,dict(base=float(base.detach()),gate=float(gate.detach()))
    b=score(model,state,wrong)
    d=a-b
    pairs=[];same=[]
    for i in range(len(rows)):
        for j in range(i):
            # A true reversed consequence: both actual contexts must produce
            # their own valid result. Prefer improving the weaker of the two;
            # no matching of hidden shapes, and no invented negative labels.
            if correct[i]==wrong[j] and correct[j]==wrong[i]:
                pairs.append(torch.nn.functional.softplus(.2-torch.minimum(d[i],d[j])))
            # Explicitly equivalent actual meaning, not arbitrary equal output.
            if rows[i]['meaning']==rows[j]['meaning']:
                same.append(torch.nn.functional.relu((d[i]-d[j]).abs()-1).square())
    joint=torch.stack(pairs).mean() if pairs else base.new_zeros(())
    equivalence=torch.stack(same).mean() if same else base.new_zeros(())
    # Low-rank joint eye/gate feedback is architectural. A very light actual
    # transmission cost encourages only dispensable directions to be closed.
    total=base+.12*joint+.02*equivalence+.025*gate
    return total,dict(base=float(base.detach()),gate=float(gate.detach()),joint=float(joint.detach()),same=float(equivalence.detach()),pairs=len(pairs),equivalent_pairs=len(same))


def new_cases():
    return [dict(input=q,correct=y) for q,y in [
       ('小兰在左边，小南在右边。小南在哪边？','右边'),
       ('桌上有粉球和灰球，粉球在左边，灰球在右边。左边是什么？','粉球'),
       ('黑球在右边，白球在左边。把白球移到右边。黑球在哪里？','右边'),
       ('盒子只有绿球。里面有白球吗？','没有'),
       ('箱子里没有蓝球。放进去一个蓝球。现在有蓝球吗？','有'),
       ('阿东有红球，阿西有绿球。阿东把红球给阿西。红球现在是谁的？','阿西'),
       ('红球在右边，紫球在左边。红球在紫球左边吗？','不是'),
       ('篮子里有两个梨，拿走一个。剩几个梨？','一个')]]


def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,h=load(a.parent,device=device)
    rows=json.loads(a.teacher.read_text(encoding='utf8'));assert len(rows)==32
    test=new_cases();assert not set(x['input'] for x in test)&set(x['input'] for x in rows)
    result={'seed':SEED,'parent_sha':hashlib.sha256((a.parent/'model.pt').read_bytes()).hexdigest(),'updates':len(GROUPS),'independent_teacher_material':32,'rank':16,'systems':{}}
    for structure in (False,True):
        torch.manual_seed(SEED)
        m,s=migrate_coupled_eye_brain(parent,h,coupling_rank=16 if structure else 0)
        before=actual(m,s,test);opt=torch.optim.Adam(m.parameters(),lr=3e-4);records=[];start=time.perf_counter()
        for group in GROUPS:
            batch=[rows[i] for i in group]
            observations=actual(m,s,batch,limit=20)
            opt.zero_grad(set_to_none=True);objective,parts=true_group_loss(m,s,batch,structure);objective.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in m.parameters()):raise FloatingPointError('nonfinite update')
            opt.step();records.append(dict(observed=observations,**parts))
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;after=actual(m,s,test)
        with torch.no_grad():
            _,gate=question_states(m,s,rows[:4]);rank=None
            if structure:
                W=torch.cat((m.feedback_eye.weight,m.feedback_gate.weight),0)@m.feedback_in.weight
                rank=int(torch.linalg.matrix_rank(W.float()))
        result['systems']['shared_lowrank' if structure else 'plain']={'before':before,'after':after,'seconds':elapsed,'parameters':sum(p.numel() for p in m.parameters()),'mean_gate':float(gate),'effective_feedback_rank':rank,'records':records}
        print('structured',structure,'after',[(x['answer'],x['stopped']) for x in after],'gate',float(gate),'rank',rank,'seconds',elapsed,flush=True)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('coupling_small_sample.py','evidence_relation.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
