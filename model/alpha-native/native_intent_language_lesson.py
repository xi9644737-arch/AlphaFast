"""Direct language teaching of the corrected single native field.
The whole intended physical utterance is committed before real teacher
feedback. No next-token objective, candidate search, semantic mouth,
handpicked response menu, or hidden target at inference."""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import restore_course,lesson,run,assess

SEED=214801
TRAIN=[
 ('你好呀。','你好',('你好','您好','嗨')),
 ('跟我读：妈妈。','妈妈',('妈妈',)),
 ('说声爸爸。','爸爸',('爸爸',)),
 ('谢谢你！','不客气',('不客气','不用谢','没关系')),
 ('跟我说：好。','好',('好',)),
 ('早安！','早安',('早安','早上好','你好')),
 ('我去睡觉啦。','晚安',('晚安','好梦')),
 ('请把“你”说一遍。','你',('你',)),
 ('说一个字：我。','我',('我',)),
 ('请重复：谢谢。','谢谢',('谢谢',)),
 ('盒子里有球吗？有一个球。','有',('有','有的','有球','是')),
 ('杯子空了，还有水吗？','没有',('没有','没水','无','不')),
 ('苹果在左侧，在哪边？','左边',('左','左边','在左边')),
 ('书放在右边，哪一边？','右边',('右','右边','在右边')),
 ('门已经关上，开着吗？','没有',('没有','没开','不','关着')),
 ('说一句：晚安。','晚安',('晚安',)),
 ('跟我念：水。','水',('水',)),
 ('请告诉我，一加一是多少。','二',('二','两','2','两个')),
 ('想要的是红色，不是蓝色。要什么颜色？','红色',('红','红色')),
 ('刚说左，现在改为右，哪边？','右边',('右','右边','在右边')),
 ('这次不用回答。','',('',)),
 ('你好，请问你叫什么？','Alpha',('alpha','阿尔法')),
 ('请重复：再见。','再见',('再见',)),
 ('再见啦！','再见',('再见','拜拜')),
]
TEST=[
 ('初次见面，你好！','你好',('你好','您好','嗨')),
 ('请原样说：妈妈。','妈妈',('妈妈',)),
 ('请称呼爸爸。','爸爸',('爸爸',)),
 ('多谢你了。','不客气',('不客气','不用谢','没关系')),
 ('把好字说出来。','好',('好',)),
 ('早上见到你，早安！','早安',('早安','早上好','你好')),
 ('祝你睡个好觉。','晚安',('晚安','好梦')),
 ('请说“谢谢”。','谢谢',('谢谢',)),
 ('瓶子里没有水，瓶子有水吗？','没有',('没有','没水','无','不')),
 ('盘子里有一个梨，有东西吗？','有',('有','有的','有梨','是')),
 ('钥匙在盒子右侧，在哪边？','右边',('右','右边','在右边')),
 ('帽子在椅子的左边，在哪边？','左边',('左','左边','在左边')),
 ('灯关着，它还亮吗？','没有',('没有','不亮','不','关着')),
 ('请念出：水。','水',('水',)),
 ('不需要回复这句话。','',('',)),
 ('我们下次再见。','再见',('再见','拜拜')),
]
def normalize(s):return s.strip().rstrip('。！？.!?,，').lower().strip()
def eye(m,h,text,sample):
    ids=torch.tensor([m.encode(text)],device=h.device,dtype=torch.long)
    return m.adaptive_observe(h,m.direction(ids),torch.tensor([len(ids[0])],device=h.device),sample=sample,budget=16)
def outcome(item,plan):
    _,teacher,valid=item
    if plan['interrupted']:return False,'没有收到完整表达。'
    if not plan['transport_valid']:return False,'这次发出的信号没有形成可理解的语言。'
    text=plan['text']
    ok=plan['stopped'] and normalize(text) in tuple(normalize(v) for v in valid)
    return ok,'对，我听懂了。' if ok else ('没有需要回复。' if not teacher else '没表达对。我的意思是：'+teacher+'。')
def public(plan):
    keys=('text','stopped','intervened','transport_valid','interrupted','thoughts','natural_risk','action_risk','score','understood_forecast','complete_forecast')
    return {k:plan.get(k) for k in keys}
def experience(m,h,item,*,sample,learn):
    question,teacher,_=item;ep=eye(m,h,question,sample)
    plan=m.plan_expression(ep['state'],max_actions=12,compute_limit=12,sample=sample)
    ok,reply=outcome(item,plan)
    fb=m.receive_actual_feedback(plan,reply,sample=sample,budget=16)
    record=dict(question=question,teacher=teacher,actual=public(plan),success=ok,reply=reply,feedback_acquired=bool(fb['finished'][0]),observed=int((ep['visits']>0).sum()),eye_complete=bool(ep['finished'][0]))
    if not learn:return record,None
    loss=float(not ok)
    # The baseline is the actual listener outcome when nothing is said,
    # known before draw and not supplied to the autonomous brain.
    baseline=float(bool(teacher))
    primary=m.learn_actual_expression(plan,loss,prior_loss=baseline)
    listener=m.real_listener_loss(plan,fb,understood=ok,complete=ok)
    demo=m.expression_demonstration_loss(plan['_decision'],teacher)
    # Feedback actually reached the acting brain. The subsequent observed
    # context can be taught a complete demonstration, without prefix input.
    after_demo=m.expression_demonstration_loss(fb['state'],teacher) if bool(fb['finished'][0]) else demo*0
    gaze=(loss-baseline)*torch.stack(ep['logp']).sum() if ep['logp'] else demo*0
    return record,primary+listener+demo+after_demo+gaze
@torch.no_grad()
def exam(m,h,data):
    rows=[experience(m,h,x,sample=False,learn=False)[0] for x in data]
    return dict(n=len(rows),correct=sum(r['success'] for r in rows),spoken=sum(bool(r['actual']['text']) for r in rows),valid=sum(r['actual']['transport_valid'] for r in rows),interrupted=sum(r['actual']['interrupted'] for r in rows),voluntary_end=sum(r['actual']['stopped'] and not r['actual']['interrupted'] for r in rows),thoughts=sum(r['actual']['thoughts'] for r in rows),actual=rows)

def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    before=exam(m,h,TEST)
    # New actual questions only; no old-answer replay.
    physical=lesson(SEED+1,len(TRAIN),(1,2,4),h.device,h.dtype);pnew=lesson(SEED+2,20,(1,2,4,5),h.device,h.dtype);pb=assess(m,h,pnew)
    hist=[]
    for i in range(0,len(TRAIN),4):
        batch=TRAIN[i:i+4];phys=tuple(x[i:i+4] for x in physical);rec=[]
        def objective():
            losses=[]
            for item in batch:
                r,x=experience(m,h,item,sample=True,learn=True);rec.append(r);losses.append(x)
            ep,p,t=run(m,h,phys,False)
            # Actual physical observation outcome, not a teacher-fixed gaze.
            observed=(p-t).square().mean()
            return torch.stack(losses).mean()+observed
        d=opt.step(m,objective);d['actual']=rec;hist.append(d);print('native language',i,'correct',sum(r['success'] for r in rec),'valid',sum(r['actual']['transport_valid'] for r in rec),'interrupted',sum(r['actual']['interrupted'] for r in rec),flush=True)
    after=exam(m,h,TEST);pa=assess(m,h,pnew)
    result=dict(stage='09 native intent language 01',seed=SEED,independent_train=len(TRAIN),independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=hist,seconds=time.perf_counter()-start,passed=after['correct']>=14)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_intent_language_lesson.py','evidence_relation.py','developmental_curriculum.py','native_runtime.py','action_coordinate_correction.py','alpha.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'observation',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
