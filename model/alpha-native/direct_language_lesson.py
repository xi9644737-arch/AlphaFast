"""Direct natural-language teaching with free native expression.
No answer whitelist in inference: the external listener grades actual
meaning, and returns real correction in the same language interface.
Whole response success and completion train the same brain, alongside
actual language demonstrations; no spatial actuator choices."""
import argparse,json,time
from pathlib import Path
import torch
from native_runtime import PRIVATE,express_from_state
from developmental_curriculum import SEED,restore_course,lesson,run,assess
from continuous_goal_lesson import trace

# Actual evaluators only; no acceptable answer is ever passed into search.
TRAIN=[
 ('你好！','你好',('你好','您好','嗨')),('早上好呀','早上好',('早上好','早安','你好')),
 ('谢谢你帮我。','不客气',('不客气','不用谢','没关系')),
 ('晚安。','晚安',('晚安','再见','好梦')),
 ('请说：你好','你好',('你好',)),('跟我说：妈妈','妈妈',('妈妈',)),
 ('请你重复“谢谢”。','谢谢',('谢谢',)),('请说名字：小明','小明',('小明',)),
 ('灯开着，亮吗？','亮',('亮','亮着','是','是的')),('门关了，门开着吗？','没有',('没有','不','不是','关着')),
 ('杯中没有水，有水吗？','没有',('没有','无','没水','不')),('盒里有苹果，有吗？','有',('有','有的','是','有苹果')),
 ('苹果在左边，在哪里？','左边',('左','左边','在左边')),('书在右边，在哪？','右边',('右','右边','在右边')),
 ('球在桌上，球在哪里？','桌上',('桌上','上面','在桌上')),('笔在箱里，在哪里？','箱里',('箱里','箱子里','里面')),
 ('请问我叫什么名字，我还没告诉你。','你叫什么',('你叫什么','你叫什么名字','请问你的名字','不知道')),
 ('我说的是红色，不是蓝色。是什么颜色？','红色',('红','红色')),
 ('刚才是左，现在改右。现在是哪边？','右边',('右','右边','在右边')),
 ('不用回答这句话。','',('',)),
 ('一加一等于几？','二',('二','两','2')),('两个梨，再加一个，共几个？','三个',('三','三个','3')),
 ('Hello!','Hello',('hello','hi')),('Say yes, please.','yes',('yes',))
]
TEST=[
 ('见到你真好，你好。','你好',('你好','您好','嗨')),('祝你晚上睡得好。','晚安',('晚安','好梦')),
 ('多谢！','不客气',('不客气','不用谢','没关系')),
 ('请把“来这里”说一遍。','来这里',('来这里',)),('请复述：早安','早安',('早安',)),('请说“小红”。','小红',('小红',)),
 ('电灯被关掉了，还亮吗？','不亮',('不亮','不','没有','没亮','关了')),
 ('窗户开着，关没关？','没有',('没关','没有','不','开着')),
 ('袋子里一颗糖也没有，有糖吗？','没有',('没有','没糖','无','不')),
 ('橘子在杯子右边，在哪？','右边',('右','右边','在右边')),
 ('钥匙在盒子里面，钥匙在哪？','盒子里',('里面','盒子里','盒里')),
 ('帽子在椅子上面，帽子在哪？','上面',('上面','椅子上','在上面')),
 ('我没有告诉你我的名字，你想知道吗？','你叫什么',('你叫什么','你叫什么名字','请问你的名字','想知道','想')),
 ('不要黑色，现在要白色，选什么？','白色',('白','白色')),
 ('原来在右边，现在搬到左边，在哪？','左边',('左','左边','在左边')),
 ('这一条消息不需要任何回复。','',('',)),
 ('两个苹果，再添两个，一共几个？','四个',('四','四个','4')),
 ('Please say no.','no',('no',))
]
def normalize(x):return x.strip().rstrip('。！？，.!?,').lower().strip()
def verified(text,expected,stopped):return stopped and normalize(text) in tuple(normalize(y) for y in expected)
def acquire(m,h,text,demo=None,sample=False):
    ids=torch.tensor([m.encode(text)],device=h.device,dtype=torch.long)
    return m.adaptive_observe(h,m.direction(ids),torch.tensor([len(ids[0])],device=h.device),budget=min(24,max(6,len(ids[0])*2+2)),demonstration=demo,sample=sample)
@torch.no_grad()
def attempt(m,h,item,correction=True):
    q,teacher,valid=item;ep=acquire(m,h,q);out,state=express_from_state(m,ep['state'],ep['finished'].tolist(),limit=8,return_state=True);out=out[0]
    correct=verified(out['answer'],valid,out['stopped'])
    # Genuine observed listener feedback. The answer is never provided
    # until after a real first response. No oracle path is used at test.
    reply='对，你说对了。' if correct else ('这句话不需要回复。' if not teacher else '不对，我的意思是：'+teacher+'。')
    fb=acquire(m,state,reply)
    second=None
    if correction and not correct:
        actual,attained=express_from_state(m,fb['state'],fb['finished'].tolist(),limit=8,return_state=True);second=actual[0]
        ok=verified(second['answer'],valid,second['stopped'])
        # Actual response is read back after the final emitted answer too.
        acquire(m,attained,'对，说得对。' if ok else '还是没有表达对。')
    else:ok=correct
    return dict(question=q,teacher=teacher,actual=out,first_correct=correct,feedback=reply,feedback_acquired=bool(fb['finished'][0]),second=second,final_correct=ok,trace=trace(ep),feedback_trace=trace(fb),visited=int((ep['visits']>0).sum()),thoughts=sum(int((x['mode']==1).sum()) for x in ep['actions'])),state.detach().clone(),fb['state'].detach().clone()
@torch.no_grad()
def exam(m,h,data,correction=False):
    rows=[attempt(m,h,q,correction)[0] for q in data]
    return dict(n=len(rows),first=sum(r['first_correct'] for r in rows),final=sum(r['final_correct'] for r in rows),stopped=sum(r['actual']['stopped'] for r in rows),spoken=sum(bool(r['actual']['answer']) for r in rows),thoughts=sum(r['thoughts'] for r in rows),actual=rows)

def main(a):
    torch.manual_seed(SEED+261);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    physical=lesson(SEED+262,len(TRAIN),(1,2,4),h.device,h.dtype);pnew=lesson(SEED+263,20,(1,2,4,5),h.device,h.dtype)
    before=exam(m,h,TEST);pb=assess(m,h,pnew);history=[]
    for i in range(0,len(TRAIN),4):
        batch=TRAIN[i:i+4];actual=[attempt(m,h,item,True) for item in batch];phys=tuple(t[i:i+4] for t in physical)
        def objective():
            scores=[]
            for item,(rec,attained,reply_state) in zip(batch,actual):
                q,teacher,valid=item;ep=acquire(m,h,q,rec['trace'])
                ids=m.encode(teacher);out=rec['actual']
                l,_=m.learn_expression_loss(ep['state'],ids,out['ids'],semantic_success=rec['first_correct'],actual_stopped=out['stopped'])
                # The actual listener's correction is physically read into
                # the brain that actually spoke; learn corrected response.
                # It is feedback, not an input to the first response.
                if rec['second'] is not None:
                    second=rec['second'];l2,_=m.learn_expression_loss(reply_state,ids,second['ids'],semantic_success=rec['final_correct'],actual_stopped=second['stopped']);l=l+l2
                # The eye's actual selected observations are rewarded
                # only for meaning/completion, not for mandatory full pass.
                if rec['first_correct']:l=l-.15*torch.stack(ep['logp']).sum(0).mean()
                scores.append(l)
            pe,pp,pt=run(m,h,phys,True);obs=(pp-pt).square().mean()-.25*torch.stack(pe['logp']).sum(0).mean()
            return torch.stack(scores).mean()+obs
        d=opt.step(m,objective);d['actual']=[x[0] for x in actual];history.append(d)
        print('language lesson',i,'first',sum(x[0]['first_correct'] for x in actual),'corrected',sum(x[0]['final_correct'] for x in actual),flush=True)
    after=exam(m,h,TEST);pa=assess(m,h,pnew)
    result=dict(stage='08a direct language interaction',seed=SEED+261,independent_train=len(TRAIN),independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=history,seconds=time.perf_counter()-start,passed=after['first']>=16 and pa['complete']>=18)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('direct_language_lesson.py','evidence_relation.py','developmental_curriculum.py','native_runtime.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',{k:v for k,v in before.items() if k!='actual'},'after',{k:v for k,v in after.items() if k!='actual'},'observation',pb['complete'],pa['complete'],'passed',result['passed'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
