"""Decision inequalities that match the native reversible UTF-8 output interface."""
import torch

def prefix_legal(model, prefix):
    """Content events admissible following actual bytes. EOS handled separately."""
    raw=model.decode_bytes(prefix)
    try:
        raw.decode('utf8')
        complete=True
    except UnicodeDecodeError as e:
        if e.reason!='unexpected end of data':
            raise ValueError('invalid generated prefix') from e
        complete=False
    if complete:
        # ASCII (except reserved 0), valid leading bytes, direct Unicode scalars.
        legal=list(range(1,128))+list(range(194,245))+list(range(256,model.vocab_size))
    else:
        # An unfinished UTF8 sequence can only accept permitted continuation bytes.
        legal=[]
        for c in range(128,192):
            try:
                (raw+bytes([c])).decode('utf8')
                legal.append(c)
            except UnicodeDecodeError as e:
                if e.reason=='unexpected end of data':legal.append(c)
    return legal,complete

def actual_decision_margins(model, logits, target):
    """Correct content must beat legal competitors, stop is a separate raw mass threshold.
    Incomplete UTF8 has no stop decision, even if its raw stop probability is high.
    """
    prefix=[];out=[];labels=[]
    for j,t in enumerate(target.tolist()):
        l=logits[j];legal,complete=prefix_legal(model,prefix)
        stop=l[0]-torch.logsumexp(l[1:],0)
        if t==0:
            if not complete or j!=len(target)-1:raise ValueError('illegal terminal')
            out.append(stop);labels.append((j,'stop'));continue
        if t not in legal:raise ValueError('illegal content target')
        rivals=[i for i in legal if i!=t]
        if rivals:
            out.append(l[t]-l[rivals].max());labels.append((j,'content'))
        if complete:
            out.append(-stop);labels.append((j,'continue'))
        prefix.append(t)
    return torch.stack(out),labels
def observed_consequence_margins(model, feedback):
    """Actual revealed targets paired with their real pre-question states.
    Prefix observations, generated actions and stop all reuse the same model.
    """
    values=[];labels=[]
    for i,(state,question,answer) in enumerate(feedback):
        device=state.device
        q=torch.tensor([model.encode(question)],device=device)
        t=torch.tensor([model.encode(answer)+[0]],device=device)
        _,h,_=model(q,state,True)
        _,_,logits=model.consequence(h,t)
        v,lab=actual_decision_margins(model,logits[0],t[0])
        values.append(v);labels.extend((i,j,kind) for j,kind in lab)
    return torch.cat(values),labels