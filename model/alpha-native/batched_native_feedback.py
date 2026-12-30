"""Exact per-event masked batch for the current native action, no model additions."""
import torch
import torch.nn.functional as F

def batch_objective(model,examples,observation_weight=0.):
 device=examples[0][0].device
 h=torch.cat([x[0] for x in examples])
 def pack(seqs):
  lengths=torch.tensor([len(s) for s in seqs],device=device)
  return torch.nn.utils.rnn.pad_sequence([torch.tensor(s,device=device,dtype=torch.long) for s in seqs],batch_first=True,padding_value=0),lengths
 q,ql=pack([model.encode(x[1]) for x in examples])
 t,tl=pack([model.encode(x[2])+[0] for x in examples])
 observed_logits,h,_=model.advance_batch(q,ql,h)
 g,_,_=model.advance_batch(t[:,:-1],tl-1,h,generated=True)
 l=torch.cat((model.read(h)[:,None,:],g),1)
 valid=torch.arange(t.shape[1],device=device)[None,:]<tl[:,None]
 ce=F.cross_entropy(l.transpose(1,2),t,reduction='none')
 gen=(ce*valid).sum(-1);n=tl
 if t.shape[1]>2:
  z,_,_=model.advance_batch(t[:,:-2],(tl-2).clamp_min(0),h)
  observed=t[:,1:-1];mask=torch.arange(z.shape[1],device=device)[None,:]<(tl-2)[:,None]
  gen=gen+(F.cross_entropy(z.transpose(1,2),observed,reduction='none')*mask).sum(-1)
  n=n+(tl-2).clamp_min(0)
 stop=l[:,:,0]-torch.logsumexp(l[:,:,1:],-1)
 stop_loss=(F.binary_cross_entropy_with_logits(stop,(t==0).float(),reduction='none')*valid).sum(-1)/tl
 correct=l.gather(-1,t.unsqueeze(-1)).squeeze(-1)
 wrong=l.masked_fill(F.one_hot(t,model.vocab_size).bool(),float('-inf')).amax(-1)
 margin=(F.softplus(.5+wrong-correct)*valid).sum(-1)/tl
 result=(gen/n+stop_loss+margin).mean()
 # The actual next observed event supplies causal evidence before any answer.
 # No targets from a previously unseen question or future generation leak into state.
 if observation_weight and q.shape[1]>1:
  mask=torch.arange(q.shape[1]-1,device=device)[None,:]<(ql-1)[:,None]
  obs=F.cross_entropy(observed_logits[:,:-1].transpose(1,2),q[:,1:],reduction='none')
  result=result+observation_weight*(obs*mask).sum()/mask.sum().clamp_min(1)
 return result
